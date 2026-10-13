"""Etapa 2 de la revisión R1: regímenes de información con recurso (C18), criticidad (D22) y apoyo a C9.

Piezas:
- `RecourseTables`: candidatos de recurso entre sitios de una red, por hora de salida (matriz de caminos
  entre sitios de 17: distancia, energía principal y tiempo de la hora), con minutos medios y del día.
- `known_site_info`: lo que cada régimen sabe de los sitios (disponibilidad y espera).
- `simulate_regime`: decisión en el origen con la información del régimen, evaluación con el estado
  realizado y recurso al llegar a un sitio caído, cerrado o con espera mayor que W barra (incluida la
  cola saturada). Varado: ningún sitio no visitado alcanzable sin romper la reserva. Como máximo
  `max_failed` llegadas fallidas.
- `per_site_best`: mejor T+W factible por sitio y decisión (información completa), base de la
  criticidad por retiro de un sitio.

Todos los parámetros llegan del TOML por los scripts (19). Ningún número de modelo vive aquí.

Códigos de resultado por decisión (OUTCOMES):
0 carga sin llegadas fallidas; 1 carga después de al menos una llegada fallida; 2 se abstiene en el
origen (el régimen no ve ninguna opción factible); 3 varado; 4 sin opción conocida (hay sitios
alcanzables pero el régimen no ve ninguno factible); 5 búsqueda agotada (max_failed llegadas fallidas).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from routing_ev.experiment_engine import CandidateGroup, lex_argmin

OUTCOMES = ["charged_first", "charged_after_fail", "abstain", "stranded", "no_option", "exhausted"]
RQ3_SUMS = [
    "dec", "charged", "charged_after_fail", "abstain", "stranded", "no_option", "exhausted", "failed_arrivals",
    "time_sum", "travel_sum", "wait_sum", "energy_sum", "recourse_time_sum",
]
PAIR_SUMS = ["n_both", "time_a", "time_b", "energy_a", "energy_b", "wait_a", "wait_b"]


@dataclass
class RegimeDef:
    name: str
    knows_availability: bool
    wait: str  # "nominal_expected" | "functional_expected" | "realized"
    wait_filter: bool


@dataclass
class RecourseTables:
    """Candidatos de recurso de una red: arreglos (horas de salida, sitio de partida, candidato)."""

    hours: np.ndarray  # (Hr,) horas de salida disponibles
    target: np.ndarray  # (Hr, J, K2) sitio de llegada (índice local de la red)
    valid: np.ndarray  # (Hr, J, K2)
    E: np.ndarray  # (Hr, J, K2) kWh
    D: np.ndarray  # (Hr, J, K2) km
    T_mean: np.ndarray  # (Hr, J, K2) minutos medios de la hora
    T_day: np.ndarray  # (Hr, J, K2, días) minutos del día
    P: np.ndarray  # (Hr, J, K2) potencia del sitio de llegada


def known_site_info(reg: RegimeDef, up: np.ndarray, wait: np.ndarray, sat: np.ndarray, ew_nom: np.ndarray,
                    wait_max: float, ew_func: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Disponibilidad, espera y filtro de espera que conoce un régimen. Arreglos (S, C, J).

    `ew_func`: espera esperada de la cola M/M/c con los conectores que funcionan en el estado
    (`expected_wait_given_functional_min` de `site_states`; infinita si la cola queda saturada, NaN si el sitio
    está caído). La usa el régimen con `wait = "functional_expected"` (hallazgo M2-1, ronda 6)."""
    up_k = up if reg.knows_availability else np.ones_like(up)
    if reg.wait == "realized":
        w_k = wait
    elif reg.wait == "nominal_expected":
        w_k = ew_nom
    elif reg.wait == "functional_expected":
        if ew_func is None:
            raise ValueError("El régimen usa la espera con los conectores que funcionan y no se pasó ew_func")
        w_k = ew_func
    else:
        raise ValueError(f"Espera de régimen desconocida: {reg.wait}")
    with np.errstate(invalid="ignore"):
        ok = (w_k <= wait_max) if reg.wait_filter else np.ones_like(up)
    # Para ordenar, una espera conocida infinita o NaN de un sitio que el régimen cree disponible no se puede sumar;
    # esos sitios ya quedan fuera por el filtro (o por la disponibilidad conocida).
    w_rank = np.where(np.isfinite(w_k), w_k, 0.0)
    return up_k, w_rank, ok & up_k


def _rule_score(rule: str, T: np.ndarray, W: np.ndarray, E: np.ndarray, margin: np.ndarray, w_energy: float, w_risk: float,
                risk_margin: float) -> np.ndarray:
    if rule == "fastest":
        return T + 0.0 * W
    if rule == "min_tw":
        return T + W
    if rule == "composite":
        return T + W + w_energy * E + w_risk * np.maximum(0.0, risk_margin - margin)
    raise ValueError(f"Regla no programada para el recurso: {rule}")


def simulate_regime(
    grp: CandidateGroup,
    rec: RecourseTables,
    h: float,
    rule: str,
    T_real: np.ndarray,
    T_known: np.ndarray,
    open_real: np.ndarray,
    open_known: np.ndarray,
    up_real: np.ndarray,
    wait_real: np.ndarray,
    up_k: np.ndarray,
    w_k: np.ndarray,
    ok_k: np.ndarray,
    soc: np.ndarray,
    day: np.ndarray,
    weekday: np.ndarray,
    open_from: np.ndarray,
    open_to: np.ndarray,
    prm,
    traffic_known: str,
    max_failed: int,
) -> dict[str, np.ndarray]:
    """Un régimen y una regla sobre un bloque de estados. Devuelve arreglos (S, C, B, O).

    T_real, T_known, open_real, open_known: (S, O, K). up_real, wait_real: (S, C, J) realizados.
    up_k, w_k, ok_k: (S, C, J) lo que sabe el régimen (ok_k = disponible y con espera aceptable según él).
    soc: (S, B). day, weekday: (S,). open_from, open_to: (J, 7).
    """
    S, O, K = T_real.shape
    C = up_real.shape[1]
    B = soc.shape[1]
    E, site, valid = grp.E, grp.site, grp.valid
    cap = (soc - prm.soc_reserve) * prm.battery_kwh  # (S, B)
    bat = E[None, None] <= cap[:, :, None, None]  # (S, B, O, K)
    Fk = (valid[None, None, None] & open_known[:, None, None] & bat[:, None]
          & ok_k[:, :, site][:, :, None])  # (S, C, B, O, K)
    Wk = w_k[:, :, site][:, :, None]  # (S, C, 1, O, K)
    margin = soc[:, None, :, None, None] - E[None, None, None] / prm.battery_kwh - prm.soc_reserve  # (S, 1, B, O, K)
    score = _rule_score(rule, T_known[:, None, None], Wk, E[None, None, None], margin, prm.w_energy, prm.w_risk, prm.risk_margin)
    T_b = np.broadcast_to(T_known[:, None, None], Fk.shape)
    E_b = np.broadcast_to(E[None, None, None], Fk.shape)
    k = lex_argmin(Fk, score, T_b, E_b, prm.tie_tol)  # (S, C, B, O)
    abstain = ~Fk.any(-1)
    sI = np.arange(S)[:, None, None, None]
    cI = np.arange(C)[None, :, None, None]
    oI = np.arange(O)[None, None, None, :]
    j1 = site[oI, k]  # (S, C, B, O)
    t1 = T_real[sI, oI, k]
    e1 = E[oI, k]
    w1 = wait_real[sI, cI, j1]
    with np.errstate(invalid="ignore"):
        ok1 = open_real[sI, oI, k] & up_real[sI, cI, j1] & (w1 <= prm.wait_max_min)
    shape = (S, C, B, O)
    outcome = np.full(shape, 2, dtype=np.int8)
    time = np.zeros(shape)
    travel = np.zeros(shape)
    wait = np.zeros(shape)
    energy = np.zeros(shape)
    nfail = np.zeros(shape, dtype=np.int8)
    rtime = np.zeros(shape)
    first_ok = ~abstain & ok1
    outcome[first_ok] = 0
    time[first_ok] = (t1 + np.where(first_ok, w1, 0.0))[first_ok]
    travel[first_ok] = t1[first_ok]
    wait[first_ok] = w1[first_ok]
    energy[first_ok] = e1[first_ok]

    # Recurso: decisiones que llegan a un sitio que no puede atenderlas.
    fail = ~abstain & ~ok1
    if not fail.any():
        return {"outcome": outcome, "time": time, "travel": travel, "wait": wait, "energy": energy, "nfail": nfail, "recourse_time": rtime}
    s_i, c_i, b_i, o_i = np.nonzero(fail)
    J = up_real.shape[2]
    cur = j1[fail].astype(np.int64)
    t_clock = h + t1[fail] / 60.0
    e_used = e1[fail].copy()
    t_acc = t1[fail].copy()
    r_acc = np.zeros(len(s_i))
    nf = np.ones(len(s_i), dtype=np.int8)
    visited = np.zeros((len(s_i), J), dtype=bool)
    visited[np.arange(len(s_i)), cur] = True
    cap_i = cap[s_i, b_i]
    soc_i = soc[s_i, b_i]
    day_i = day[s_i]
    wd_i = weekday[s_i]
    active = np.ones(len(s_i), dtype=bool)
    out_i = np.full(len(s_i), -1, dtype=np.int8)
    w_fin = np.zeros(len(s_i))
    hr0, hr1 = int(rec.hours[0]), int(rec.hours[-1])
    K2 = rec.target.shape[2]
    kk = np.arange(K2)[None, :]
    while active.any():
        a = np.flatnonzero(active)
        # Búsqueda agotada.
        done = nf[a] >= max_failed
        out_i[a[done]] = 5
        active[a[done]] = False
        a = a[~done]
        if len(a) == 0:
            break
        hidx = np.clip(np.floor(t_clock[a]).astype(np.int64), hr0, hr1) - hr0
        jc = cur[a]
        tgt = rec.target[hidx, jc]  # (n, K2)
        val = rec.valid[hidx, jc] & ~visited[a[:, None], tgt]
        E2 = rec.E[hidx, jc]
        T2r = rec.T_day[hidx[:, None], jc[:, None], kk, day_i[a][:, None]]
        T2k = T2r if traffic_known == "realized" else rec.T_mean[hidx, jc]
        reach = val & (e_used[a][:, None] + E2 <= cap_i[a][:, None])
        stranded = ~reach.any(1)
        out_i[a[stranded]] = 3
        active[a[stranded]] = False
        keep = ~stranded
        a, tgt, reach, E2, T2r, T2k = a[keep], tgt[keep], reach[keep], E2[keep], T2r[keep], T2k[keep]
        if len(a) == 0:
            break
        wd = wd_i[a][:, None]
        fr = open_from[tgt, wd]
        to = open_to[tgt, wd]
        t_arr_k = t_clock[a][:, None] + T2k / 60.0
        with np.errstate(invalid="ignore"):
            open_k2 = (t_arr_k >= fr) & (t_arr_k < to)
        sa, ca = s_i[a][:, None], c_i[a][:, None]
        F2 = reach & open_k2 & ok_k[sa, ca, tgt]
        none = ~F2.any(1)
        out_i[a[none]] = 4
        active[a[none]] = False
        keep = ~none
        a, tgt, F2, E2, T2r, T2k = a[keep], tgt[keep], F2[keep], E2[keep], T2r[keep], T2k[keep]
        if len(a) == 0:
            break
        sa, ca = s_i[a][:, None], c_i[a][:, None]
        W2 = w_k[sa, ca, tgt]
        margin2 = soc_i[a][:, None] - (e_used[a][:, None] + E2) / prm.battery_kwh - prm.soc_reserve
        sc2 = _rule_score(rule, T2k, W2, E2, margin2, prm.w_energy, prm.w_risk, prm.risk_margin)
        k2 = lex_argmin(F2, sc2, T2k, E2, prm.tie_tol)
        rows = np.arange(len(a))
        j2 = tgt[rows, k2]
        dt = T2r[rows, k2]
        t_clock[a] = t_clock[a] + dt / 60.0
        e_used[a] = e_used[a] + E2[rows, k2]
        t_acc[a] = t_acc[a] + dt
        r_acc[a] = r_acc[a] + dt
        visited[a, j2] = True
        cur[a] = j2
        wd1 = wd_i[a]
        fr1 = open_from[j2, wd1]
        to1 = open_to[j2, wd1]
        wr = wait_real[s_i[a], c_i[a], j2]
        with np.errstate(invalid="ignore"):
            ok2 = (t_clock[a] >= fr1) & (t_clock[a] < to1) & up_real[s_i[a], c_i[a], j2] & (wr <= prm.wait_max_min)
        out_i[a[ok2]] = 1
        w_fin[a[ok2]] = wr[ok2]
        active[a[ok2]] = False
        nf[a[~ok2]] += 1
    if (out_i < 0).any():
        raise RuntimeError("Decisiones de recurso sin resultado")
    outcome[s_i, c_i, b_i, o_i] = out_i
    nfail[s_i, c_i, b_i, o_i] = nf
    ch = out_i == 1
    time[s_i[ch], c_i[ch], b_i[ch], o_i[ch]] = t_acc[ch] + w_fin[ch]
    travel[s_i[ch], c_i[ch], b_i[ch], o_i[ch]] = t_acc[ch]
    wait[s_i[ch], c_i[ch], b_i[ch], o_i[ch]] = w_fin[ch]
    energy[s_i[ch], c_i[ch], b_i[ch], o_i[ch]] = e_used[ch]
    rtime[s_i[ch], c_i[ch], b_i[ch], o_i[ch]] = r_acc[ch]
    return {"outcome": outcome, "time": time, "travel": travel, "wait": wait, "energy": energy, "nfail": nfail, "recourse_time": rtime}


def regime_sums(res: dict[str, np.ndarray]) -> np.ndarray:
    """Sumas sobre orígenes, en el orden de RQ3_SUMS. Devuelve (S, C, B, len(RQ3_SUMS))."""
    oc = res["outcome"]
    charged = (oc == 0) | (oc == 1)
    cols = [
        np.ones(oc.shape), charged, oc == 1, oc == 2, oc == 3, oc == 4, oc == 5, res["nfail"],
        np.where(charged, res["time"], 0.0), np.where(charged, res["travel"], 0.0), np.where(charged, res["wait"], 0.0),
        np.where(charged, res["energy"], 0.0), np.where(charged, res["recourse_time"], 0.0),
    ]
    return np.stack([np.asarray(c, dtype=np.float64).sum(-1) for c in cols], axis=-1)


def pair_sums(ra: dict[str, np.ndarray], rb: dict[str, np.ndarray]) -> np.ndarray:
    """Sumas sobre las decisiones que cargan con los dos regímenes (conjunto común). (S, C, B, len(PAIR_SUMS))."""
    ca = (ra["outcome"] == 0) | (ra["outcome"] == 1)
    cb = (rb["outcome"] == 0) | (rb["outcome"] == 1)
    both = ca & cb
    cols = [both, np.where(both, ra["time"], 0.0), np.where(both, rb["time"], 0.0), np.where(both, ra["energy"], 0.0),
            np.where(both, rb["energy"], 0.0), np.where(both, ra["wait"], 0.0), np.where(both, rb["wait"], 0.0)]
    return np.stack([np.asarray(c, dtype=np.float64).sum(-1) for c in cols], axis=-1)


def per_site_best(grp: CandidateGroup, T: np.ndarray, open_: np.ndarray, up: np.ndarray, wait: np.ndarray, soc: np.ndarray,
                  prm, n_sites: int) -> np.ndarray:
    """Mejor T+W factible (información completa) por sitio. T, open_: (S, O, K); up, wait: (S, C, J); soc: (S, B).

    Devuelve (S, C, B, O, J) con inf donde el sitio no tiene candidato factible.
    """
    E, site, valid = grp.E, grp.site, grp.valid
    cap = (soc - prm.soc_reserve) * prm.battery_kwh
    bat = E[None, None] <= cap[:, :, None, None]  # (S, B, O, K)
    W = wait[:, :, site]  # (S, C, O, K)
    with np.errstate(invalid="ignore"):
        ok = up[:, :, site] & (W <= prm.wait_max_min)
    F = valid[None, None, None] & open_[:, None, None] & bat[:, None] & ok[:, :, None]
    TW = T[:, None] + np.where(ok, W, 0.0)  # (S, C, O, K)
    vals = np.where(F, TW[:, :, None], np.inf)  # (S, C, B, O, K)
    out = np.full(vals.shape[:-1] + (n_sites,), np.inf)
    for j in range(n_sites):
        m = site == j  # (O, K)
        if m.any():
            out[..., j] = np.where(m[None, None, None], vals, np.inf).min(-1)
    return out


def criticality_sums(best: np.ndarray) -> np.ndarray:
    """Retiro de un sitio a la vez. best: (S, C, B, O, J). Devuelve (S, C, B, J, 4):
    conjuntos vacíos después del retiro, decisiones atendidas antes y después (comunes), suma de T+W antes y
    después sobre las comunes."""
    J = best.shape[-1]
    order = np.argsort(best, axis=-1, kind="stable")
    a1 = order[..., 0]
    m1 = np.take_along_axis(best, order[..., :1], -1)[..., 0]
    m2 = np.take_along_axis(best, order[..., 1:2], -1)[..., 0] if J > 1 else np.full(m1.shape, np.inf)
    out = np.zeros(best.shape[:3] + (J, 4))
    fin_before = np.isfinite(m1)
    for j in range(J):
        new = np.where(a1 == j, m2, m1)
        fin_after = np.isfinite(new)
        common = fin_before & fin_after
        out[..., j, 0] = (~fin_after).sum(-1)
        out[..., j, 1] = common.sum(-1)
        out[..., j, 2] = np.where(common, m1, 0.0).sum(-1)
        out[..., j, 3] = np.where(common, new, 0.0).sum(-1)
    return out
