"""Motor del experimento de factibilidad y ordenamiento (revisión R1, etapa 1; especificación 6 a 8).

Piezas reutilizables por la etapa 2 (regímenes de información y recurso):

- `erlang_c`, `site_states`: estado realizado de cada sitio en cada estado del Monte Carlo
  (conectores funcionales, sitio caído, cola saturada, espera realizada de la cola M/M/c y espera
  esperada, nominal y con los conectores que funcionan).
- `path_day_minutes`: minutos de cada camino candidato en cada día hábil de Bitcarrier y hora.
- `CandidateGroup`, `build_groups`: candidatos por red y hora en arreglos (origen x candidato), en
  orden fijo de sitio y modo de camino (lo usa el desempate).
- `evaluate_block`: núcleo vectorizado. La regla filtra y ordena con lo que "sabe" (`known`); la
  decisión se evalúa con lo realizado. En la etapa 1 son lo mismo (la factibilidad de la sección 7
  usa el estado realizado); la etapa 2 pasará otra información sin tocar el núcleo.
- `Accumulator`: sumas por estado (para el bootstrap pareado), conteos por sitio, por origen e
  histogramas del regret.

Desempate (decisión de diseño de la revisión R1, 12 oct.): en todas las reglas, si dos candidatos empatan en
el criterio (diferencia <= tolerancia del TOML), gana el de menor tiempo T, luego el de menor
energía, luego el primero en el orden fijo (sitio en el orden de la red; modo de camino: distancia,
energía, tiempo). nearest-feasible usa la distancia de red del camino.

Ningún parámetro de modelo vive aquí: todo llega del TOML a través de los scripts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import factorial

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

RULES = ["fastest", "energy", "nearest", "min_tw", "composite", "replenish"]
RULE_SUMS = ["T", "W", "TW", "E", "D", "repl", "margin", "regTW", "regTW_pos", "regE", "regE_pos", "realized_infeasible"]
CAUSES = ["battery", "closed", "down", "saturated", "wait"]
SOFT_SUMS = ["infeasible", "forced", "feasible", "regTW", "regTW_pos"] + [f"cause_{c}" for c in CAUSES]
MODE_ORDER = ["dist", "energy_main", "energy_flat", "time_ff", "time_h"]


# --------------------------------------------------------------------------------------------
# Colas
# --------------------------------------------------------------------------------------------

def erlang_c(c: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Probabilidad de esperar en una cola M/M/c (Erlang C). c entero >= 1, a = lambda/mu.

    Devuelve NaN donde c < 1 y 1 donde a >= c (cola inestable).
    """
    c = np.asarray(c, dtype=np.int64)
    a = np.asarray(a, dtype=np.float64)
    c, a = np.broadcast_arrays(c, a)
    out = np.full(c.shape, np.nan)
    ok = c >= 1
    stable = ok & (a < c)
    out[ok & ~stable] = 1.0
    if stable.any():
        cs, as_ = c[stable], a[stable]
        total = np.zeros_like(as_)
        for k in range(int(cs.max())):
            total += np.where(k < cs, as_**k / factorial(k), 0.0)
        fact = np.array([factorial(int(x)) for x in cs], dtype=np.float64)
        top = as_**cs / fact * cs / (cs - as_)
        out[stable] = top / (total + top)
    return out


def site_states(
    u_conn: np.ndarray,
    u_w1: np.ndarray,
    u_w2: np.ndarray,
    phys: np.ndarray,
    c_s: np.ndarray,
    p_kw: np.ndarray,
    q: float,
    rho: float,
    session_kwh: float,
    servers: str,
    slot_offset: np.ndarray | None = None,
    demand: str = "fixed",
) -> dict[str, np.ndarray]:
    """Estado realizado de los sitios de una red para un nivel (q, rho).

    demand (etapa 2, decisión de diseño de la revisión R1): "fixed" = lambda = rho c_s mu, como en la etapa 1;
    "adaptive" = lambda = rho c' mu con c' conectores que funcionan (la demanda se adapta a la capacidad que queda:
    no hay saturación por falla). La espera esperada nominal (todos los conectores) no cambia.

    u_conn: (S, n_phys, max_c) uniformes por conector; u_w1, u_w2: (S, n_phys) uniformes de la cola.
    slot_offset: primera ranura de conector del sitio (D25: los CCS ocupan las primeras ranuras y los
    GB/T las siguientes, así cada estándar usa sus propias uniformes).
    Un conector funciona si su uniforme es >= q (números aleatorios comunes entre niveles de q).
    lambda = rho c_s mu con mu = P_s / E_sesión (capacidad nominal). Servidores: conectores que
    funcionan (servers = "functional", decisión de diseño de la revisión R1) o c_s ("nominal"). Si
    lambda >= c' mu la cola está saturada: espera infinita. Si no, la espera realizada es 0 con
    probabilidad 1 - P_W y, si no, exponencial de tasa c' mu - lambda (inversa de la distribución con
    u_w2). Sitio caído (cero conectores que funcionan): espera NaN.
    """
    n_states = u_conn.shape[0]
    max_c = u_conn.shape[2]
    offset = np.zeros(len(phys), dtype=np.int64) if slot_offset is None else np.asarray(slot_offset, dtype=np.int64)
    if (offset + c_s > max_c).any():
        raise ValueError("Un sitio tiene más conectores que ranuras de uniformes")
    slots = np.arange(max_c)[None, None, :]
    idx = np.minimum(offset[:, None] + np.arange(max_c)[None, :], max_c - 1)  # (J, max_c)
    conn = u_conn[:, phys[:, None], idx]  # (S, J, max_c)
    works = (conn >= q) & (slots < c_s[None, :, None])
    n_func = works.sum(axis=2)
    up = n_func > 0
    mu = p_kw / session_kwh  # sesiones por hora
    lam = rho * c_s * mu
    a = lam / mu
    if servers == "functional":
        c_srv = n_func
    elif servers == "nominal":
        c_srv = np.broadcast_to(c_s[None, :], n_func.shape)
    else:
        raise ValueError(f"queue_servers desconocido: {servers}")
    if demand == "fixed":
        pw = erlang_c(c_srv, np.broadcast_to(a[None, :], n_func.shape))
        rate = c_srv * mu[None, :] - lam[None, :]
    elif demand == "adaptive":
        pw = erlang_c(c_srv, rho * np.asarray(c_srv, dtype=np.float64))
        rate = c_srv * mu[None, :] * (1.0 - rho)
    else:
        raise ValueError(f"Modelo de demanda desconocido: {demand}")
    stable = up & (rate > 0)
    saturated = up & ~stable
    with np.errstate(divide="ignore", invalid="ignore"):
        w_cond = -np.log(u_w2[:, phys]) / rate * 60.0
        wait = np.where(u_w1[:, phys] < pw, w_cond, 0.0)
        ew = pw / rate * 60.0
    wait = np.where(stable, wait, np.inf)
    wait = np.where(up, wait, np.nan)
    ew = np.where(stable, ew, np.inf)
    ew = np.where(up, ew, np.nan)
    pw_nom = erlang_c(c_s, a)
    with np.errstate(divide="ignore", invalid="ignore"):
        ew_nom = pw_nom / (c_s * mu - lam) * 60.0
    return {
        "n_functional": n_func.astype(np.int16),
        "up": up,
        "saturated": saturated,
        "wait_min": wait,
        "expected_wait_given_functional_min": ew,
        "expected_wait_nominal_min": np.broadcast_to(ew_nom[None, :], (n_states, len(c_s))).copy(),
        "p_wait_nominal": np.broadcast_to(pw_nom[None, :], (n_states, len(c_s))).copy(),
    }


# --------------------------------------------------------------------------------------------
# Tráfico del día
# --------------------------------------------------------------------------------------------

def path_day_minutes(
    incidence: csr_matrix,
    minutes_h: np.ndarray,
    edge_corridor: np.ndarray,
    inv_r: np.ndarray,
    inv_rmed: np.ndarray,
) -> np.ndarray:
    """Minutos de cada camino en cada día: sum_e m_e(h) / r_e(d, h).

    edge_corridor: índice de corredor por arista (-1 sin corredor). inv_r: (corredores, días), 1/r con
    la mediana del día ya puesta donde falta el corredor. inv_rmed: (días,), 1/mediana del día y la hora.
    """
    no_corr = edge_corridor < 0
    a = incidence[:, no_corr] @ minutes_h[no_corr]
    corr_edges = np.flatnonzero(~no_corr)
    k = edge_corridor[corr_edges]
    m_corr = csr_matrix((minutes_h[corr_edges], (np.arange(len(corr_edges)), k)), shape=(len(corr_edges), inv_r.shape[0]))
    b = (incidence[:, corr_edges] @ m_corr).tocsr()
    return (a[:, None] * inv_rmed[None, :] + b @ inv_r).astype(np.float64)


# --------------------------------------------------------------------------------------------
# Candidatos
# --------------------------------------------------------------------------------------------

@dataclass
class CandidateGroup:
    network: str
    hour: int
    path: np.ndarray  # (O, K), -1 en relleno
    site: np.ndarray  # (O, K), índice local del sitio en la red
    valid: np.ndarray  # (O, K)
    E: np.ndarray
    D: np.ndarray
    P: np.ndarray
    repl: np.ndarray  # 60 E / P_s
    mode: np.ndarray  # (O, K), primer modo de camino en MODE_ORDER
    site_keys: list[str] = field(default_factory=list)


def _mode_rank(criteria: str) -> int:
    ranks = []
    for c in str(criteria).split("+"):
        ranks.append(MODE_ORDER.index("time_h") if c.startswith("time_h") else MODE_ORDER.index(c))
    return min(ranks)


def build_groups(
    actions: pd.DataFrame, paths: pd.DataFrame, sites: pd.DataFrame, n_origins: int, energy_col: str, power_col: str
) -> dict[tuple[str, int], CandidateGroup]:
    """Arreglos (origen x candidato) por red y hora, en orden fijo (sitio de la red, modo, camino).

    sites: filas de la red con site_key y potencia, en el orden de la red (el mismo de los estados de sitio).
    """
    groups = {}
    e_by_path = paths.set_index("path_id")[energy_col]
    d_by_path = paths.set_index("path_id")["length_km"]
    for (net, hour), sub in actions.groupby(["network", "hour"], sort=False):
        net_sites = sites.loc[sites["network"].eq(net)].reset_index(drop=True)
        local = {key: j for j, key in enumerate(net_sites["site_key"])}
        sub = sub.assign(_site=sub["site_key"].map(local), _mode=sub["criterion"].map(_mode_rank))
        sub = sub.sort_values(["origin_idx", "_site", "_mode", "path_id"])
        counts = sub.groupby("origin_idx").size().reindex(range(n_origins), fill_value=0).to_numpy()
        k_max = int(counts.max())
        path = np.full((n_origins, k_max), -1, dtype=np.int64)
        site = np.zeros((n_origins, k_max), dtype=np.int64)
        mode = np.full((n_origins, k_max), len(MODE_ORDER), dtype=np.int64)
        pos = sub.groupby("origin_idx").cumcount().to_numpy()
        o = sub["origin_idx"].to_numpy().astype(np.int64)
        path[o, pos] = sub["path_id"].to_numpy()
        site[o, pos] = sub["_site"].to_numpy()
        mode[o, pos] = sub["_mode"].to_numpy()
        valid = path >= 0
        safe = np.where(valid, path, 0)
        E = np.where(valid, e_by_path.reindex(safe.ravel()).to_numpy().reshape(safe.shape), np.inf)
        D = np.where(valid, d_by_path.reindex(safe.ravel()).to_numpy().reshape(safe.shape), np.inf)
        P = net_sites[power_col].to_numpy()[site]
        groups[(net, int(hour))] = CandidateGroup(
            network=net, hour=int(hour), path=path, site=site, valid=valid, E=E, D=D, P=P,
            repl=np.where(valid, 60.0 * E / P, np.inf), mode=mode, site_keys=list(net_sites["site_key"]),
        )
    return groups


# --------------------------------------------------------------------------------------------
# Núcleo
# --------------------------------------------------------------------------------------------

@dataclass
class Params:
    battery_kwh: float
    soc_reserve: float
    wait_max_min: float
    w_energy: float
    w_risk: float
    risk_margin: float
    soft_m: list[float]
    unstable_wait_score: float
    diag_order: list[str]
    empty_order: list[str]
    tie_tol: float


def lex_argmin(mask: np.ndarray, score: np.ndarray, T: np.ndarray, E: np.ndarray, tol: float) -> np.ndarray:
    """Índice del mínimo de `score` sobre `mask` en el último eje, con desempate T, E y orden fijo.

    Empates: diferencia <= tol. El orden fijo es el índice del candidato (sitio, modo, camino).
    Si `mask` no tiene ningún verdadero, devuelve 0 (el llamador lo marca como conjunto vacío).
    """
    with np.errstate(invalid="ignore"):
        s = np.where(mask, score, np.inf)
        tie = mask & (s <= s.min(axis=-1, keepdims=True) + tol)
        t = np.where(tie, T, np.inf)
        tie &= t <= t.min(axis=-1, keepdims=True) + tol
        e = np.where(tie, E, np.inf)
        tie &= e <= e.min(axis=-1, keepdims=True) + tol
    return tie.argmax(axis=-1)


def evaluate_block(grp: CandidateGroup, T: np.ndarray, open_: np.ndarray | None, up_site: np.ndarray,
                   wait_site: np.ndarray, sat_site: np.ndarray, soc: np.ndarray, prm: Params,
                   known: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Factibilidad, reglas, diagnóstico y penalización suave para un bloque de estados.

    T: (S, O, K) minutos de viaje realizados; open_: (S, O, K) abierto a la llegada (None = siempre);
    up_site, wait_site, sat_site: (S, C, J) realizados, por nivel (q, rho); soc: (S, B).
    known: lo que la regla sabe al decidir ({"T", "up_site", "wait_site", "sat_site"}); por defecto,
    lo realizado (etapa 1). Devuelve arreglos (S, C, B, O) por regla y métrica.
    """
    if list(prm.empty_order) != ["battery", "closed", "down", "saturated", "wait"]:
        raise ValueError("La descomposición de vacíos está programada para el orden batería, horario, caída, saturación, espera")
    known = known or {}
    S, O, K = T.shape
    C = up_site.shape[1]
    B = soc.shape[1]
    valid = grp.valid
    E, D, repl = grp.E, grp.D, grp.repl
    cap = (soc - prm.soc_reserve) * prm.battery_kwh  # (S, B)
    bat = E[None, None] <= cap[:, :, None, None]  # (S, B, O, K)
    base = np.broadcast_to(valid[None] & (open_ if open_ is not None else True), (S, O, K))
    margin = soc[:, None, :, None, None] - E[None, None, None] / prm.battery_kwh - prm.soc_reserve  # (S,1,B,O,K)
    risk = np.maximum(0.0, prm.risk_margin - margin)

    def feasibility(Tx, upx, Wx, satx):
        up = upx[:, :, grp.site]  # (S, C, O, K)
        W = Wx[:, :, grp.site]
        sat = satx[:, :, grp.site]
        with np.errstate(invalid="ignore"):
            wait_ok = W <= prm.wait_max_min
        F = base[:, None, None] & bat[:, None] & up[:, :, None] & wait_ok[:, :, None]
        return up, W, sat, wait_ok, F

    up, W, sat, wait_ok, F = feasibility(T, up_site, wait_site, sat_site)
    Tk = known.get("T", T)
    if known:
        up_k, W_k, _sat_k, wait_ok_k, F_k = feasibility(Tk, known.get("up_site", up_site), known.get("wait_site", wait_site), known.get("sat_site", sat_site))
    else:
        up_k, W_k, wait_ok_k, F_k = up, W, wait_ok, F
    empty_known = ~F_k.any(axis=-1)
    empty = ~F.any(axis=-1)

    TW_k = Tk[:, None] + np.where(up_k, W_k, 0.0)  # (S, C, O, K)
    T_b = np.broadcast_to(Tk[:, None, None], F_k.shape)
    E_b = np.broadcast_to(E[None, None, None], F_k.shape)
    scores = {
        "fastest": T_b,
        "energy": E_b,
        "nearest": np.broadcast_to(D[None, None, None], F_k.shape),
        "min_tw": np.broadcast_to(TW_k[:, :, None], F_k.shape),
        "composite": TW_k[:, :, None] + prm.w_energy * E[None, None, None] + prm.w_risk * risk,
        "replenish": np.broadcast_to((TW_k + repl[None, None])[:, :, None], F_k.shape),
    }
    sI = np.arange(S)[:, None, None, None]
    cI = np.arange(C)[None, :, None, None]
    bI = np.arange(B)[None, None, :, None]
    oI = np.arange(O)[None, None, None, :]
    soc_b = soc[np.arange(S)[:, None, None], np.arange(B)[None, None, :]][..., None]  # (S, 1, B, 1)
    out: dict[str, np.ndarray] = {"empty": empty, "empty_known": empty_known}
    with np.errstate(invalid="ignore"):
        for rule, score in scores.items():
            k = lex_argmin(F_k, score, T_b, E_b, prm.tie_tol)
            out[f"{rule}_k"] = k
            out[f"{rule}_T"] = T[sI, oI, k]
            out[f"{rule}_W"] = W[sI, cI, oI, k]
            out[f"{rule}_E"] = E[oI, k]
            out[f"{rule}_D"] = D[oI, k]
            out[f"{rule}_repl"] = repl[oI, k]
            out[f"{rule}_site"] = grp.site[oI, k]
            out[f"{rule}_margin"] = soc_b - out[f"{rule}_E"] / prm.battery_kwh - prm.soc_reserve
            out[f"{rule}_realized_feasible"] = F[sI, cI, bI, oI, k]

    # Causa del conjunto vacío (secuencial: batería, horario, sitio caído, cola saturada, espera).
    stage = {
        "battery": np.broadcast_to((valid[None, None] & bat).any(-1)[:, None], empty.shape),
        "closed": np.broadcast_to((base[:, None] & bat).any(-1)[:, None], empty.shape),
        "down": (base[:, None, None] & bat[:, None] & up[:, :, None]).any(-1),
        "saturated": (base[:, None, None] & bat[:, None] & (up & ~sat)[:, :, None]).any(-1),
    }
    cause = np.full(empty.shape, -1, dtype=np.int8)
    remaining = empty.copy()
    for name in prm.empty_order:
        hit = remaining if name == "wait" else remaining & ~stage[name]
        cause[hit] = CAUSES.index(name)
        remaining &= ~hit
    out["empty_cause"] = cause

    # Violaciones de cada candidato elegido (diagnóstico y penalización suave), en el orden del TOML.
    def first_violation(k: np.ndarray, feasible: np.ndarray) -> np.ndarray:
        v = {
            "down": ~up[sI, cI, oI, k],
            "closed": ~base[sI, oI, k],
            "battery": ~bat[sI, bI, oI, k],
            "saturated": sat[sI, cI, oI, k],
            "wait": ~wait_ok[sI, cI, oI, k],
        }
        res = np.full(empty.shape, -1, dtype=np.int8)
        remaining = ~feasible
        for name in prm.diag_order:
            hit = remaining & v[name]
            res[hit] = CAUSES.index(name)
            remaining &= ~hit
        return res

    # Diagnóstico: unfiltered fastest (min T sobre todos los candidatos, con el mismo desempate).
    ku = lex_argmin(np.broadcast_to(valid[None, None, None], F.shape), T_b, T_b, E_b, prm.tie_tol)
    out["diag_k"] = ku
    out["diag_feasible"] = F[sI, cI, bI, oI, ku]
    out["diag_cause"] = first_violation(ku, out["diag_feasible"])

    # Penalización suave: compuesta + M x (número de restricciones violadas), sobre todos los candidatos.
    n_viol = (
        (~bat[:, None]).astype(np.int8) + (~base)[:, None, None].astype(np.int8)
        + (~up_k)[:, :, None].astype(np.int8) + (~wait_ok_k)[:, :, None].astype(np.int8)
    )
    w_soft = np.where(up_k, np.where(np.isfinite(W_k), W_k, prm.unstable_wait_score), 0.0)
    comp_soft = Tk[:, None, None] + w_soft[:, :, None] + prm.w_energy * E[None, None, None] + prm.w_risk * risk
    all_valid = np.broadcast_to(valid[None, None, None], F.shape)
    for m in prm.soft_m:
        k = lex_argmin(all_valid, comp_soft + m * n_viol, T_b, E_b, prm.tie_tol)
        feas = F[sI, cI, bI, oI, k]
        out[f"soft{int(m)}_k"] = k
        out[f"soft{int(m)}_feasible"] = feas
        out[f"soft{int(m)}_TW"] = T[sI, oI, k] + np.where(up[sI, cI, oI, k], W[sI, cI, oI, k], 0.0)
        out[f"soft{int(m)}_cause"] = first_violation(k, feas)
    return out


# --------------------------------------------------------------------------------------------
# Acumuladores
# --------------------------------------------------------------------------------------------

class Accumulator:
    """Sumas por estado para el bootstrap pareado y conteos agregados.

    Dimensiones de las sumas por estado: (estado, hora, red, nivel, SoC). Los conjuntos vacíos se
    guardan además por estrato de carga del origen (0 = carga, 1 = otro).
    """

    def __init__(self, n_states: int, hours: list, networks: list[str], n_levels: int, n_soc: int, n_origins: int,
                 n_sites_max: int, stratum: np.ndarray, soft_m: list[float], base_level: int,
                 reg_t_bin: float, reg_t_bins: int, reg_e_bin: float, reg_e_bins: int):
        self.dims = (n_states, len(hours), len(networks), n_levels, n_soc)
        self.hours = list(hours)
        self.networks = list(networks)
        self.stratum = stratum.astype(np.int64)
        self.soft_m = [int(m) for m in soft_m]
        self.base_level = base_level
        self.reg = (reg_t_bin, reg_t_bins, reg_e_bin, reg_e_bins)
        z = lambda *extra: np.zeros(self.dims + extra, dtype=np.float64)  # noqa: E731
        self.n_dec = z()
        self.n_nonempty = z()
        self.empty_stratum = z(2)
        self.dec_stratum = z(2)
        self.empty_cause = z(len(CAUSES))
        self.rule = z(len(RULES), len(RULE_SUMS))
        self.diag = z(len(CAUSES))
        self.soft = z(len(self.soft_m), len(SOFT_SUMS))
        H, N, C, B = self.dims[1:]
        self.site_counts = np.zeros((H, N, C, B, len(RULES), n_sites_max), dtype=np.int64)
        self.empty_by_origin = np.zeros((H, N, C, B, n_origins), dtype=np.int64)
        self.hist_t = np.zeros((N, B, len(RULES), reg_t_bins), dtype=np.int64)
        self.hist_e = np.zeros((N, B, len(RULES), reg_e_bins), dtype=np.int64)

    def add(self, s0: int, h: int, n: int, res: dict[str, np.ndarray]) -> None:
        with np.errstate(invalid="ignore"):
            self._add(s0, h, n, res)

    def _add(self, s0: int, h: int, n: int, res: dict[str, np.ndarray]) -> None:
        empty = res["empty"]  # (S, C, B, O)
        S, C, B, O = empty.shape
        sl = (slice(s0, s0 + S), h, n)
        ne = ~res["empty_known"]
        self.n_dec[sl] += O
        self.n_nonempty[sl] += ne.sum(-1)
        for g in (0, 1):
            m = self.stratum == g
            self.empty_stratum[sl + (Ellipsis, g)] += empty[..., m].sum(-1)
            self.dec_stratum[sl + (Ellipsis, g)] += m.sum()
        for ci in range(len(CAUSES)):
            self.empty_cause[sl + (Ellipsis, ci)] += (res["empty_cause"] == ci).sum(-1)
        self.empty_by_origin[h, n] += empty.sum(0)
        tw_ref = res["min_tw_T"] + res["min_tw_W"]
        e_ref = res["energy_E"]
        t_bin, t_bins, e_bin, e_bins = self.reg
        J = self.site_counts.shape[-1]
        key_base = (np.arange(C)[None, :, None, None] * B + np.arange(B)[None, None, :, None]) * J
        bsel = np.broadcast_to(np.arange(B)[None, :, None], (S, B, O))
        for ri, rule in enumerate(RULES):
            Tm, Wm, Em = res[f"{rule}_T"], res[f"{rule}_W"], res[f"{rule}_E"]
            TW = Tm + Wm
            reg_t = np.where(ne, TW - tw_ref, 0.0)
            reg_e = np.where(ne, Em - e_ref, 0.0)
            vals = {
                "T": Tm, "W": Wm, "TW": TW, "E": Em, "D": res[f"{rule}_D"], "repl": res[f"{rule}_repl"],
                "margin": res[f"{rule}_margin"], "regTW": reg_t, "regTW_pos": reg_t > 1e-9,
                "regE": reg_e, "regE_pos": reg_e > 1e-9, "realized_infeasible": ~res[f"{rule}_realized_feasible"],
            }
            for mi, name in enumerate(RULE_SUMS):
                self.rule[sl + (Ellipsis, ri, mi)] += np.where(ne, vals[name], 0.0).sum(-1)
            key = key_base + res[f"{rule}_site"]
            self.site_counts[h, n, :, :, ri, :] += np.bincount(key[ne].ravel(), minlength=C * B * J).reshape(C, B, J)
            nb = ne[:, self.base_level]
            rt = np.clip(np.floor(np.maximum(reg_t[:, self.base_level], 0.0) / t_bin), 0, t_bins - 1).astype(np.int64)
            re = np.clip(np.floor(np.maximum(reg_e[:, self.base_level], 0.0) / e_bin), 0, e_bins - 1).astype(np.int64)
            self.hist_t[n, :, ri] += np.bincount((bsel * t_bins + rt)[nb], minlength=B * t_bins).reshape(B, t_bins)
            self.hist_e[n, :, ri] += np.bincount((bsel * e_bins + re)[nb], minlength=B * e_bins).reshape(B, e_bins)
        for ci in range(len(CAUSES)):
            self.diag[sl + (Ellipsis, ci)] += (res["diag_cause"] == ci).sum(-1)
        for mi, m in enumerate(self.soft_m):
            feas = res[f"soft{m}_feasible"]
            reg = np.where(feas & ne, res[f"soft{m}_TW"] - tw_ref, 0.0)
            vals = {"infeasible": ~feas, "forced": empty, "feasible": feas & ne, "regTW": reg, "regTW_pos": reg > 1e-9}
            for ci, cname in enumerate(CAUSES):
                vals[f"cause_{cname}"] = res[f"soft{m}_cause"] == ci
            for si, name in enumerate(SOFT_SUMS):
                self.soft[sl + (Ellipsis, mi, si)] += vals[name].sum(-1)

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "n_dec": self.n_dec, "n_nonempty": self.n_nonempty, "empty_stratum": self.empty_stratum,
            "dec_stratum": self.dec_stratum, "empty_cause": self.empty_cause, "rule": self.rule,
            "diag": self.diag, "soft": self.soft, "site_counts": self.site_counts,
            "empty_by_origin": self.empty_by_origin, "hist_t": self.hist_t, "hist_e": self.hist_e,
        }
