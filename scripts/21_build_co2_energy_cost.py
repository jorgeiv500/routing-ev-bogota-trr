"""CO2 y costo de energía de los desvíos de carga (etapa 2, C11; especificación de la fase 2, sección 11).

Separa tres cosas, por decisión atendida, en el nivel base (q 0,27; rho 0,6), con IC por bootstrap pareado:
1. Efecto de electrificar: CO2 de recorrer los mismos caminos elegidos con un furgón diésel comparable
   (consumo y factor del ACPM) frente al furgón eléctrico (energía del camino por el factor de la red).
   Es una comparación de intensidad sobre caminos idénticos, no de flotas.
2. Efecto de la regla: diferencia de CO2 eléctrico y de costo de energía entre cada regla y min(T+W)
   sobre el mismo conjunto factible (mismas decisiones).
3. Efecto de la información (RQ3): diferencia de energía realizada, y de su CO2 y costo, entre los
   regímenes estático o de disponibilidad y el completo, sobre las decisiones que cargan con los dos.
"Energy cost": energía repuesta del desvío por la tarifa de recarga pública del sitio elegido (campo de
precio de la capa SDM; sitios sin precio con la tarifa supuesta del TOML), en COP y en USD con la TRM
fechada del TOML. No es un costo de operación.
Parámetros en [co2_cost] del TOML (cada uno con su fuente o rótulo de supuesto).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import importlib.util
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402
from routing_ev.r1_io import r1_paths, write_manifest  # noqa: E402

_spec = importlib.util.spec_from_file_location("sum16", ROOT / "scripts" / "16_summarize_rq1_rq2.py")
sum16 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sum16)


def main() -> int:
    started = datetime.now(timezone.utc)
    cfg = load_config()
    cc = cfg["co2_cost"]
    paths = r1_paths(cfg)
    proc, tables = paths["processed_dir"], paths["tables_dir"]
    bcfg = cfg["experiment"]["bootstrap"]
    boot = sum16.Boot(int(cfg["experiment"]["n_states"]), int(bcfg["n"]), int(bcfg["seed"]), float(bcfg["confidence"]))
    a = dict(np.load(proc / "stage2_main_fixed_rq12_state_sums.npz"))
    m = json.loads((proc / "stage2_main_fixed_rq12_meta.json").read_text(encoding="utf-8"))
    nets, socs, rules, rs = m["dims"]["network"], m["dims"]["soc"], m["rules"], m["rule_sums"]
    grid = float(cc["grid_factor_kg_per_kwh"])
    grids = [grid] + [float(g) for g in cc["grid_factor_sensitivity_kg_per_kwh"]]
    kg_per_l = float(cc["diesel_kg_co2_per_gal"]) / float(cc["liters_per_gallon"])
    diesels = [float(cc["diesel_l_per_km"])] + [float(d) for d in cc["diesel_l_per_km_sensitivity"]]
    trm = float(cc["trm_cop_per_usd"])
    cost = a["cost_cop"]  # (S, H, N, 1, B, rules)
    rows, nums, dens, meta_rows = [], [], [], []
    for n, net in enumerate(nets):
        for blab, bsel in [(f"{b:.2f}", [j]) for j, b in enumerate(socs)] + [("todos", list(range(len(socs))))]:
            ne = a["n_nonempty"][:, :, n, 0][:, :, bsel].sum((1, 2))
            R = a["rule"][:, :, n, 0][:, :, bsel].sum((1, 2))  # (S, rules, sums)
            Cc = cost[:, :, n, 0][:, :, bsel].sum((1, 2))  # (S, rules)
            ref = rules.index("min_tw")
            for ri, rule in enumerate(rules):
                E = R[:, ri, rs.index("E")]
                D = R[:, ri, rs.index("D")]
                base = {"network": net, "soc": blab, "rule": rule, "served_decisions": float(ne.sum())}
                items = [("energy_kwh", E), ("distance_km", D),
                         ("energy_cost_cop", Cc[:, ri]), ("energy_cost_usd", Cc[:, ri] / trm),
                         ("rule_minus_min_tw_energy_kwh", E - R[:, ref, rs.index("E")]),
                         ("rule_minus_min_tw_energy_cost_cop", Cc[:, ri] - Cc[:, ref]),
                         ("rule_minus_min_tw_energy_cost_usd", (Cc[:, ri] - Cc[:, ref]) / trm)]
                for g in grids:
                    items += [(f"co2_electric_kg_grid{g:.3f}", E * g), (f"rule_minus_min_tw_co2_electric_kg_grid{g:.3f}", (E - R[:, ref, rs.index("E")]) * g)]
                for dl in diesels:
                    items.append((f"co2_diesel_same_paths_kg_{dl:.3f}Lkm", D * dl * kg_per_l))
                    for g in grids:
                        items.append((f"electrification_saving_kg_{dl:.3f}Lkm_grid{g:.3f}", D * dl * kg_per_l - E * g))
                for name, num in items:
                    rows.append({**base, "metric": name})
                    nums.append(num)
                    dens.append(ne)
    p, lo, hi = boot.ratio(np.column_stack(nums), np.column_stack(dens))
    t = pd.DataFrame(rows)
    t["value"], t["ci_lo"], t["ci_hi"] = p, lo, hi
    # Porcentaje de reducción por electrificar (punto, sobre los promedios).
    pct = []
    for (net, soc, rule), g in t.groupby(["network", "soc", "rule"], sort=False):
        v = g.set_index("metric")["value"]
        for dl in diesels:
            for gr in grids:
                dz = v[f"co2_diesel_same_paths_kg_{dl:.3f}Lkm"]
                el = v[f"co2_electric_kg_grid{gr:.3f}"]
                pct.append({"network": net, "soc": soc, "rule": rule, "metric": f"electrification_reduction_pct_{dl:.3f}Lkm_grid{gr:.3f}",
                            "value": 100 * (dz - el) / dz, "ci_lo": np.nan, "ci_hi": np.nan, "served_decisions": g["served_decisions"].iloc[0]})
    t = pd.concat([t, pd.DataFrame(pct)], ignore_index=True)
    out1 = tables / "table_c11_co2_energy_cost_by_rule.csv"
    t.to_csv(out1, index=False)

    # Efecto de la información (RQ3, min(T+W), nivel base, todos los SoC): energía sobre las decisiones que cargan con los dos regímenes.
    r = dict(np.load(proc / "stage2_main_fixed_rq3.npz"))
    m3 = json.loads((proc / "stage2_main_fixed_meta.json").read_text(encoding="utf-8"))
    PS = m3["pair_sums"]
    irows, inum, iden = [], [], []
    for n, net in enumerate(m3["dims"]["network"]):
        Y = r["pairs"][:, n, 0].sum(1)  # (S, P, 7)
        for pi, (ra, rb) in enumerate(m3["pairs"]):
            reg_a, rule = ra.split("|")
            reg_b = rb.split("|")[0]
            dE = Y[:, pi, PS.index("energy_a")] - Y[:, pi, PS.index("energy_b")]
            nb = Y[:, pi, PS.index("n_both")]
            base = {"network": net, "rule": rule, "regime_a": reg_a, "regime_b": reg_b, "both_charged": float(nb.sum())}
            for name, num in [("energy_a_minus_b_kwh", dE)] + [(f"co2_a_minus_b_kg_grid{g:.3f}", dE * g) for g in grids]:
                irows.append({**base, "metric": name}); inum.append(num); iden.append(nb)
    p, lo, hi = boot.ratio(np.column_stack(inum), np.column_stack(iden))
    it = pd.DataFrame(irows)
    it["value"], it["ci_lo"], it["ci_hi"] = p, lo, hi
    out2 = tables / "table_c11_information_energy_co2.csv"
    it.to_csv(out2, index=False)

    # Parámetros usados, con fuente.
    params = pd.DataFrame([
        {"parameter": "grid_factor_kg_per_kwh", "value": grid, "source": "UPME 2024 (upme2024sinfe), p. 4: factor para inventarios de GEI, 0,220 t CO2eq/MWh"},
        *[{"parameter": "grid_factor_sensitivity_kg_per_kwh", "value": g, "source": "UPME 2024, p. 4: margen combinado, otros proyectos, primer periodo crediticio"} for g in grids[1:]],
        {"parameter": "diesel_kg_co2_per_gal", "value": float(cc["diesel_kg_co2_per_gal"]), "source": "Decreto 926 de 2017, Anexo técnico IV (ACPM)"},
        {"parameter": "diesel_kg_co2_per_l", "value": kg_per_l, "source": "derivado: 10,133 / 3,785411784 L por galón"},
        {"parameter": "diesel_l_per_km", "value": diesels[0], "source": "Kin, Hopman y Quak 2021, Tabla 5, furgón grande convencional (parámetro de escenario TCO)"},
        *[{"parameter": "diesel_l_per_km_sensitivity", "value": d, "source": "Kin, Hopman y Quak 2021, Tabla 5, furgón pequeño convencional"} for d in diesels[1:]],
        {"parameter": "tariff_missing_cop_per_kwh", "value": float(cc["tariff_missing_cop_per_kwh"]), "source": "supuesto de escenario: tarifa de la Operadora Distrital en la capa SDM 2026"},
        {"parameter": "trm_cop_per_usd", "value": trm, "source": f"TRM, datos.gov.co 32sa-8pi3, vigente {cc['trm_valid_from']} a {cc['trm_valid_to']}"},
    ])
    prices = []
    for net, vals in m3["site_price_cop_per_kwh"].items():
        for key, v in zip(m3["site_keys"][net], vals):
            prices.append({"network": net, "site_key": key, "tariff_cop_per_kwh": v})
    sites = pd.read_csv(proc / "charger_sites_r1.csv")[["site_key", "site_name", "price_cop_per_kwh", "price_status"]]
    prices = pd.DataFrame(prices).merge(sites, on="site_key", how="left")
    out3 = tables / "table_c11_parameters.csv"
    params.to_csv(out3, index=False)
    out4 = tables / "table_c11_site_tariffs.csv"
    prices.to_csv(out4, index=False)
    write_manifest(
        paths["logs_dir"] / "build_co2_energy_cost_manifest.json",
        script="scripts/21_build_co2_energy_cost.py",
        task="Etapa 2, C11: CO2 por electrificar, por regla y por información; costo de energía con tarifa pública",
        started=started,
        inputs=[Path(__file__), proc / "stage2_main_fixed_rq12_state_sums.npz", proc / "stage2_main_fixed_rq12_meta.json",
                proc / "stage2_main_fixed_rq3.npz", proc / "stage2_main_fixed_meta.json", proc / "charger_sites_r1.csv"],
        outputs=[out1, out2, out3, out4],
        seed=int(bcfg["seed"]),
        extra={"co2_cost": cc},
    )
    sel = t.loc[t["soc"].eq("todos") & t["metric"].isin(["energy_kwh", f"co2_electric_kg_grid{grid:.3f}", f"co2_diesel_same_paths_kg_{diesels[0]:.3f}Lkm",
                                                        "energy_cost_cop", "rule_minus_min_tw_energy_cost_cop"])]
    print(sel.pivot_table(index=["network", "rule"], columns="metric", values="value").to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
