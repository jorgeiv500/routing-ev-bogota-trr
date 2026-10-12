"""Comparación Copernicus GLO-30 frente a FABDEM y validación de la sección 4b (etapa 1, D23).

Lee las salidas de `13` (Copernicus) y `13 --dem fabdem` y aplica la regla de la especificación 4b:

1. Pendiente media absoluta (por longitud) en troncales y primarias de la sabana: aristas cuyos dos
   nodos quedan por debajo del techo de la sabana (alturas FABDEM sin suavizar). Debe quedar
   "cercana a cero": el umbral numérico lo fija [energy.dem_validation].max_mean_abs_grade
   (criterio del analista; la especificación no da número).
2. Coherencia de las alturas de los orígenes: un modelo sin edificios ni árboles no debe quedar por
   encima del de superficie (tolerancia en el TOML) y la diferencia mediana debe ser pequeña. Se
   listan los orígenes por encima del techo de la sabana con su localidad.
3. Veredicto: si el modelo candidato pasa 1 y 2, la energía con pendiente es el modelo principal
   con ese DEM; si no, el modelo principal es el consumo plano y la pendiente queda como
   sensibilidad. 14 lee el veredicto de `table_dem_validation.csv`.

Además recalcula, para cada ventana de suavizado, la pendiente de la sabana con los dos DEM (mismas
funciones de 13). Todo parámetro sale de [energy] y [energy.dem_validation].
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import importlib.util
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402
from routing_ev.r1_io import r1_paths, write_manifest  # noqa: E402

_spec = importlib.util.spec_from_file_location("energy13", ROOT / "scripts" / "13_build_energy_model.py")
energy13 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(energy13)

SUFFIX = {"copernicus": "", "fabdem": "_fabdem"}


def _wmean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.average(values, weights=weights)) if weights.sum() > 0 else float("nan")


def main() -> int:
    started = datetime.now(timezone.utc)
    cfg = load_config()
    ecfg = cfg["energy"]
    vcfg = ecfg["dem_validation"]
    paths = r1_paths(cfg)
    proc, tables = paths["processed_dir"], paths["tables_dir"]
    cand, ref = str(vcfg["candidate"]), str(vcfg["reference"])
    classes = list(vcfg["sabana_classes"])
    ceiling = float(vcfg["sabana_max_node_elevation_m"])
    ceilings = [ceiling] + [float(x) for x in vcfg["sabana_ceiling_sensitivity_m"]]
    clip = float(ecfg["grade_clip_abs"])
    windows = [float(ecfg["smoothing_window_m"])] + [float(x) for x in ecfg["smoothing_window_sensitivity_m"]]

    inputs: list[Path] = [Path(__file__), ROOT / "scripts" / "13_build_energy_model.py"]
    nodes = {}
    edges = {}
    for dem, sfx in SUFFIX.items():
        npath = proc / f"node_elevation_r1{sfx}.parquet"
        epath = proc / f"edge_energy_r1{sfx}.parquet"
        inputs += [npath, epath]
        nodes[dem] = pd.read_parquet(npath, columns=["node", "z_raw_m", "z_smoothed_m", "z_m"])
        edges[dem] = pd.read_parquet(epath, columns=["u", "v", "highway", "length_m", "grade", "dz_m"])
    assert nodes[cand]["node"].equals(nodes[ref]["node"]), "Los nodos de los dos DEM no coinciden"
    assert edges[cand][["u", "v"]].equals(edges[ref][["u", "v"]]), "Las aristas de los dos DEM no coinciden"

    node_index = {n: k for k, n in enumerate(nodes[cand]["node"])}
    e = edges[cand]
    u = e["u"].map(node_index).to_numpy()
    v = e["v"].map(node_index).to_numpy()
    length = e["length_m"].to_numpy()
    hw = e["highway"].to_numpy()
    z_cand_raw = nodes[cand]["z_raw_m"].to_numpy()
    in_sabana_by_ceiling = {c: (z_cand_raw[u] <= c) & (z_cand_raw[v] <= c) for c in ceilings}
    is_class = np.isin(hw, classes)

    # Segmentos no dirigidos para recalcular el suavizado por ventana (como en 13).
    pair = np.sort(np.c_[u, v], axis=1)
    seg = pd.DataFrame({"a": pair[:, 0], "b": pair[:, 1], "length_m": length}).drop_duplicates(["a", "b"]).reset_index(drop=True)
    seg_first = pd.DataFrame({"a": pair[:, 0], "b": pair[:, 1], "idx": np.arange(len(e))}).drop_duplicates(["a", "b"])["idx"].to_numpy()

    # 1. Pendiente de la sabana por DEM, ventana y techo (por segmento, sin contar dos veces el doble sentido).
    rows = []
    for dem in SUFFIX:
        z_raw = nodes[dem]["z_raw_m"].to_numpy()
        for window in windows:
            if window == windows[0]:
                z = nodes[dem]["z_m"].to_numpy()
            else:
                _, z = energy13.node_heights(z_raw, seg, window, clip)
            grade = np.abs(z[v] - z[u]) / length
            for c in ceilings:
                mask = np.zeros(len(e), dtype=bool)
                mask[seg_first] = True
                m = mask & is_class & in_sabana_by_ceiling[c]
                rows.append(
                    {
                        "dem": dem,
                        "smoothing_window_m": window,
                        "sabana_ceiling_m": c,
                        "classes": "+".join(classes),
                        "segments": int(m.sum()),
                        "length_km": float(length[m].sum() / 1000.0),
                        "mean_abs_grade_by_length": _wmean(grade[m], length[m]),
                        "share_length_abs_grade_above_0.02": float(length[m & (grade > 0.02)].sum() / length[m].sum()),
                        "share_length_abs_grade_above_0.05": float(length[m & (grade > 0.05)].sum() / length[m].sum()),
                    }
                )
    sabana = pd.DataFrame(rows)
    out_sabana = tables / "table_dem_sabana_grade_by_window.csv"
    sabana.to_csv(out_sabana, index=False)

    # 2. Comparación por clase vial (ventana base) y métricas de energía del recorrido de prueba.
    comp_rows = []
    mask_seg = np.zeros(len(e), dtype=bool)
    mask_seg[seg_first] = True
    for dem in SUFFIX:
        grade = np.abs(edges[dem]["grade"].to_numpy())
        for cls in ["trunk", "primary", "secondary", "tertiary", "residential", "service"]:
            m = mask_seg & (hw == cls)
            comp_rows.append({"dem": dem, "group": cls, "metric": "mean_abs_grade_by_length", "value": _wmean(grade[m], length[m])})
            comp_rows.append({"dem": dem, "group": cls, "metric": "share_length_abs_grade_above_0.05", "value": float(length[m & (grade > 0.05)].sum() / length[m].sum())})
        z = nodes[dem]["z_raw_m"].to_numpy()
        for q in (0.01, 0.5, 0.99):
            comp_rows.append({"dem": dem, "group": "nodos", "metric": f"z_raw_q{q}", "value": float(np.quantile(z, q))})
        summ = pd.read_csv(tables / f"table_edge_grade_summary{SUFFIX[dem]}.csv").set_index("item")["value"]
        inputs.append(tables / f"table_edge_grade_summary{SUFFIX[dem]}.csv")
        for item in ["segments_smoothed_grade_above_cap", "nodes_lowered_by_grade_cap", "edges_negative_energy_media", "edges_negative_routing_weight_media"]:
            comp_rows.append({"dem": dem, "group": "red", "metric": item, "value": float(summ[item])})
        test = pd.read_csv(tables / f"table_energy_test_paths_summary{SUFFIX[dem]}.csv")
        inputs.append(tables / f"table_energy_test_paths_summary{SUFFIX[dem]}.csv")
        for _, r in test.loc[test["network"].eq("todas") & test["model"].str.startswith("e_grade")].iterrows():
            comp_rows.append({"dem": dem, "group": f"recorrido de prueba, {r['model']}", "metric": "kwh_per_km_pooled", "value": float(r["kwh_per_km_pooled"])})
            comp_rows.append({"dem": dem, "group": f"recorrido de prueba, {r['model']}", "metric": "pct_diff_vs_flat_pooled", "value": float(r["pct_diff_vs_flat_pooled"])})
            comp_rows.append({"dem": dem, "group": f"recorrido de prueba, {r['model']}", "metric": "kwh_per_km_p05", "value": float(r["kwh_per_km_p05"])})
            comp_rows.append({"dem": dem, "group": f"recorrido de prueba, {r['model']}", "metric": "kwh_per_km_p95", "value": float(r["kwh_per_km_p95"])})
        win = pd.read_csv(tables / f"table_energy_smoothing_window_sensitivity{SUFFIX[dem]}.csv")
        inputs.append(tables / f"table_energy_smoothing_window_sensitivity{SUFFIX[dem]}.csv")
        for _, r in win.iterrows():
            grp = f"ventana {r['smoothing_window_m']:g} m, carga {r['payload']}"
            comp_rows.append({"dem": dem, "group": grp, "metric": "pct_diff_vs_flat_pooled", "value": float(r["pct_diff_vs_flat_pooled"])})
            comp_rows.append({"dem": dem, "group": grp, "metric": "climb_m_per_km_pooled", "value": float(r["climb_m_per_km_pooled"])})
    comp = pd.DataFrame(comp_rows).pivot_table(index=["group", "metric"], columns="dem", values="value", sort=False).reset_index()
    comp.columns.name = None
    comp = comp[["group", "metric", ref, cand]]
    comp["difference_candidate_minus_reference"] = comp[cand] - comp[ref]
    out_comp = tables / "table_dem_comparison_copernicus_fabdem.csv"
    comp.to_csv(out_comp, index=False)

    # 3. Alturas de los orígenes.
    origins_path = proc / "bogota_origin_nodes.csv"
    inputs.append(origins_path)
    origins = pd.read_csv(origins_path)
    zc = nodes[cand].set_index("node")["z_raw_m"]
    zr = nodes[ref].set_index("node")["z_raw_m"]
    org = origins[["zone_id", "UTAMNombre", "LOCNombre", "node", "freight_stratum"]].copy()
    org[f"z_{ref}_m"] = org["node"].map(zr).to_numpy()
    org[f"z_{cand}_m"] = org["node"].map(zc).to_numpy()
    org["reference_minus_candidate_m"] = org[f"z_{ref}_m"] - org[f"z_{cand}_m"]
    org["above_sabana_ceiling"] = org[f"z_{cand}_m"] > ceiling
    out_org = tables / "table_dem_origin_elevations.csv"
    org.sort_values(f"z_{cand}_m", ascending=False).to_csv(out_org, index=False)

    # 4. Validación y veredicto.
    tol = float(vcfg["reference_tolerance_m"])
    base = sabana.loc[(sabana["smoothing_window_m"] == windows[0]) & (sabana["sabana_ceiling_m"] == ceiling)].set_index("dem")
    share_below = float((org[f"z_{cand}_m"] <= org[f"z_{ref}_m"] + tol).mean())
    median_abs = float(org["reference_minus_candidate_m"].abs().median())
    checks = [
        {
            "criterion": "1. pendiente media absoluta en troncales y primarias de la sabana (ventana base, techo base)",
            "dem": cand,
            "value": float(base.loc[cand, "mean_abs_grade_by_length"]),
            "reference_dem_value": float(base.loc[ref, "mean_abs_grade_by_length"]),
            "threshold": f"<= {float(vcfg['max_mean_abs_grade'])}",
            "passes": bool(base.loc[cand, "mean_abs_grade_by_length"] <= float(vcfg["max_mean_abs_grade"])),
        },
        {
            "criterion": f"2a. proporción de orígenes con altura {cand} <= {ref} + {tol:g} m",
            "dem": cand,
            "value": share_below,
            "reference_dem_value": np.nan,
            "threshold": f">= {float(vcfg['min_share_origins_candidate_below_reference'])}",
            "passes": bool(share_below >= float(vcfg["min_share_origins_candidate_below_reference"])),
        },
        {
            "criterion": "2b. diferencia absoluta mediana de altura en los orígenes (m)",
            "dem": cand,
            "value": median_abs,
            "reference_dem_value": np.nan,
            "threshold": f"<= {float(vcfg['max_median_abs_origin_diff_m'])}",
            "passes": bool(median_abs <= float(vcfg["max_median_abs_origin_diff_m"])),
        },
        {
            "criterion": "2c. orígenes por encima del techo de la sabana (informativo; ver table_dem_origin_elevations.csv)",
            "dem": cand,
            "value": float(org["above_sabana_ceiling"].sum()),
            "reference_dem_value": np.nan,
            "threshold": "informativo",
            "passes": True,
        },
    ]
    sens_ok = sabana.loc[(sabana["dem"] == cand) & (sabana["smoothing_window_m"] == windows[0]), "mean_abs_grade_by_length"].le(float(vcfg["max_mean_abs_grade"])).all()
    checks.append(
        {
            "criterion": "1s. criterio 1 con los techos de sensibilidad (informativo)",
            "dem": cand,
            "value": float(sabana.loc[(sabana["dem"] == cand) & (sabana["smoothing_window_m"] == windows[0]), "mean_abs_grade_by_length"].max()),
            "reference_dem_value": float(sabana.loc[(sabana["dem"] == ref) & (sabana["smoothing_window_m"] == windows[0]), "mean_abs_grade_by_length"].min()),
            "threshold": f"máximo <= {float(vcfg['max_mean_abs_grade'])}",
            "passes": bool(sens_ok),
        }
    )
    decisive = [c for c in checks if c["criterion"][:2] in ("1.", "2a", "2b")]
    passes = all(c["passes"] for c in decisive)
    verdict = {
        "criterion": "VEREDICTO",
        "dem": cand,
        "value": float(passes),
        "reference_dem_value": np.nan,
        "threshold": "pasa 1, 2a y 2b",
        "passes": passes,
        "energy_main_model": f"grade_{cand}" if passes else "flat",
        "energy_main_dem": cand if passes else "",
        "smoothing_window_m": windows[0],
    }
    validation = pd.DataFrame(checks + [verdict])
    out_val = tables / "table_dem_validation.csv"
    validation.to_csv(out_val, index=False)

    write_manifest(
        paths["logs_dir"] / "compare_dem_models_manifest.json",
        script="scripts/13b_compare_dem_models.py",
        task="Etapa 1, D23 (especificación 4b)",
        started=started,
        inputs=inputs,
        outputs=[out_sabana, out_comp, out_org, out_val],
        extra={"verdict": verdict, "validation_parameters": vcfg},
    )
    print(validation.to_string(index=False))
    print(sabana.loc[sabana["sabana_ceiling_m"] == ceiling].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
