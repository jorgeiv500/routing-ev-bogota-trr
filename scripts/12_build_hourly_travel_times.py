"""C16 (R2.42, R2.58, R1.3). Tiempo de viaje por arista y hora con velocidades Waze de la SDM.

Pasos (especificación de la fase 2, sección 3, puntos 1 y 2; decisión D16):
1. Lee la capa Waze de la SDM (1.171 tramos dirigidos; velocidad por hora 0 a 23; el alias del campo en
   el mapa web de la SDM es "Promedio hábil septiembre 2025"). Interpola en tiempo circular las horas que
   faltan en un tramo y lo registra.
2. Asocia cada tramo con datos a las aristas dirigidas de 02: punto medio de la arista a <= 20 m del
   tramo, diferencia de rumbo <= 30 grados y al menos la mitad de la arista dentro de la franja.
3. Tiempo de la arista a la hora h: si está asociada, longitud / velocidad Waze de esa hora. Si no,
   tiempo de flujo libre de 02 dividido por el factor horario de su clase vial, que es la mediana, entre
   aristas asociadas de la clase, de v(h) / v(hora nocturna de referencia). El factor es de velocidad:
   el tiempo se divide por él.

Salidas en [traffic].output_dir, [traffic].tables_dir y [traffic].logs_dir. Ninguna constante de modelo
en el código: todo sale de la sección [traffic] del TOML.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import sys
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import config_path, load_config  # noqa: E402
from routing_ev.traffic_matching import (  # noqa: E402
    environment_record,
    file_record,
    load_directed_edges,
    match_edges_to_lines,
)

SOURCE_LABELS = ["waze", "waze_interpolada", "factor_clase", "factor_respaldo"]


def _circular_fill(values: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """Interpolación lineal en tiempo circular (la hora 23 es vecina de la 0)."""
    observed = ~np.isnan(values)
    if observed.all():
        return values.copy()
    if observed.sum() < 2:
        raise ValueError("Un tramo tiene menos de dos horas observadas; no se puede interpolar.")
    h_obs = hours[observed].astype(float)
    v_obs = values[observed]
    h_ext = np.concatenate([h_obs - 24.0, h_obs, h_obs + 24.0])
    v_ext = np.concatenate([v_obs, v_obs, v_obs])
    filled = values.copy()
    filled[~observed] = np.interp(hours[~observed].astype(float), h_ext, v_ext)
    return filled


def load_waze(path: Path, hours: list[int], epsg: int) -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame, dict]:
    raw = gpd.read_file(path, engine="pyogrio")
    summary: dict[str, object] = {
        "records": int(len(raw)),
        "tids": int(raw["tid"].nunique()),
        "records_null_hour": int(raw["hora"].isna().sum()),
        "records_null_speed": int(raw["vel_km_h"].isna().sum()),
    }
    geoms_per_tid = raw.groupby("tid")["geometry"].apply(lambda s: s.to_wkb().nunique())
    if (geoms_per_tid != 1).any():
        raise ValueError("Algún tramo Waze cambia de geometría entre horas.")
    data = raw[raw["hora"].notna() & raw["vel_km_h"].notna()].copy()
    data["hora"] = data["hora"].astype(int)
    if data.duplicated(["tid", "hora"]).any():
        raise ValueError("Hay tramo y hora repetidos en la capa Waze.")
    # Fecha_Hora (UTC) frente a hora local (UTC-5): comprobación de que 'hora' es la hora local.
    stamp = pd.to_datetime(data["Fecha_Hora"], unit="ms", utc=True)
    local = stamp.dt.tz_convert("America/Bogota")
    summary["fecha_hora_min_utc"] = stamp.min().isoformat()
    summary["fecha_hora_max_utc"] = stamp.max().isoformat()
    summary["fecha_hora_local_dates"] = sorted({d.isoformat() for d in local.dt.date})
    summary["hora_equals_local_hour"] = bool((local.dt.hour.values == data["hora"].values).all())
    wide = data.pivot(index="tid", columns="hora", values="vel_km_h").reindex(columns=hours)
    wide.columns.name = "h"
    observed = wide.notna()
    hours_arr = np.asarray(hours)
    filled = wide.copy()
    for tid in wide.index[~observed.all(axis=1)]:
        filled.loc[tid] = _circular_fill(wide.loc[tid].to_numpy(dtype=float), hours_arr)
    tramos = raw.drop_duplicates("tid").set_index("tid")[["name", "geometry"]]
    names2 = data.drop_duplicates("tid").set_index("tid")["name__2"]
    tramos = tramos.join(names2)
    tramos = gpd.GeoDataFrame(tramos.reset_index(), geometry="geometry", crs=raw.crs).to_crs(epsg=epsg)
    tramos["has_speed"] = tramos["tid"].isin(wide.index)
    tramos["hours_observed"] = tramos["tid"].map(observed.sum(axis=1)).fillna(0).astype(int)
    tramos["length_m"] = tramos.geometry.length
    summary["tids_with_speed"] = int(tramos["has_speed"].sum())
    summary["tids_without_speed"] = int((~tramos["has_speed"]).sum())
    summary["tids_all_24_hours"] = int((tramos["hours_observed"] == len(hours)).sum())
    interp = [
        {"tid": int(tid), "hours_interpolated": [int(h) for h in np.asarray(hours)[~observed.loc[tid].to_numpy()]]}
        for tid in wide.index[~observed.all(axis=1)]
    ]
    summary["tids_interpolated"] = interp
    summary["speed_kph_min"] = float(np.nanmin(wide.values))
    summary["speed_kph_max"] = float(np.nanmax(wide.values))
    return tramos, filled, observed, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    t0 = time.time()
    started = datetime.now(timezone.utc)
    cfg = load_config()
    tc = cfg["traffic"]
    epsg = int(cfg["project"]["map_epsg"])
    hours = [int(h) for h in tc["hours"]]
    out_dir = ROOT / tc["output_dir"]
    tables_dir = ROOT / tc["tables_dir"]
    logs_dir = ROOT / tc["logs_dir"]
    for folder in (out_dir, tables_dir, logs_dir):
        folder.mkdir(parents=True, exist_ok=True)
    edges_path = ROOT / tc["edges_geojson"]
    waze_path = ROOT / tc["waze_geojson"]
    timings: dict[str, float] = {}

    # 1. Waze.
    t = time.time()
    tramos, speeds, observed, waze_summary = load_waze(waze_path, hours, epsg)
    timings["waze_read_s"] = round(time.time() - t, 2)
    obs_median = speeds.where(observed).median(axis=0)
    argmax_hour = int(obs_median.idxmax())
    h_ref = int(tc["reference_night_hour"])
    waze_summary["hour_of_max_median_speed"] = argmax_hour
    waze_summary["median_speed_at_reference_hour"] = float(obs_median.loc[h_ref])
    waze_summary["reference_hour_matches_argmax"] = bool(argmax_hour == h_ref)
    if argmax_hour != h_ref:
        print(f"AVISO: la hora de mayor mediana es {argmax_hour}, no la de referencia del TOML ({h_ref}).")
    tramo_speed = speeds.stack().rename("speed_kph").reset_index()
    tramo_speed["interpolated"] = ~observed.stack().to_numpy()
    tramo_speed["tid"] = tramo_speed["tid"].astype("int64")
    tramo_speed["h"] = tramo_speed["h"].astype("int8")
    tramo_speed_path = out_dir / "traffic_waze_tramo_hourly_speed.parquet"
    tramo_speed.to_parquet(tramo_speed_path, index=False, compression="zstd")

    # 2. Aristas y asociación.
    t = time.time()
    edges = load_directed_edges(edges_path, epsg)
    timings["edges_read_s"] = round(time.time() - t, 2)
    t = time.time()
    tramos_data = tramos[tramos["has_speed"]].reset_index(drop=True)
    match_classes = list(tc["match_classes"])
    cand = edges[edges["highway"].isin(match_classes)]
    cand_index = cand.index.to_numpy()
    best, all_pairs = match_edges_to_lines(
        cand.reset_index(drop=True),
        tramos_data,
        "tid",
        float(tc["waze_max_distance_m"]),
        float(tc["waze_max_bearing_diff_deg"]),
        float(tc["waze_min_overlap_fraction"]),
    )
    timings["waze_match_s"] = round(time.time() - t, 2)
    best["edge_idx"] = cand_index[best["edge_idx"].to_numpy()]
    all_pairs["edge_idx"] = cand_index[all_pairs["edge_idx"].to_numpy()]
    n_candidates = all_pairs.groupby("edge_idx")["tid"].nunique()
    edges["waze_tid"] = pd.Series(best["tid"].values, index=best["edge_idx"].values).reindex(edges.index)
    edges["matched"] = edges["waze_tid"].notna()

    match_table = edges.loc[best["edge_idx"].values, ["u", "v", "highway", "length_m", "speed_kph", "travel_min"]].copy()
    match_table["waze_tid"] = best["tid"].astype("int64").values
    match_table["dist_m"] = best["dist_m"].values
    match_table["bearing_diff_deg"] = best["bearing_diff_deg"].values
    match_table["overlap_fraction"] = best["overlap_fraction"].values
    match_table["n_candidate_tramos"] = n_candidates.reindex(best["edge_idx"].values).values
    match_path = out_dir / "traffic_waze_edge_match.parquet"
    match_table.reset_index(drop=True).to_parquet(match_path, index=False, compression="zstd")

    # Cobertura por clase vial (longitud dirigida, haversine de 02).
    principal = list(tc["principal_classes"])
    cov = edges.groupby("highway").agg(
        edges=("u", "size"),
        directed_km=("length_m", lambda s: s.sum() / 1000.0),
    )
    matched_edges = edges[edges["matched"]]
    cov_m = matched_edges.groupby("highway").agg(
        matched_edges=("u", "size"),
        matched_km=("length_m", lambda s: s.sum() / 1000.0),
    )
    cov = cov.join(cov_m, how="left").fillna({"matched_edges": 0, "matched_km": 0.0})
    cov["matched_edges"] = cov["matched_edges"].astype(int)
    cov = cov.reset_index().rename(columns={"highway": "group"})
    cov["group_type"] = "highway_class"

    def _agg_row(label: str, mask: pd.Series) -> dict[str, object]:
        sub = edges[mask]
        return {
            "group": label,
            "group_type": "aggregate",
            "edges": int(len(sub)),
            "directed_km": sub["length_m"].sum() / 1000.0,
            "matched_edges": int(sub["matched"].sum()),
            "matched_km": sub.loc[sub["matched"], "length_m"].sum() / 1000.0,
        }

    links = [f"{c}_link" for c in principal]
    agg_rows = [
        _agg_row("principal: " + "+".join(principal), edges["highway"].isin(principal)),
        _agg_row("principal con enlaces (_link)", edges["highway"].isin(principal + links)),
        _agg_row("total", pd.Series(True, index=edges.index)),
    ]
    cov = pd.concat([cov, pd.DataFrame(agg_rows)], ignore_index=True)
    cov["matched_share_km"] = cov["matched_km"] / cov["directed_km"]
    cov = cov.sort_values(["group_type", "directed_km"], ascending=[False, False])
    cov_path = tables_dir / "table_traffic_waze_match_coverage.csv"
    cov[["group_type", "group", "edges", "directed_km", "matched_edges", "matched_km", "matched_share_km"]].to_csv(
        cov_path, index=False
    )

    # Calidad de la asociación por tramo: longitud OSM asociada frente a la longitud del tramo.
    per_tramo = matched_edges.groupby("waze_tid")["length_m"].sum()
    tramos_data["matched_osm_m"] = tramos_data["tid"].map(per_tramo).fillna(0.0)
    tramos_data["matched_ratio"] = tramos_data["matched_osm_m"] / tramos_data["length_m"]
    tramo_quality = {
        "tramos_with_speed": int(len(tramos_data)),
        "tramos_with_matched_edges": int((tramos_data["matched_osm_m"] > 0).sum()),
        "tramos_without_matched_edges": int((tramos_data["matched_osm_m"] == 0).sum()),
        "matched_ratio_p10": float(tramos_data["matched_ratio"].quantile(0.10)),
        "matched_ratio_median": float(tramos_data["matched_ratio"].median()),
        "matched_ratio_p90": float(tramos_data["matched_ratio"].quantile(0.90)),
        "tramos_matched_ratio_below_0_5": int((tramos_data["matched_ratio"] < 0.5).sum()),
        "tramos_matched_ratio_above_1_5": int((tramos_data["matched_ratio"] > 1.5).sum()),
        "waze_tramos_km_with_speed": float(tramos_data["length_m"].sum() / 1000.0),
    }
    tramo_cols = ["tid", "name", "name__2", "length_m", "hours_observed", "matched_osm_m", "matched_ratio"]
    tramos_data[tramo_cols].to_csv(tables_dir / "table_traffic_waze_tramo_match_quality.csv", index=False)

    # 3. Factor horario por clase.
    speeds_arr = speeds.reindex(columns=hours)
    tid_to_row = {tid: i for i, tid in enumerate(speeds_arr.index)}
    sp = speeds_arr.to_numpy(dtype=float)
    obs = observed.reindex(columns=hours).to_numpy(dtype=bool)
    h_pos = {h: i for i, h in enumerate(hours)}
    m_rows = np.array([tid_to_row[int(t)] for t in matched_edges["waze_tid"].values])
    ratio = sp[m_rows] / sp[m_rows, h_pos[h_ref]][:, None]
    ratio_df = pd.DataFrame(ratio, columns=hours)
    ratio_df["highway"] = matched_edges["highway"].values
    own = ratio_df.groupby("highway")[hours].median()
    n_own = ratio_df.groupby("highway").size()
    pooled = ratio_df[hours].median(axis=0)
    min_edges = int(tc["class_factor_min_matched_edges"])
    fallback = dict(tc.get("class_factor_fallback", {}))
    factor_rows = []
    class_factor: dict[str, np.ndarray] = {}
    class_source: dict[str, str] = {}
    for cls in sorted(edges["highway"].unique()):
        n_cls = int(n_own.get(cls, 0))
        if n_cls >= min_edges:
            vec, src = own.loc[cls].to_numpy(), "clase"
        elif cls in fallback and int(n_own.get(fallback[cls], 0)) >= min_edges:
            vec, src = own.loc[fallback[cls]].to_numpy(), f"respaldo:{fallback[cls]}"
        else:
            vec, src = pooled.to_numpy(), "respaldo:pooled"
        class_factor[cls] = vec
        class_source[cls] = src
        for h, val in zip(hours, vec):
            factor_rows.append(
                {"highway": cls, "hour": h, "speed_factor": float(val), "matched_edges_in_class": n_cls, "factor_source": src}
            )
    for h, val in zip(hours, pooled.to_numpy()):
        factor_rows.append(
            {"highway": "_pooled", "hour": h, "speed_factor": float(val), "matched_edges_in_class": int(len(ratio_df)), "factor_source": "pooled"}
        )
    factor_table = pd.DataFrame(factor_rows)
    factor_path = tables_dir / "table_traffic_class_hourly_factor.csv"
    factor_table.to_csv(factor_path, index=False)

    # 4. Minutos por arista y hora.
    t = time.time()
    n_edges = len(edges)
    n_h = len(hours)
    minutes = np.empty((n_edges, n_h), dtype=float)
    source = np.empty((n_edges, n_h), dtype=np.int8)
    is_m = edges["matched"].to_numpy()
    m_idx = np.flatnonzero(is_m)
    length_km = edges["length_m"].to_numpy() / 1000.0
    minutes[m_idx] = length_km[m_idx, None] / sp[m_rows] * 60.0
    source[m_idx] = np.where(obs[m_rows], SOURCE_LABELS.index("waze"), SOURCE_LABELS.index("waze_interpolada"))
    u_idx = np.flatnonzero(~is_m)
    cls_arr = edges["highway"].to_numpy()[u_idx]
    factor_mat = np.vstack([class_factor[c] for c in cls_arr])
    minutes[u_idx] = edges["travel_min"].to_numpy()[u_idx, None] / factor_mat
    src_code = np.array(
        [SOURCE_LABELS.index("factor_clase") if class_source[c] == "clase" else SOURCE_LABELS.index("factor_respaldo") for c in cls_arr],
        dtype=np.int8,
    )
    source[u_idx] = src_code[:, None]
    if not np.isfinite(minutes).all() or (minutes <= 0).any():
        raise ValueError("Hay minutos no finitos o no positivos.")
    codes, uniques = pd.factorize(pd.concat([edges["u"], edges["v"]], ignore_index=True))
    u_codes = codes[:n_edges].astype(np.int32)
    v_codes = codes[n_edges:].astype(np.int32)
    node_dict = pa.array(np.asarray(uniques, dtype=object), type=pa.string())
    table = pa.table(
        {
            "u": pa.DictionaryArray.from_arrays(pa.array(np.repeat(u_codes, n_h)), node_dict),
            "v": pa.DictionaryArray.from_arrays(pa.array(np.repeat(v_codes, n_h)), node_dict),
            "h": pa.array(np.tile(np.asarray(hours, dtype=np.int8), n_edges)),
            "minutes": pa.array(minutes.ravel()),
            "source": pa.DictionaryArray.from_arrays(
                pa.array(source.ravel().astype(np.int8)), pa.array(SOURCE_LABELS, type=pa.string())
            ),
        }
    )
    hourly_path = out_dir / "traffic_hourly_edge_minutes.parquet"
    pq.write_table(table, hourly_path, compression="zstd", row_group_size=24 * 100_000)
    timings["hourly_table_s"] = round(time.time() - t, 2)

    # 5. Diagnósticos.
    # 5a. Velocidad de 02 frente a la velocidad Waze de la hora de referencia, en aristas asociadas.
    v_ref = sp[m_rows, h_pos[h_ref]]
    diag = pd.DataFrame(
        {
            "highway": matched_edges["highway"].values,
            "speed_02_kph": matched_edges["speed_kph"].values,
            "waze_ref_kph": v_ref,
        }
    )
    diag["ratio_02_over_waze_ref"] = diag["speed_02_kph"] / diag["waze_ref_kph"]
    ff = diag.groupby("highway").agg(
        matched_edges=("speed_02_kph", "size"),
        median_speed_02_kph=("speed_02_kph", "median"),
        median_waze_ref_kph=("waze_ref_kph", "median"),
        median_ratio_02_over_waze_ref=("ratio_02_over_waze_ref", "median"),
    ).reset_index()
    ff_all = {
        "highway": "_todas_asociadas",
        "matched_edges": int(len(diag)),
        "median_speed_02_kph": float(diag["speed_02_kph"].median()),
        "median_waze_ref_kph": float(diag["waze_ref_kph"].median()),
        "median_ratio_02_over_waze_ref": float(diag["ratio_02_over_waze_ref"].median()),
    }
    ff = pd.concat([ff, pd.DataFrame([ff_all])], ignore_index=True)
    ff["reference_hour"] = h_ref
    ff.to_csv(tables_dir / "table_traffic_freeflow_02_vs_waze_reference.csv", index=False)

    # 5b. Perfil horario Waze (tramos con dato observado) y velocidad efectiva por clase y hora.
    prof_rows = []
    for h in hours:
        col = speeds.loc[observed[h], h]
        prof_rows.append(
            {
                "hour": h,
                "tramos_observed": int(observed[h].sum()),
                "speed_p10_kph": float(col.quantile(0.10)),
                "speed_median_kph": float(col.median()),
                "speed_p90_kph": float(col.quantile(0.90)),
                "median_ratio_to_reference_hour": float(pooled.loc[h]),
            }
        )
    pd.DataFrame(prof_rows).to_csv(tables_dir / "table_traffic_waze_hourly_profile.csv", index=False)
    eff_rows = []
    hw = edges["highway"].to_numpy()
    for cls in sorted(set(principal + links + ["tertiary", "unclassified", "residential", "service"]) & set(hw)):
        mask = hw == cls
        km = length_km[mask].sum()
        for j, h in enumerate(hours):
            hrs = minutes[mask, j].sum() / 60.0
            eff_rows.append(
                {
                    "highway": cls,
                    "hour": h,
                    "directed_km": km,
                    "effective_speed_kph": km / hrs,
                    "share_km_waze": float(length_km[mask & is_m].sum() / km),
                }
            )
    pd.DataFrame(eff_rows).to_csv(tables_dir / "table_traffic_effective_class_speed_by_hour.csv", index=False)

    # 5c. Aristas con nombre OSM "TransMilenio" (carriles BRT que 02 deja en el grafo).
    tm = edges["name"].fillna("").str.contains("transmilenio", case=False)
    brt_rows = (
        edges[tm].groupby("highway")["length_m"].agg(["size", "sum"]).rename(columns={"size": "edges", "sum": "directed_m"})
    )
    brt_rows["directed_km"] = brt_rows["directed_m"] / 1000.0
    brt_rows.drop(columns="directed_m").reset_index().to_csv(tables_dir / "table_traffic_osm_transmilenio_edges.csv", index=False)

    # 5d. Resumen de la capa.
    layer_rows = [{"metric": k, "value": json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v} for k, v in waze_summary.items()]
    layer_rows += [{"metric": k, "value": v} for k, v in tramo_quality.items()]
    pd.DataFrame(layer_rows).to_csv(tables_dir / "table_traffic_waze_layer_summary.csv", index=False)

    src_counts = pd.Series(source.ravel()).map(dict(enumerate(SOURCE_LABELS))).value_counts().to_dict()
    finished = datetime.now(timezone.utc)
    outputs = [
        tramo_speed_path,
        match_path,
        hourly_path,
        cov_path,
        factor_path,
        tables_dir / "table_traffic_waze_tramo_match_quality.csv",
        tables_dir / "table_traffic_freeflow_02_vs_waze_reference.csv",
        tables_dir / "table_traffic_waze_hourly_profile.csv",
        tables_dir / "table_traffic_effective_class_speed_by_hour.csv",
        tables_dir / "table_traffic_waze_layer_summary.csv",
        tables_dir / "table_traffic_osm_transmilenio_edges.csv",
    ]
    manifest = {
        "script": "scripts/12_build_hourly_travel_times.py",
        "task": "C16 (R2.42, R2.58, R1.3); D16; especificación fase 2, sección 3",
        "started_utc": started.isoformat(timespec="seconds"),
        "finished_utc": finished.isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - t0, 1),
        "timings_s": timings,
        "config": file_record(config_path(), ROOT),
        "traffic_parameters": {k: v for k, v in tc.items() if not k.startswith("bitcarrier") and k != "holidays"},
        "map_epsg": epsg,
        "random_seed": None,
        "inputs": [file_record(edges_path, ROOT), file_record(waze_path, ROOT)],
        "outputs": [file_record(p, ROOT) for p in outputs],
        "environment": environment_record(),
        "waze_summary": waze_summary,
        "tramo_match_quality": tramo_quality,
        "edges_total": int(n_edges),
        "edges_matched": int(is_m.sum()),
        "rows_hourly_table": int(n_edges * n_h),
        "source_counts_edge_hours": {k: int(v) for k, v in src_counts.items()},
        "class_factor_source": class_source,
        "labels": {
            "waze": "Promedio de día hábil de septiembre de 2025 según el alias de la SDM; Fecha_Hora es el 1 de septiembre de 2025. No es calibración de 2026.",
            "factor": "factor de velocidad; minutos = travel_min de 02 / factor",
        },
    }
    manifest_path = logs_dir / "build_hourly_travel_times_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ["elapsed_s", "edges_total", "edges_matched", "source_counts_edge_hours"]}, ensure_ascii=False))
    print(cov[["group", "directed_km", "matched_km", "matched_share_km"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
