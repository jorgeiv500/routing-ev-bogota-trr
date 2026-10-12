"""C16 (R2.42, R2.58, R1.3). Variabilidad del tráfico entre días hábiles con Bitcarrier 2022 (SDM, CC BY).

Pasos (especificación de la fase 2, sección 3, punto 3; decisión D16):
1. Descarga, por mes de 2022, estadísticas agrupadas en el servidor ArcGIS de la SDM: por corredor (TID),
   hora (HORA) y fecha (CAST(INICIO AS DATE)), solo lunes a viernes y con la velocidad dentro del rango de
   limpieza del TOML. No se bajan los registros por cuarto de hora. También baja una geometría por TID
   y la tabla de fechas contra DIA_SEMANA para comprobar el calendario.
2. Quita festivos (lista del TOML, verificada aquí con las reglas de la Ley 51 de 1983), calcula la
   velocidad horaria v(k, h, d) y la razón r = v(k, h, d) / mediana_d v(k, h).
3. Asocia cada corredor a las aristas dirigidas de 02 a <= 50 m (y rumbo compatible).
4. Compara el perfil horario de Bitcarrier (2022) con el de Waze (2025) donde comparten aristas.

Uso:
  python scripts/12b_build_bitcarrier_day_ratios.py              # usa la descarga en caché si existe
  python scripts/12b_build_bitcarrier_day_ratios.py --refresh    # vuelve a consultar el servidor
  python scripts/12b_build_bitcarrier_day_ratios.py --solo-descarga
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import argparse
import json
import sys
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import config_path, load_config  # noqa: E402
from routing_ev.traffic_matching import (  # noqa: E402
    environment_record,
    file_record,
    load_directed_edges,
    match_edges_to_lines,
)

MONTHS_ES = {
    "Enero": 1, "Febrero": 2, "Marzo": 3, "Abril": 4, "Mayo": 5, "Junio": 6, "Julio": 7,
    "Agosto": 8, "Septiembre": 9, "Octubre": 10, "Noviembre": 11, "Diciembre": 12,
}
WEEKDAY_ES = ["Lunes", "Martes", "Miercoles", "Jueves", "Viernes", "Sabado", "Domingo"]


# --------------------------------------------------------------------------------------------
# Calendario: comprobación de los festivos del TOML con las reglas de ley
# --------------------------------------------------------------------------------------------


def _easter(year: int) -> date:
    """Domingo de Pascua (algoritmo gregoriano anónimo, Meeus/Jones/Butcher)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _next_monday(d: date) -> date:
    return d + timedelta(days=(7 - d.weekday()) % 7)


def colombian_holidays_by_rule(year: int) -> set[date]:
    """Festivos de Colombia: fechas fijas, traslados al lunes (Ley 51 de 1983) y los de Pascua."""
    fixed = [date(year, 1, 1), date(year, 5, 1), date(year, 7, 20), date(year, 8, 7), date(year, 12, 8), date(year, 12, 25)]
    moved = [date(year, 1, 6), date(year, 3, 19), date(year, 6, 29), date(year, 8, 15), date(year, 10, 12), date(year, 11, 1), date(year, 11, 11)]
    easter = _easter(year)
    easter_based = [
        easter - timedelta(days=3),  # Jueves Santo
        easter - timedelta(days=2),  # Viernes Santo
        _next_monday(easter + timedelta(days=39)),  # Ascensión
        _next_monday(easter + timedelta(days=60)),  # Corpus Christi
        _next_monday(easter + timedelta(days=68)),  # Sagrado Corazón
    ]
    return set(fixed) | {_next_monday(d) for d in moved} | set(easter_based)


# --------------------------------------------------------------------------------------------
# Consultas al servidor ArcGIS
# --------------------------------------------------------------------------------------------


class ArcGIS:
    def __init__(self, user_agent: str, retries: int, wait_s: float):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent})
        self.retries = retries
        self.wait_s = wait_s
        self.requests_made = 0

    def query(self, url: str, params: dict) -> dict:
        payload = {"f": "json", **params}
        last_error: object = None
        for attempt in range(1, self.retries + 1):
            try:
                response = self.session.post(url, data=payload, timeout=600)
                self.requests_made += 1
                response.raise_for_status()
                body = response.json()
                if "error" in body:
                    raise RuntimeError(json.dumps(body["error"], ensure_ascii=False))
                return body
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                print(f"  intento {attempt} falló: {exc!r}")
                time.sleep(self.wait_s * attempt)
        raise RuntimeError(f"Consulta fallida tras {self.retries} intentos: {last_error!r}")


def _stat(kind: str, field: str, name: str) -> dict:
    return {"statisticType": kind, "onStatisticField": field, "outStatisticFieldName": name}


def download_service(api: ArcGIS, service: str, tc: dict, raw_dir: Path) -> dict:
    """Agregados por (TID, HORA, fecha) de un mes, geometría por TID y control de calendario."""
    url = f"{tc['bitcarrier_services_url']}/{service}/FeatureServer/0/query"
    speed = tc["bitcarrier_speed_field"]
    alt = tc["bitcarrier_alt_speed_field"]
    weekdays = ", ".join(f"'{d}'" for d in tc["bitcarrier_weekday_values"])
    cap = float(tc["bitcarrier_max_speed_kph"])
    where_weekday = f"DIA_SEMANA IN ({weekdays})"
    where_main = f"{where_weekday} AND {speed} > 0 AND {speed} <= {cap} AND {alt} > 0"
    started = time.time()
    record: dict[str, object] = {"service": service, "url": url, "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    # Conteos para el registro de limpieza.
    count_stat = json.dumps([_stat("count", "OBJECTID", "n")])
    counts = {}
    for label, where in [
        ("all_records", "1=1"),
        ("weekday_records", where_weekday),
        ("weekday_records_kept", where_main),
        ("weekday_records_speed_above_cap", f"{where_weekday} AND {speed} > {cap}"),
        ("weekday_records_speed_nonpositive_or_null", f"{where_weekday} AND ({speed} <= 0 OR {speed} IS NULL)"),
    ]:
        body = api.query(url, {"where": where, "outStatistics": count_stat})
        counts[label] = int(body["features"][0]["attributes"]["n"])
    record["counts"] = counts

    # Calendario: fecha contra DIA_SEMANA (todas las fechas del servicio).
    body = api.query(
        url,
        {
            "where": "1=1",
            "outStatistics": count_stat,
            "groupByFieldsForStatistics": "DIA_SEMANA,CAST(INICIO AS DATE)",
        },
    )
    days = pd.DataFrame([f["attributes"] for f in body["features"]]).rename(columns={"EXPR_1": "fecha_ms"})
    days["fecha"] = pd.to_datetime(days["fecha_ms"], unit="ms", utc=True).dt.date
    days = days.sort_values("fecha")
    days_path = raw_dir / f"{service}__dias.csv"
    days[["fecha", "DIA_SEMANA", "n"]].to_csv(days_path, index=False)

    # Agregados por (TID, HORA, fecha), paginados.
    stats = [
        _stat("count", "OBJECTID", "n_quarter_hours"),
        _stat("avg", speed, "v_mean"),
        _stat("avg", f"1.0/{speed}", "inv_v_mean"),
        _stat("avg", alt, "v_alt_mean"),
        _stat("avg", f"1.0/{alt}", "inv_v_alt_mean"),
        _stat("sum", "NUMDISPOSITIVOS", "devices_sum"),
        _stat("min", "NUMDISPOSITIVOS", "devices_min"),
    ]
    group_by = "TID,HORA,CAST(INICIO AS DATE)"
    page_size = int(tc["bitcarrier_page_size"])
    factor = int(tc["bitcarrier_max_record_count_factor"])
    base_params = {
        "where": where_main,
        "outStatistics": json.dumps(stats),
        "groupByFieldsForStatistics": group_by,
        "orderByFields": group_by,
        "resultRecordCount": page_size,
        "maxRecordCountFactor": factor,
    }
    rows: list[dict] = []
    offset = 0
    pages = 0
    while True:
        body = api.query(url, {**base_params, "resultOffset": offset})
        feats = body.get("features", [])
        pages += 1
        rows.extend(f["attributes"] for f in feats)
        if not feats:
            break
        offset += len(feats)
        if len(feats) < page_size and not body.get("exceededTransferLimit"):
            break
    agg = pd.DataFrame(rows).rename(columns={"EXPR_1": "fecha_ms", "HORA": "h", "TID": "tid"})
    agg["fecha"] = pd.to_datetime(agg["fecha_ms"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
    agg["service"] = service
    if agg.duplicated(["tid", "h", "fecha"]).any():
        raise RuntimeError(f"{service}: grupos repetidos en la paginación.")
    if int(agg["n_quarter_hours"].sum()) != counts["weekday_records_kept"]:
        raise RuntimeError(
            f"{service}: la suma de cuartos de hora ({int(agg['n_quarter_hours'].sum())}) no coincide con el conteo "
            f"del servidor ({counts['weekday_records_kept']})."
        )
    agg_path = raw_dir / f"{service}__agregado.parquet"
    agg.to_parquet(agg_path, index=False, compression="zstd")

    # Geometría: el último OBJECTID con geometría de cada TID.
    body = api.query(
        url,
        {
            "where": "Shape__Length IS NOT NULL",
            "outStatistics": json.dumps([_stat("max", "OBJECTID", "oid")]),
            "groupByFieldsForStatistics": "TID",
        },
    )
    oids = sorted(int(f["attributes"]["oid"]) for f in body["features"])
    feats_geo: list[dict] = []
    for i in range(0, len(oids), 200):
        chunk = oids[i : i + 200]
        body = api.query(
            url,
            {
                "objectIds": ",".join(map(str, chunk)),
                "outFields": "OBJECTID,TID,NAME_FROM,NAME_TO,DISTANCE,TYPE",
                "returnGeometry": "true",
                "outSR": 4326,
                "f": "geojson",
            },
        )
        feats_geo.extend(body.get("features", []))
    geo = gpd.GeoDataFrame.from_features(feats_geo, crs="EPSG:4326")
    geo["service"] = service
    geo_path = raw_dir / f"{service}__tid_geom.geojson"
    geo.to_file(geo_path, driver="GeoJSON")

    record.update(
        {
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "elapsed_s": round(time.time() - started, 1),
            "where_main": where_main,
            "group_by": group_by,
            "statistics": stats,
            "pages": pages,
            "groups": int(len(agg)),
            "tids_in_aggregates": int(agg["tid"].nunique()),
            "dates_in_aggregates": int(agg["fecha"].nunique()),
            "tids_with_geometry": int(len(geo)),
            "files": [file_record(p, ROOT) for p in (agg_path, days_path, geo_path)],
            "complete": True,
        }
    )
    return record


# --------------------------------------------------------------------------------------------
# Proceso
# --------------------------------------------------------------------------------------------


def _service_month(service: str) -> int:
    parts = service.split("_")
    return MONTHS_ES[parts[-2]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="Vuelve a consultar el servidor aunque haya caché.")
    parser.add_argument("--solo-descarga", action="store_true", help="Solo descarga; no procesa.")
    args = parser.parse_args()
    t0 = time.time()
    started = datetime.now(timezone.utc)
    cfg = load_config()
    tc = cfg["traffic"]
    epsg = int(cfg["project"]["map_epsg"])
    hours = [int(h) for h in tc["hours"]]
    raw_dir = ROOT / tc["bitcarrier_raw_dir"]
    out_dir = ROOT / tc["output_dir"]
    tables_dir = ROOT / tc["tables_dir"]
    logs_dir = ROOT / tc["logs_dir"]
    for folder in (raw_dir, out_dir, tables_dir, logs_dir):
        folder.mkdir(parents=True, exist_ok=True)
    year = int(tc["bitcarrier_year"])

    # Festivos: lista del TOML frente a las reglas de ley.
    holidays_cfg = {d if isinstance(d, date) else date.fromisoformat(str(d)) for d in tc["holidays"]}
    holidays_rule = colombian_holidays_by_rule(year)
    if holidays_cfg != holidays_rule:
        raise ValueError(
            f"Los festivos del TOML no coinciden con las reglas de ley: sobran {sorted(holidays_cfg - holidays_rule)}, "
            f"faltan {sorted(holidays_rule - holidays_cfg)}."
        )

    # 1. Descarga (o caché).
    dl_manifest_path = raw_dir / "manifest_bitcarrier_2022_agregado.json"
    dl_manifest = json.loads(dl_manifest_path.read_text(encoding="utf-8")) if dl_manifest_path.exists() else {"services": {}}
    api = ArcGIS(
        cfg["download"].get("user_agent", "routing-ev"),
        int(tc["bitcarrier_retries"]),
        float(tc["bitcarrier_retry_wait_seconds"]),
    )
    for service in tc["bitcarrier_services"]:
        prev = dl_manifest["services"].get(service)
        files_ok = prev and prev.get("complete") and all((ROOT / f["path"]).exists() for f in prev["files"])
        if files_ok and not args.refresh:
            print(f"{service}: caché")
            continue
        print(f"{service}: consultando el servidor")
        record = download_service(api, service, tc, raw_dir)
        dl_manifest["services"][service] = record
        dl_manifest["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        dl_manifest["environment"] = environment_record()
        dl_manifest_path.write_text(json.dumps(dl_manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"  {record['groups']} grupos, {record['pages']} páginas, {record['elapsed_s']} s")
    if args.solo_descarga:
        return 0

    # 2. Unión de meses, calendario y limpieza.
    agg = pd.concat(
        [pd.read_parquet(raw_dir / f"{s}__agregado.parquet") for s in tc["bitcarrier_services"]], ignore_index=True
    )
    days = pd.concat(
        [pd.read_csv(raw_dir / f"{s}__dias.csv", parse_dates=["fecha"]).assign(service=s) for s in tc["bitcarrier_services"]],
        ignore_index=True,
    )
    days["weekday_from_date"] = days["fecha"].dt.weekday.map(dict(enumerate(WEEKDAY_ES)))
    calendar_mismatch = days[days["DIA_SEMANA"].str.strip() != days["weekday_from_date"]]
    n_groups_raw = int(len(agg))
    agg["service_month"] = agg["service"].map(_service_month)
    agg["month"] = agg["fecha"].dt.month
    dup_mask = agg.duplicated(["tid", "h", "fecha"], keep=False)
    dup = agg[dup_mask]
    dup_values_equal = None
    if len(dup):
        pivot = dup.pivot_table(index=["tid", "h", "fecha"], columns="service", values="inv_v_mean")
        dup_values_equal = bool(np.allclose(pivot.iloc[:, 0], pivot.iloc[:, 1], equal_nan=True)) if pivot.shape[1] == 2 else None
    # Si una fecha aparece en dos capas, vale la capa de su mes.
    agg = agg[~dup_mask | (agg["service_month"] == agg["month"])]
    if agg.duplicated(["tid", "h", "fecha"]).any():
        raise RuntimeError("Quedan grupos repetidos tras resolver las fechas compartidas entre capas.")
    cleaning: dict[str, object] = {
        "groups_downloaded": n_groups_raw,
        "groups_shared_between_layers": int(dup_mask.sum()),
        "shared_groups_values_equal": dup_values_equal,
        "calendar_mismatches": int(len(calendar_mismatch)),
    }
    in_year = agg["fecha"].dt.year == year
    is_weekday = agg["fecha"].dt.weekday < 5
    is_holiday = agg["fecha"].dt.date.isin(holidays_cfg)
    cleaning["groups_outside_year"] = int((~in_year).sum())
    cleaning["groups_weekend_by_date"] = int((in_year & ~is_weekday).sum())
    cleaning["groups_on_weekday_holidays"] = int((in_year & is_weekday & is_holiday).sum())
    cleaning["weekday_holidays_in_data"] = sorted({d.isoformat() for d in agg.loc[in_year & is_weekday & is_holiday, "fecha"].dt.date})
    agg = agg[in_year & is_weekday & ~is_holiday].copy()
    min_q = int(tc["bitcarrier_min_quarter_hours"])
    cleaning["groups_below_min_quarter_hours"] = int((agg["n_quarter_hours"] < min_q).sum())
    agg = agg[agg["n_quarter_hours"] >= min_q].copy()
    if tc["bitcarrier_hour_mean"] == "harmonic":
        agg["v_kph"] = 1.0 / agg["inv_v_mean"]
        agg["v_alt_kph"] = 1.0 / agg["inv_v_alt_mean"]
    elif tc["bitcarrier_hour_mean"] == "arithmetic":
        agg["v_kph"] = agg["v_mean"]
        agg["v_alt_kph"] = agg["v_alt_mean"]
    else:
        raise ValueError("bitcarrier_hour_mean debe ser 'harmonic' o 'arithmetic'.")

    # Corredores con geometría. Cada TID toma su geometría más frecuente entre los meses (empate: la
    # más reciente). La capa de junio de 2022 trae geometrías recortadas (más cortas que DISTANCE).
    geo = pd.concat(
        [gpd.read_file(raw_dir / f"{s}__tid_geom.geojson") for s in tc["bitcarrier_services"]], ignore_index=True
    )
    geo["service_month"] = geo["service"].map(_service_month)
    geo = gpd.GeoDataFrame(geo.sort_values(["TID", "service_month"]).reset_index(drop=True), crs="EPSG:4326")
    geo_proj = geo.to_crs(epsg=epsg)
    geo["length_m"] = geo_proj.geometry.length.to_numpy()
    geo["wkb"] = geo.geometry.to_wkb()
    geo["wkb_count"] = geo.groupby(["TID", "wkb"])["wkb"].transform("size")
    chosen_idx = geo.sort_values(["TID", "wkb_count", "service_month"]).groupby("TID").tail(1).index
    chosen = geo.loc[chosen_idx].set_index("TID")
    chosen_proj = geo_proj.loc[chosen_idx].set_index("TID").geometry
    geo["hausdorff_to_chosen_m"] = [
        float(g.hausdorff_distance(chosen_proj.loc[t])) for t, g in zip(geo_proj["TID"].values, geo_proj.geometry.values)
    ]
    geo["length_over_distance"] = geo["length_m"] / geo["DISTANCE"]
    geom_by_month = (
        geo.groupby("service_month")
        .agg(
            tids=("TID", "size"),
            differ_over_50m=("hausdorff_to_chosen_m", lambda s: int((s > 50).sum())),
            length_over_distance_outside_0_8_1_25=("length_over_distance", lambda s: int((~s.between(0.8, 1.25)).sum())),
        )
        .reset_index()
    )
    geom_by_month.to_csv(tables_dir / "table_traffic_bitcarrier_geometry_by_month.csv", index=False)
    corridors = gpd.GeoDataFrame(chosen.reset_index().rename(columns={"TID": "tid"}), geometry="geometry", crs="EPSG:4326")
    corridors["length_over_distance"] = corridors["length_m"] / corridors["DISTANCE"]
    corridors = corridors[["tid", "NAME_FROM", "NAME_TO", "DISTANCE", "TYPE", "service", "length_m", "length_over_distance", "geometry"]]
    tids_data = set(agg["tid"].unique())
    tids_geo = set(corridors["tid"].unique())
    cleaning["tids_with_data"] = len(tids_data)
    cleaning["tids_with_data_and_geometry"] = len(tids_data & tids_geo)
    cleaning["tids_with_data_without_geometry"] = len(tids_data - tids_geo)
    agg = agg[agg["tid"].isin(tids_geo)].copy()

    # Razón por día.
    grp = agg.groupby(["tid", "h"])["v_kph"]
    agg["v_median_kph"] = grp.transform("median")
    agg["n_days_corridor_hour"] = grp.transform("size")
    agg["v_alt_median_kph"] = agg.groupby(["tid", "h"])["v_alt_kph"].transform("median")
    min_days = int(tc["bitcarrier_min_days_for_median"])
    cleaning["corridor_hours_below_min_days"] = int(
        agg.loc[agg["n_days_corridor_hour"] < min_days, ["tid", "h"]].drop_duplicates().shape[0]
    )
    agg = agg[agg["n_days_corridor_hour"] >= min_days].copy()
    agg["r"] = agg["v_kph"] / agg["v_median_kph"]
    agg["r_alt"] = agg["v_alt_kph"] / agg["v_alt_median_kph"]
    ratios = agg[
        ["fecha", "h", "tid", "v_kph", "v_median_kph", "r", "r_alt", "n_quarter_hours", "devices_sum", "devices_min", "n_days_corridor_hour"]
    ].sort_values(["fecha", "h", "tid"])
    ratios["fecha"] = ratios["fecha"].dt.date
    ratios_path = out_dir / "traffic_bitcarrier_day_ratios.parquet"
    ratios.to_parquet(ratios_path, index=False, compression="zstd")
    day_hour = (
        ratios.groupby(["fecha", "h"])
        .agg(r_median=("r", "median"), n_corridors=("tid", "nunique"))
        .reset_index()
    )
    day_hour_path = out_dir / "traffic_bitcarrier_day_hour_median_ratio.parquet"
    day_hour.to_parquet(day_hour_path, index=False, compression="zstd")
    corridors_used = corridors[corridors["tid"].isin(ratios["tid"].unique())].reset_index(drop=True)
    corridors_path = out_dir / "traffic_bitcarrier_corridors.parquet"
    corridors_used.to_parquet(corridors_path, index=False)

    # 3. Asociación corredor-arista.
    t = time.time()
    edges = load_directed_edges(ROOT / tc["edges_geojson"], epsg)
    cand = edges[edges["highway"].isin(list(tc["match_classes"]))]
    cand_index = cand.index.to_numpy()
    lines = corridors_used.to_crs(epsg=epsg)
    best, all_pairs = match_edges_to_lines(
        cand.reset_index(drop=True),
        lines,
        "tid",
        float(tc["bitcarrier_max_distance_m"]),
        float(tc["bitcarrier_max_bearing_diff_deg"]),
        float(tc["bitcarrier_min_overlap_fraction"]),
    )
    best["edge_idx"] = cand_index[best["edge_idx"].to_numpy()]
    all_pairs["edge_idx"] = cand_index[all_pairs["edge_idx"].to_numpy()]
    match_s = round(time.time() - t, 1)
    assoc = edges.loc[best["edge_idx"].values, ["u", "v", "highway", "length_m"]].reset_index(drop=True)
    assoc["tid"] = best["tid"].astype("int64").values
    assoc["dist_m"] = best["dist_m"].values
    assoc["bearing_diff_deg"] = best["bearing_diff_deg"].values
    assoc["overlap_fraction"] = best["overlap_fraction"].values
    assoc["n_candidate_corridors"] = all_pairs.groupby("edge_idx")["tid"].nunique().reindex(best["edge_idx"].values).values
    assoc_path = out_dir / "traffic_bitcarrier_corridor_edges.parquet"
    assoc.to_parquet(assoc_path, index=False, compression="zstd")

    # Orientación de las geometrías: pares A->B y B->A del mismo eje (NAME_TO "X;Y" frente a "Y;X").
    lp = lines.copy()
    lp["key"] = lp["NAME_FROM"].fillna("").str.strip() + "|" + lp["NAME_TO"].fillna("").str.replace(" ", "")
    lp["rkey"] = lp["NAME_FROM"].fillna("").str.strip() + "|" + lp["NAME_TO"].fillna("").str.replace(" ", "").map(
        lambda s: ";".join(reversed(s.split(";"))) if ";" in s else None
    )
    starts = lp.geometry.apply(lambda g: g.geoms[0].coords[0] if g.geom_type == "MultiLineString" else g.coords[0])
    ends = lp.geometry.apply(lambda g: g.geoms[-1].coords[-1] if g.geom_type == "MultiLineString" else g.coords[-1])
    lp["sx"], lp["sy"] = starts.str[0], starts.str[1]
    lp["ex"], lp["ey"] = ends.str[0], ends.str[1]
    rev = lp.merge(lp, left_on="rkey", right_on="key", suffixes=("", "_r"))
    rev = rev[rev["tid"] != rev["tid_r"]]
    if len(rev):
        d_same = np.hypot(rev["sx"] - rev["sx_r"], rev["sy"] - rev["sy_r"]) + np.hypot(rev["ex"] - rev["ex_r"], rev["ey"] - rev["ey_r"])
        d_swap = np.hypot(rev["sx"] - rev["ex_r"], rev["sy"] - rev["ey_r"]) + np.hypot(rev["ex"] - rev["sx_r"], rev["ey"] - rev["sy_r"])
        orientation = {"reverse_pairs": int(len(rev)), "pairs_with_swapped_endpoints": int((d_swap < d_same).sum())}
    else:
        orientation = {"reverse_pairs": 0, "pairs_with_swapped_endpoints": 0}

    # 4. Tablas de cobertura y distribución.
    principal = list(tc["principal_classes"])
    total_km = edges["length_m"].sum() / 1000.0
    principal_mask = edges["highway"].isin(principal)
    assoc_principal = assoc["highway"].isin(principal)
    n_days = int(ratios["fecha"].nunique())
    per_month_days = pd.Series(pd.to_datetime(pd.Series(sorted(ratios["fecha"].unique()))).dt.month).value_counts().sort_index()
    coverage = {
        "year": year,
        "services": len(tc["bitcarrier_services"]),
        "working_days_used": n_days,
        "working_days_by_month": {int(k): int(v) for k, v in per_month_days.items()},
        "first_day": str(min(ratios["fecha"])),
        "last_day": str(max(ratios["fecha"])),
        "corridors_with_ratios": int(ratios["tid"].nunique()),
        "corridors_associated_to_edges": int(assoc["tid"].nunique()),
        "corridor_km_used": float(corridors_used["length_m"].sum() / 1000.0),
        "edges_associated": int(len(assoc)),
        "associated_km": float(assoc["length_m"].sum() / 1000.0),
        "network_directed_km": float(total_km),
        "associated_share_km": float(assoc["length_m"].sum() / 1000.0 / total_km),
        "principal_directed_km": float(edges.loc[principal_mask, "length_m"].sum() / 1000.0),
        "principal_associated_km": float(assoc.loc[assoc_principal, "length_m"].sum() / 1000.0),
        "corridor_hour_day_ratios": int(len(ratios)),
        "geometry_month_records_differing_over_50m_from_chosen": int((geo["hausdorff_to_chosen_m"] > 50).sum()),
        "corridors_used_length_over_distance_outside_0_8_1_25": int((~corridors_used["length_over_distance"].between(0.8, 1.25)).sum()),
        "geometry_orientation": orientation,
        **{f"cleaning_{k}": v for k, v in cleaning.items() if v is not None},
    }
    coverage["principal_associated_share_km"] = coverage["principal_associated_km"] / coverage["principal_directed_km"]
    corridors_per_day = ratios.groupby("fecha")["tid"].nunique()
    coverage["corridors_per_day_min"] = int(corridors_per_day.min())
    coverage["corridors_per_day_median"] = float(corridors_per_day.median())
    coverage["corridors_per_day_max"] = int(corridors_per_day.max())
    coverage["day_with_fewest_corridors"] = str(corridors_per_day.idxmin())
    for q in (0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999):
        coverage[f"r_all_hours_q{q}"] = float(ratios["r"].quantile(q))
    coverage["r_min"] = float(ratios["r"].min())
    coverage["r_max"] = float(ratios["r"].max())
    month_r = ratios.assign(month=pd.to_datetime(ratios["fecha"]).dt.month).groupby("month")["r"].median()
    coverage["r_median_by_month"] = {int(k): float(v) for k, v in month_r.items()}
    cov_rows = [{"metric": k, "value": json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v} for k, v in coverage.items()]
    cov_path = tables_dir / "table_traffic_bitcarrier_coverage.csv"
    pd.DataFrame(cov_rows).to_csv(cov_path, index=False)
    cov_class = assoc.groupby("highway")["length_m"].agg(["size", "sum"]).rename(columns={"size": "edges", "sum": "associated_m"})
    cov_class = cov_class.join(edges.groupby("highway")["length_m"].sum().rename("directed_m"), how="right").fillna(0)
    cov_class["associated_km"] = cov_class["associated_m"] / 1000.0
    cov_class["directed_km"] = cov_class["directed_m"] / 1000.0
    cov_class["associated_share_km"] = cov_class["associated_km"] / cov_class["directed_km"]
    cov_class = cov_class.reset_index()[["highway", "edges", "directed_km", "associated_km", "associated_share_km"]]
    cov_class.sort_values("directed_km", ascending=False).to_csv(
        tables_dir / "table_traffic_bitcarrier_coverage_by_class.csv", index=False
    )

    pct_rows = []
    for h in hours:
        sub = ratios.loc[ratios["h"] == h, "r"]
        dh = day_hour.loc[day_hour["h"] == h, "r_median"]
        sub_alt = ratios.loc[ratios["h"] == h, "r_alt"]
        if sub.empty:
            continue
        pct_rows.append(
            {
                "hour": h,
                "corridor_day_obs": int(len(sub)),
                "corridors": int(ratios.loc[ratios["h"] == h, "tid"].nunique()),
                "r_p5": float(sub.quantile(0.05)),
                "r_p50": float(sub.quantile(0.50)),
                "r_p95": float(sub.quantile(0.95)),
                "day_median_r_p5": float(dh.quantile(0.05)),
                "day_median_r_p50": float(dh.quantile(0.50)),
                "day_median_r_p95": float(dh.quantile(0.95)),
                "r_alt_p5": float(sub_alt.quantile(0.05)),
                "r_alt_p95": float(sub_alt.quantile(0.95)),
            }
        )
    pct_path = tables_dir / "table_traffic_bitcarrier_ratio_percentiles_by_hour.csv"
    pd.DataFrame(pct_rows).to_csv(pct_path, index=False)

    per_day = (
        ratios.groupby("fecha")
        .agg(corridors=("tid", "nunique"), corridor_hours=("r", "size"), r_median=("r", "median"))
        .reset_index()
    )
    per_day["weekday"] = pd.to_datetime(per_day["fecha"]).dt.weekday.map(dict(enumerate(WEEKDAY_ES)))
    per_day_path = tables_dir / "table_traffic_bitcarrier_days.csv"
    per_day.to_csv(per_day_path, index=False)

    dl_rows = []
    for service in tc["bitcarrier_services"]:
        rec = dl_manifest["services"][service]
        dl_rows.append(
            {
                "service": service,
                **rec["counts"],
                "groups": rec["groups"],
                "pages": rec["pages"],
                "tids_in_aggregates": rec["tids_in_aggregates"],
                "dates_in_aggregates": rec["dates_in_aggregates"],
                "tids_with_geometry": rec["tids_with_geometry"],
                "elapsed_s": rec["elapsed_s"],
                "queried_utc": rec["started_utc"],
            }
        )
    dl_path = tables_dir / "table_traffic_bitcarrier_download.csv"
    pd.DataFrame(dl_rows).to_csv(dl_path, index=False)

    # 5. Coherencia con Waze: tramos y corredores que comparten aristas.
    waze_match = pd.read_parquet(out_dir / "traffic_waze_edge_match.parquet", columns=["u", "v", "waze_tid", "length_m"])
    waze_speed = pd.read_parquet(out_dir / "traffic_waze_tramo_hourly_speed.parquet")
    shared = waze_match.merge(assoc[["u", "v", "tid"]], on=["u", "v"])
    pairs = shared.groupby(["waze_tid", "tid"])["length_m"].sum().rename("shared_m").reset_index()
    pairs = pairs[pairs["shared_m"] >= float(tc["coherence_min_shared_m"])]
    bit_prof = ratios.groupby(["tid", "h"])["v_median_kph"].first().unstack("h").reindex(columns=hours)
    waze_prof = waze_speed.pivot(index="tid", columns="h", values="speed_kph").reindex(columns=hours)
    pair_rows = []
    norm_w, norm_b = [], []
    for _, p in pairs.iterrows():
        if p["tid"] not in bit_prof.index or p["waze_tid"] not in waze_prof.index:
            continue
        b = bit_prof.loc[p["tid"]].to_numpy(dtype=float)
        w = waze_prof.loc[p["waze_tid"]].to_numpy(dtype=float)
        ok = ~np.isnan(b) & ~np.isnan(w)
        if ok.sum() < 12:
            continue
        corr = float(np.corrcoef(w[ok], b[ok])[0, 1])
        wn = w / np.nanmean(w[ok])
        bn = b / np.nanmean(b[ok])
        wn[~ok] = np.nan
        bn[~ok] = np.nan
        norm_w.append(wn)
        norm_b.append(bn)
        pair_rows.append(
            {
                "waze_tid": int(p["waze_tid"]),
                "bitcarrier_tid": int(p["tid"]),
                "shared_m": float(p["shared_m"]),
                "hours_compared": int(ok.sum()),
                "pearson_r": corr,
                "mean_abs_diff_normalized": float(np.nanmean(np.abs(wn - bn))),
                "median_speed_ratio_waze_over_bitcarrier": float(np.nanmedian(w[ok] / b[ok])),
            }
        )
    pairs_df = pd.DataFrame(pair_rows)
    pairs_path = tables_dir / "table_traffic_waze_bitcarrier_pairs.csv"
    pairs_df.to_csv(pairs_path, index=False)
    nw = np.vstack(norm_w) if norm_w else np.empty((0, len(hours)))
    nb = np.vstack(norm_b) if norm_b else np.empty((0, len(hours)))
    by_hour = pd.DataFrame(
        {
            "hour": hours,
            "pairs": (~np.isnan(nw)).sum(axis=0) if len(nw) else 0,
            "waze_normalized_median": np.nanmedian(nw, axis=0) if len(nw) else np.nan,
            "bitcarrier_normalized_median": np.nanmedian(nb, axis=0) if len(nb) else np.nan,
        }
    )
    by_hour_path = tables_dir / "table_traffic_waze_bitcarrier_hourly.csv"
    by_hour.to_csv(by_hour_path, index=False)
    coherence = {
        "pairs_compared": int(len(pairs_df)),
        "waze_tramos_in_pairs": int(pairs_df["waze_tid"].nunique()) if len(pairs_df) else 0,
        "bitcarrier_corridors_in_pairs": int(pairs_df["bitcarrier_tid"].nunique()) if len(pairs_df) else 0,
        "pearson_r_p25": float(pairs_df["pearson_r"].quantile(0.25)) if len(pairs_df) else None,
        "pearson_r_median": float(pairs_df["pearson_r"].median()) if len(pairs_df) else None,
        "pearson_r_p75": float(pairs_df["pearson_r"].quantile(0.75)) if len(pairs_df) else None,
        "share_pairs_pearson_ge_0_7": float((pairs_df["pearson_r"] >= 0.7).mean()) if len(pairs_df) else None,
        "median_speed_ratio_waze_over_bitcarrier": float(pairs_df["median_speed_ratio_waze_over_bitcarrier"].median()) if len(pairs_df) else None,
        "pearson_r_network_normalized_profiles": float(
            np.corrcoef(by_hour["waze_normalized_median"], by_hour["bitcarrier_normalized_median"])[0, 1]
        ) if len(pairs_df) else None,
    }

    outputs = [ratios_path, day_hour_path, corridors_path, assoc_path, cov_path, tables_dir / "table_traffic_bitcarrier_coverage_by_class.csv",
               tables_dir / "table_traffic_bitcarrier_geometry_by_month.csv",
               pct_path, per_day_path, dl_path, pairs_path, by_hour_path]
    manifest = {
        "script": "scripts/12b_build_bitcarrier_day_ratios.py",
        "task": "C16 (R2.42, R2.58, R1.3); D16; especificación fase 2, sección 3.3",
        "started_utc": started.isoformat(timespec="seconds"),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - t0, 1),
        "server_requests_this_run": api.requests_made,
        "timings_s": {"corridor_edge_match_s": match_s},
        "config": file_record(config_path(), ROOT),
        "traffic_parameters": {k: v for k, v in tc.items() if k.startswith("bitcarrier") or k in ("holidays", "match_classes", "coherence_min_shared_m", "edges_geojson")},
        "random_seed": None,
        "inputs": [file_record(dl_manifest_path, ROOT), file_record(ROOT / tc["edges_geojson"], ROOT),
                   file_record(out_dir / "traffic_waze_edge_match.parquet", ROOT),
                   file_record(out_dir / "traffic_waze_tramo_hourly_speed.parquet", ROOT)],
        "outputs": [file_record(p, ROOT) for p in outputs],
        "environment": environment_record(),
        "holidays_verified_by_rule": True,
        "coverage": coverage,
        "coherence_waze_bitcarrier": coherence,
        "labels": {
            "bitcarrier": "Bitcarrier 2022, días hábiles; velocidad de todos los dispositivos detectados (sin separar BRT y tráfico mixto). No es calibración de 2026.",
            "ratio": "r = v(k,h,d) / mediana_d v(k,h); velocidad horaria = media armónica de los cuartos de hora",
        },
    }
    manifest_path = logs_dir / "build_bitcarrier_day_ratios_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({"coverage": coverage, "coherence": coherence}, indent=1, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
