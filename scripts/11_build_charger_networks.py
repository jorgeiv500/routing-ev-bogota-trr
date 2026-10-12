"""Redes de cargadores de la revisión R1 (C15; decisiones D15, D20 y D21).

Arma tres redes y las acopla al grafo de la revisión (mayor componente fuertemente conexa que
escribe `02 --r1` en [paths_r1].processed_dir):

- N5: los cinco sitios de la Operadora Distrital del envío (local_inputs.current_fast_sites).
- DC2025: sitios de SHP_202503_InfraRecarga con al menos un conector DC. c_s = conectores DC
  de los campos por tipo; P_s = potencia DC máxima del sitio, leída del nombre del campo.
- DC2026: sitios de SHP_202603_InfraRecarga con Cargador_1 > 0. c_s = Cargador_1; P_s de 2025
  si el sitio empareja (<= 100 m y nombre) con un sitio de 2025 que tenga conectores DC; si no,
  supuesto rotulado (chargers.fallback_power_kw).

La lectura de Cargadores, Cargador_1 y Cantidad_t (sin metadato de campos en la capa) se fija
con identidades que se comprueban en los datos y se reportan en una tabla.
Todo parámetro viene de la sección [chargers] del TOML. No se usa el servicio
RDA_Eléctrico_y_estaciones_de_carga_WFL1 (datos personales).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
import sys
import unicodedata

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402
from routing_ev.r1_io import r1_paths, write_manifest  # noqa: E402

META_FIELDS_2025 = {
    "FID", "ID", "Ubicación", "Dirección", "Horario", "Fuente", "Operador", "Precio____", "Pago_parqu",
    "Cargadores", "Cargador_1", "Cantidad_t", "ObjectID_1", "geometry",
}
DAYS = {"lunes": 0, "martes": 1, "miercoles": 2, "jueves": 3, "viernes": 4, "sabado": 5, "domingo": 6}
DAY_NAMES = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]


def _ascii(text: object) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    value = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return value.strip()


def _tokens(name: object, stopwords: set[str]) -> set[str]:
    words = re.sub(r"[^a-z0-9]+", " ", _ascii(name).lower()).split()
    return {word for word in words if word not in stopwords}


def name_score(a: object, b: object, stopwords: set[str]) -> float:
    """Fracción de palabras del nombre más corto que aparecen en el otro (0 a 1)."""
    ta, tb = _tokens(a, stopwords), _tokens(b, stopwords)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def _clean_text(value: object, missing: str = "Sin información") -> str:
    text = "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value).strip()
    return text if text else missing


# --------------------------------------------------------------------------------------------
# Horarios
# --------------------------------------------------------------------------------------------

def parse_hours(text: object) -> tuple[dict[int, tuple[float, float]] | None, list[str]]:
    """Convierte el texto del horario en un intervalo por día (0 = lunes).

    Devuelve (None, []) si el texto falta o dice "Sin información". Un día sin intervalo en un
    texto válido queda cerrado. Formatos vistos en las capas de 2025 y 2026:
    "Lunes a Domingo, 08:00 a 16:00", "24 h / 7d", "L-D / 6:00-22:00",
    "Lunes a Viernes, 06:00 a 21:00. Sabado a Domingo, 09:00 a 20:00".
    """
    t = _ascii(text).lower()
    if not t or "sin informacion" in t:
        return None, []
    flags: list[str] = []
    if re.fullmatch(r"24\s*h\s*/\s*7\s*d", t):
        return {day: (0.0, 24.0) for day in range(7)}, flags
    match = re.fullmatch(r"l-d\s*/\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})", t)
    if match:
        h1, m1, h2, m2 = (int(x) for x in match.groups())
        return {day: (h1 + m1 / 60.0, h2 + m2 / 60.0) for day in range(7)}, flags
    day_pattern = "|".join(DAYS)
    segments = re.findall(
        rf"({day_pattern})\s+a\s+({day_pattern})\s*,\s*(\d{{1,2}}):(\d{{2}})\s+a\s+(\d{{1,2}}):(\d{{2}})", t
    )
    if not segments:
        raise ValueError(f"Horario sin formato conocido: {text!r}")
    hours: dict[int, tuple[float, float]] = {}
    for start_day, end_day, h1, m1, h2, m2 in segments:
        start, end = DAYS[start_day], DAYS[end_day]
        if start == end:
            days = list(range(7))
            flags.append(f"'{start_day} a {end_day}' leído como todos los días")
        else:
            days = [(start + k) % 7 for k in range(((end - start) % 7) + 1)]
            if end < start:
                flags.append(f"'{start_day} a {end_day}' leído como rango cíclico")
        interval = (int(h1) + int(m1) / 60.0, int(h2) + int(m2) / 60.0)
        for day in days:
            if day in hours and hours[day] != interval:
                flags.append(f"{DAY_NAMES[day]} con dos horarios; se conserva el primero")
                continue
            hours.setdefault(day, interval)
    return hours, flags


def _hours_summary(hours: dict[int, tuple[float, float]] | None) -> str:
    if hours is None:
        return ""
    parts = []
    for day in range(7):
        if day in hours:
            a, b = hours[day]
            parts.append(f"{DAY_NAMES[day][:2]} {a:05.2f}-{b:05.2f}")
        else:
            parts.append(f"{DAY_NAMES[day][:2]} cerrado")
    return "; ".join(parts)


# --------------------------------------------------------------------------------------------
# Capas
# --------------------------------------------------------------------------------------------

def load_2025(raw_dir: Path, ch_cfg: dict) -> tuple[gpd.GeoDataFrame, list[str], list[str]]:
    layer = gpd.read_file(raw_dir / f"{ch_cfg['layer_2025']}.geojson")
    # La capa de 2025 guarda cada sitio como MultiPoint de un solo punto.
    single = layer.geometry.apply(lambda g: g.geom_type == "Point" or (g.geom_type == "MultiPoint" and len(g.geoms) == 1))
    assert single.all(), "Hay sitios de 2025 con más de un punto"
    layer = layer.set_geometry(layer.geometry.apply(lambda g: g.geoms[0] if g.geom_type == "MultiPoint" else g))
    connector_fields = [col for col in layer.columns if col not in META_FIELDS_2025]
    dc_known = dict(ch_cfg["dc_connector_fields_kw"])
    dc_unknown = list(ch_cfg["dc_connector_fields_unknown_power"])
    missing = [field for field in list(dc_known) + dc_unknown if field not in connector_fields]
    if missing:
        raise KeyError(f"Campos DC del TOML que no están en la capa de 2025: {missing}")
    counts = layer[connector_fields].apply(
        lambda s: pd.to_numeric(s.astype(str).str.strip().replace("", np.nan), errors="coerce")
    ).fillna(0.0)
    if counts[dc_unknown].to_numpy().sum() > 0:
        raise ValueError(f"Hay conectores en campos DC sin potencia legible: {dc_unknown}")
    dc_fields = list(dc_known) + dc_unknown
    ac_fields = [field for field in connector_fields if field not in dc_fields]
    layer["n_connectors_typed"] = counts.sum(axis=1)
    layer["n_dc_typed"] = counts[dc_fields].sum(axis=1)
    layer["n_ac_typed"] = counts[ac_fields].sum(axis=1)
    power = pd.DataFrame({field: np.where(counts[field] > 0, kw, np.nan) for field, kw in dc_known.items()})
    # Lectura nominal del nombre de campo (bloque A): se conserva como registro.
    layer["p_dc_max_kw_nominal"] = power.max(axis=1)
    # D24 (especificación 4b): la potencia base sale solo de campos sin ambigüedad. Los campos GB/T
    # pueden estar truncados (GBT_DC__15 puede ser 15 o 150 kW): su potencia es desconocida.
    standard = dict(ch_cfg["dc_connector_standard"])
    unknown_std = [field for field in dc_known if field not in standard]
    if unknown_std:
        raise KeyError(f"Campos DC sin estándar en chargers.dc_connector_standard: {unknown_std}")
    base_std = {str(s) for s in ch_cfg["power_base_standards"]}
    base_fields = [field for field in dc_known if standard[field] in base_std]
    layer["p_dc_max_kw"] = power[base_fields].max(axis=1) if base_fields else np.nan
    for std in sorted(set(standard.values())):
        fields = [field for field in dc_known if standard[field] == std]
        layer[f"n_{std.lower()}_connectors"] = counts[fields].sum(axis=1)
    layer["dc_types"] = [
        ";".join(f"{field}:{int(counts.at[idx, field])}" for field in dc_fields if counts.at[idx, field] > 0)
        for idx in layer.index
    ]
    return layer, dc_fields, ac_fields


def load_2026(raw_dir: Path, ch_cfg: dict) -> gpd.GeoDataFrame:
    return gpd.read_file(raw_dir / f"{ch_cfg['layer_2026']}.geojson")


def interpretation_checks(l25: gpd.GeoDataFrame, l26: gpd.GeoDataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(layer: str, identity: str, holds: pd.Series, frame: pd.DataFrame, name_col: str) -> None:
        exceptions = frame.loc[~holds, name_col].astype(str).tolist()
        rows.append(
            {
                "layer": layer,
                "identity": identity,
                "sites": int(len(holds)),
                "holds": int(holds.sum()),
                "exceptions": "; ".join(exceptions),
            }
        )

    add("2025", "Cargadores + Cargador_1 = Cantidad_t", (l25["Cargadores"] + l25["Cargador_1"]).eq(l25["Cantidad_t"]), l25, "Ubicación")
    add("2025", "Cantidad_t = suma de conectores por tipo", l25["Cantidad_t"].eq(l25["n_connectors_typed"]), l25, "Ubicación")
    add("2025", "Cargador_1 = conectores DC por tipo", l25["Cargador_1"].eq(l25["n_dc_typed"]), l25, "Ubicación")
    add("2025", "Cargadores = conectores AC por tipo", l25["Cargadores"].eq(l25["n_ac_typed"]), l25, "Ubicación")
    add("2026", "Cargadores + Cargador_1 = Cantidad_t", (l26["Cargadores"] + l26["Cargador_1"]).eq(l26["Cantidad_t"]), l26, "Ubicación")
    matched = matches.loc[matches["matched"]]
    same = (
        matched["Cargadores_2026"].eq(matched["Cargadores_2025"])
        & matched["Cargador_1_2026"].eq(matched["Cargador_1_2025"])
        & matched["Cantidad_t_2026"].eq(matched["Cantidad_t_2025"])
    )
    add("2026 frente a 2025 (sitios emparejados)", "mismos Cargadores, Cargador_1 y Cantidad_t", same, matched, "site_name_2026")
    same_fast = matched["Cargador_1_2026"].eq(matched["Cargador_1_2025"])
    add("2026 frente a 2025 (sitios emparejados)", "mismo Cargador_1", same_fast, matched, "site_name_2026")
    return pd.DataFrame(rows)


def match_2026_to_2025(l26: gpd.GeoDataFrame, l25: gpd.GeoDataFrame, ch_cfg: dict, epsg: int) -> pd.DataFrame:
    stop = {str(word) for word in ch_cfg["match_name_stopwords"]}
    max_d = float(ch_cfg["match_max_distance_m"])
    min_score = float(ch_cfg["match_min_name_score"])
    a = l26.to_crs(epsg=epsg)
    b = l25.to_crs(epsg=epsg)
    rows = []
    for idx, site in a.iterrows():
        distances = b.geometry.distance(site.geometry)
        near = distances.loc[distances.le(max_d)]
        best = None
        for jdx, dist in near.items():
            score = name_score(site["Ubicación"], b.at[jdx, "Ubicación"], stop)
            key = (score, -dist)
            if best is None or key > best[0]:
                best = (key, jdx, dist, score)
        row = {
            "fid_2026": int(site["FID"]),
            "site_name_2026": site["Ubicación"],
            "operator_2026": site["Operador"],
            "Cargadores_2026": site["Cargadores"],
            "Cargador_1_2026": site["Cargador_1"],
            "Cantidad_t_2026": site["Cantidad_t"],
            "candidates_within_max_m": int(len(near)),
        }
        if best is not None:
            _, jdx, dist, score = best
            row.update(
                {
                    "id_2025": int(b.at[jdx, "ID"]),
                    "site_name_2025": b.at[jdx, "Ubicación"],
                    "distance_m": float(dist),
                    "name_score": float(score),
                    "Cargadores_2025": b.at[jdx, "Cargadores"],
                    "Cargador_1_2025": b.at[jdx, "Cargador_1"],
                    "Cantidad_t_2025": b.at[jdx, "Cantidad_t"],
                    "n_dc_typed_2025": b.at[jdx, "n_dc_typed"],
                    "p_dc_max_kw_2025": b.at[jdx, "p_dc_max_kw"],
                    "p_dc_max_kw_nominal_2025": b.at[jdx, "p_dc_max_kw_nominal"],
                    "n_ccs_connectors_2025": b.at[jdx, "n_ccs_connectors"],
                    "n_gbt_connectors_2025": b.at[jdx, "n_gbt_connectors"],
                    "dc_types_2025": b.at[jdx, "dc_types"],
                }
            )
        row["matched"] = bool(best is not None and best[3] >= min_score)
        rows.append(row)
    return pd.DataFrame(rows)


def match_n5_to_2026(n5: pd.DataFrame, l26: gpd.GeoDataFrame, ch_cfg: dict, epsg: int) -> pd.DataFrame:
    """Empareja los cinco sitios del envío con la capa de 2026 por nombre.

    La distancia admitida es chargers.n5_match_max_distance_m y no la de 2026-2025: el envío
    geocodificó "Salitre" a 340 m del punto de la SDM con la misma dirección.
    """
    stop = {str(word) for word in ch_cfg["match_name_stopwords"]}
    max_d = float(ch_cfg["n5_match_max_distance_m"])
    min_score = float(ch_cfg["match_min_name_score"])
    pts = gpd.GeoDataFrame(n5.copy(), geometry=gpd.points_from_xy(n5["lon"], n5["lat"]), crs="EPSG:4326").to_crs(epsg=epsg)
    b = l26.to_crs(epsg=epsg)
    rows = []
    for idx, site in pts.iterrows():
        distances = b.geometry.distance(site.geometry)
        near = distances.loc[distances.le(max_d)]
        scored = sorted(
            ((name_score(site["site_name"], b.at[j, "Ubicación"], stop), -d, j, d) for j, d in near.items()),
            reverse=True,
        )
        if scored and scored[0][0] >= min_score:
            score, _, jdx, dist = scored[0]
            rows.append(
                {
                    "n5_index": idx,
                    "fid_2026": int(b.at[jdx, "FID"]),
                    "distance_m": float(dist),
                    "name_score": float(score),
                    "n5_address": site["address"],
                    "address_2026": b.at[jdx, "Dirección"],
                }
            )
        else:
            rows.append({"n5_index": idx, "fid_2026": None, "distance_m": np.nan, "name_score": np.nan})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Redes
# --------------------------------------------------------------------------------------------

def _power_fields(p_base: float, n_ccs: float, n_gbt: float, has_data: bool, ch_cfg: dict, status_data: str, status_assumed: str) -> dict:
    """D24: potencia base P_s y sensibilidad GB/T.

    Base: potencia máxima de los conectores CCS (campos sin ambigüedad). Si el sitio no tiene CCS
    con dato, P_s = chargers.fallback_power_kw (supuesto rotulado). Sensibilidad: los conectores GB/T
    toman cada valor de chargers.gbt_power_sensitivity_kw y P_s = max(CCS, GB/T).
    """
    fallback = float(ch_cfg["fallback_power_kw"])
    has_ccs = bool(has_data and pd.notna(p_base))
    row = {
        "p_s_kw": float(p_base) if has_ccs else fallback,
        "p_s_status": status_data if has_ccs else status_assumed,
        "n_ccs_connectors": float(n_ccs) if has_data else np.nan,
        "n_gbt_connectors": float(n_gbt) if has_data else np.nan,
    }
    for kw in ch_cfg["gbt_power_sensitivity_kw"]:
        if has_data and n_gbt and n_gbt > 0:
            value = max(float(p_base), float(kw)) if has_ccs else float(kw)
        else:
            value = row["p_s_kw"]
        row[f"p_s_kw_gbt{int(kw)}"] = value
    return row


def _site_rows_dc2025(l25: gpd.GeoDataFrame, price_zero_missing: bool, ch_cfg: dict) -> list[dict]:
    rows = []
    for _, site in l25.loc[l25["n_dc_typed"] > 0].iterrows():
        price = float(site["Precio____"]) if pd.notna(site["Precio____"]) else np.nan
        if price_zero_missing and price == 0:
            price = np.nan
        power = _power_fields(
            site["p_dc_max_kw"], site["n_ccs_connectors"], site["n_gbt_connectors"], True, ch_cfg,
            "dato: potencia máxima de los conectores CCS (capa 2025; D24)",
            "supuesto: el sitio solo tiene GB/T, de potencia desconocida (D24)",
        )
        rows.append(
            {
                "network": "DC2025",
                "source_layer": "SHP_202503_InfraRecarga",
                "source_id": int(site["ID"]),
                "site_name": site["Ubicación"],
                "address": _clean_text(site["Dirección"], ""),
                "operator": _clean_text(site["Operador"]),
                "fuente_field": _clean_text(site["Fuente"]),
                "lon": float(site.geometry.x),
                "lat": float(site.geometry.y),
                "c_s": int(site["n_dc_typed"]),
                "c_s_status": "dato: conectores DC por tipo (capa 2025)",
                "fast_count_layer_field": int(site["Cargador_1"]),
                **power,
                "p_s_kw_nominal_bloqueA": float(site["p_dc_max_kw_nominal"]),
                "dc_types_2025": site["dc_types"],
                "hours_text": _clean_text(site["Horario"]),
                "price_cop_per_kwh": price,
                "price_status": "dato (capa 2025)" if pd.notna(price) else "sin dato",
            }
        )
    return rows


def _site_rows_dc2026(l26: gpd.GeoDataFrame, matches: pd.DataFrame, ch_cfg: dict) -> list[dict]:
    by_fid = matches.set_index("fid_2026")
    rows = []
    for _, site in l26.loc[l26["Cargador_1"] > 0].iterrows():
        match = by_fid.loc[int(site["FID"])]
        has_dc_2025 = bool(match["matched"]) and float(match.get("n_dc_typed_2025", 0) or 0) > 0
        price = float(site["Precio____"]) if pd.notna(site["Precio____"]) else np.nan
        if bool(ch_cfg["price_zero_is_missing"]) and price == 0:
            price = np.nan
        if has_dc_2025:
            assumed = "supuesto: el sitio emparejado en 2025 solo tiene GB/T, de potencia desconocida (D24)"
        elif bool(match["matched"]):
            assumed = "supuesto: el sitio emparejado en 2025 no tenía conectores DC"
        else:
            assumed = "supuesto: sin sitio emparejado en 2025"
        power = _power_fields(
            match.get("p_dc_max_kw_2025"), match.get("n_ccs_connectors_2025"), match.get("n_gbt_connectors_2025"),
            has_dc_2025, ch_cfg, "dato: potencia máxima de los conectores CCS del sitio emparejado en 2025 (D24)", assumed,
        )
        has_power = power["p_s_status"].startswith("dato")
        rows.append(
            {
                "network": "DC2026",
                "source_layer": "SHP_202603_InfraRecarga",
                "source_id": int(site["FID"]),
                "site_name": site["Ubicación"],
                "address": _clean_text(site["Dirección"], ""),
                "operator": _clean_text(site["Operador"]),
                "fuente_field": _clean_text(site["Fuente"]),
                "lon": float(site.geometry.x),
                "lat": float(site.geometry.y),
                "c_s": int(site["Cargador_1"]),
                "c_s_status": "dato: Cargador_1 (capa 2026), leído como cargadores rápidos",
                "fast_count_layer_field": int(site["Cargador_1"]),
                **power,
                "p_s_kw_nominal_bloqueA": float(match["p_dc_max_kw_nominal_2025"]) if has_dc_2025 else float(ch_cfg["fallback_power_kw"]),
                "dc_types_2025": match.get("dc_types_2025") if has_dc_2025 else "",
                "match_id_2025": match.get("id_2025") if bool(match["matched"]) else None,
                "match_name_2025": match.get("site_name_2025") if bool(match["matched"]) else None,
                "match_distance_m": match.get("distance_m") if bool(match["matched"]) else np.nan,
                "match_name_score": match.get("name_score") if bool(match["matched"]) else np.nan,
                "hours_text": _clean_text(site["Horario"]),
                "price_cop_per_kwh": price,
                "price_status": "dato (capa 2026)" if pd.notna(price) else "sin dato",
            }
        )
    return rows


def _site_rows_n5(n5: pd.DataFrame, n5_match: pd.DataFrame, dc2026_rows: list[dict]) -> list[dict]:
    by_fid = {row["source_id"]: row for row in dc2026_rows}
    rows = []
    for idx, site in n5.iterrows():
        match = n5_match.loc[n5_match["n5_index"].eq(idx)].iloc[0]
        base = by_fid.get(int(match["fid_2026"])) if pd.notna(match["fid_2026"]) else None
        if base is None:
            raise ValueError(f"El sitio N5 {site['site_name']!r} no empareja con un sitio DC de 2026")
        row = dict(base)
        # N5 toma el punto oficial de la SDM (capa 2026), igual que DC2026: así N5 es un subconjunto
        # exacto de DC2026. El punto del envío y su distancia al oficial quedan registrados.
        row.update(
            {
                "network": "N5",
                "source_layer": "bogota_public_fast_sites_current.csv (envío) emparejado con SHP_202603_InfraRecarga",
                "source_id": idx + 1,
                "site_name_envio": site["site_name"],
                "address_envio": site["address"],
                "lon_envio": float(site["lon"]),
                "lat_envio": float(site["lat"]),
                "n5_match_fid_2026": int(match["fid_2026"]),
                "n5_match_distance_m": float(match["distance_m"]),
            }
        )
        row["c_s_status"] = row["c_s_status"].replace("dato:", "dato (sitio emparejado en 2026):")
        rows.append(row)
    return rows


def _attach_hours(sites: pd.DataFrame, ch_cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_missing = tuple(float(x) for x in ch_cfg["missing_hours_base"])
    sens_missing = tuple(float(x) for x in ch_cfg["missing_hours_sensitivity"])
    long_rows = []
    status, flags_col, summary = [], [], []
    for _, site in sites.iterrows():
        parsed, flags = parse_hours(site["hours_text"])
        status.append("dato" if parsed is not None else "supuesto")
        flags_col.append("; ".join(flags))
        summary.append(_hours_summary(parsed))
        for day in range(7):
            if parsed is None:
                base, sens, day_status = base_missing, sens_missing, "supuesto"
            else:
                base = sens = parsed.get(day, (np.nan, np.nan))
                day_status = "dato" if day in parsed else "dato: cerrado"
            long_rows.append(
                {
                    "site_key": site["site_key"],
                    "network": site["network"],
                    "weekday": day,
                    "weekday_name": DAY_NAMES[day],
                    "base_open_from_h": base[0],
                    "base_open_to_h": base[1],
                    "sensitivity_open_from_h": sens[0],
                    "sensitivity_open_to_h": sens[1],
                    "status": day_status,
                }
            )
    sites = sites.copy()
    sites["hours_status"] = status
    sites["hours_parse_flags"] = flags_col
    sites["hours_parsed"] = summary
    hours = pd.DataFrame(long_rows)
    monday = hours.loc[hours["weekday"].eq(0)].set_index("site_key")
    sites["monday_open_from_h_base"] = sites["site_key"].map(monday["base_open_from_h"])
    sites["monday_open_to_h_base"] = sites["site_key"].map(monday["base_open_to_h"])
    sites["monday_open_from_h_sensitivity"] = sites["site_key"].map(monday["sensitivity_open_from_h"])
    sites["monday_open_to_h_sensitivity"] = sites["site_key"].map(monday["sensitivity_open_to_h"])
    return sites, hours


def _snap(sites: pd.DataFrame, nodes: pd.DataFrame, epsg: int, max_snap: float) -> pd.DataFrame:
    node_gdf = gpd.GeoDataFrame(nodes, geometry=gpd.points_from_xy(nodes["lon"], nodes["lat"]), crs="EPSG:4326").to_crs(epsg=epsg)
    pts = gpd.GeoDataFrame(sites.copy(), geometry=gpd.points_from_xy(sites["lon"], sites["lat"]), crs="EPSG:4326").to_crs(epsg=epsg)
    snapped = gpd.sjoin_nearest(pts, node_gdf[["node", "geometry"]], how="left", distance_col="snap_distance_m")
    snapped = snapped.loc[~snapped.index.duplicated(keep="first")].drop(columns=["index_right"], errors="ignore")
    out = pd.DataFrame(snapped.drop(columns="geometry"))
    out["snap_within_max"] = out["snap_distance_m"].le(max_snap)
    return out


def main() -> int:
    started = datetime.now(timezone.utc)
    cfg = load_config()
    ch_cfg = cfg["chargers"]
    paths = r1_paths(cfg)
    epsg = int(cfg["project"]["map_epsg"])
    for key in ("processed_dir", "tables_dir", "logs_dir"):
        paths[key].mkdir(parents=True, exist_ok=True)

    raw_dir = paths["raw_dir"]
    n5_path = ROOT / cfg["local_inputs"]["current_fast_sites"]
    nodes_path = paths["processed_dir"] / "bogota_drive_nodes.csv"
    l25_path = raw_dir / f"{ch_cfg['layer_2025']}.geojson"
    l26_path = raw_dir / f"{ch_cfg['layer_2026']}.geojson"

    l25, dc_fields, ac_fields = load_2025(raw_dir, ch_cfg)
    l26 = load_2026(raw_dir, ch_cfg)
    n5 = pd.read_csv(n5_path)
    nodes = pd.read_csv(nodes_path)

    matches = match_2026_to_2025(l26, l25, ch_cfg, epsg)
    checks = interpretation_checks(l25, l26, matches)

    dc2025 = _site_rows_dc2025(l25, bool(ch_cfg["price_zero_is_missing"]), ch_cfg)
    dc2026 = _site_rows_dc2026(l26, matches, ch_cfg)
    n5_match = match_n5_to_2026(n5, l26, ch_cfg, epsg)
    n5_rows = _site_rows_n5(n5, n5_match, dc2026)

    sites = pd.DataFrame(n5_rows + dc2025 + dc2026)
    order = {name: k for k, name in enumerate(ch_cfg["networks"])}
    sites["network_order"] = sites["network"].map(order)
    sites = sites.sort_values(["network_order", "source_id"]).drop(columns="network_order").reset_index(drop=True)
    sites["site_key"] = [
        f"{net}-{k + 1:02d}" for net, k in zip(sites["network"], sites.groupby("network").cumcount())
    ]
    sites, hours = _attach_hours(sites, ch_cfg)
    snapped = _snap(sites, nodes, epsg, float(ch_cfg["max_snap_distance_m"]))
    sites = sites.merge(snapped[["site_key", "node", "snap_distance_m", "snap_within_max"]], on="site_key", how="left")
    sites["colocated_group"] = (
        sites.groupby(["network", "node"])["site_key"].transform(lambda s: s.iloc[0] if len(s) > 1 else "")
    )
    sites["odt_site"] = sites["operator"].str.contains("OPERADORA DISTRITAL", case=False, na=False) | sites["operator"].eq("ODT")
    sites["fallback_power_sensitivity_kw"] = [
        "; ".join(f"{v:g}" for v in ch_cfg["fallback_power_sensitivity_kw"]) if status.startswith("supuesto") else ""
        for status in sites["p_s_status"]
    ]
    sites["included"] = sites["snap_within_max"]

    # Salidas.
    out_sites = paths["processed_dir"] / "charger_sites_r1.csv"
    out_hours = paths["processed_dir"] / "charger_site_hours_r1.csv"
    out_table_sites = paths["tables_dir"] / "table_charger_networks_sites.csv"
    out_summary = paths["tables_dir"] / "table_charger_networks_summary.csv"
    out_match = paths["tables_dir"] / "table_charger_match_2026_2025.csv"
    out_checks = paths["tables_dir"] / "table_charger_field_interpretation.csv"
    out_odt = paths["tables_dir"] / "table_charger_odt_sites_2026.csv"
    out_excl = paths["tables_dir"] / "table_charger_snap_exclusions_r1.csv"

    sites.to_csv(out_sites, index=False)
    hours.to_csv(out_hours, index=False)
    gbt_cols = [f"p_s_kw_gbt{int(kw)}" for kw in ch_cfg["gbt_power_sensitivity_kw"]]
    table_cols = [
        "network", "site_key", "site_name", "operator", "fuente_field", "c_s", "c_s_status", "p_s_kw", "p_s_status",
        *gbt_cols, "p_s_kw_nominal_bloqueA", "n_ccs_connectors", "n_gbt_connectors",
        "dc_types_2025", "hours_text", "hours_status", "monday_open_from_h_base", "monday_open_to_h_base",
        "monday_open_from_h_sensitivity", "monday_open_to_h_sensitivity", "price_cop_per_kwh", "price_status",
        "node", "snap_distance_m", "snap_within_max", "colocated_group", "match_name_2025", "match_distance_m",
        "match_name_score",
    ]
    sites[[c for c in table_cols if c in sites.columns]].to_csv(out_table_sites, index=False)
    summary = (
        sites.groupby("network", sort=False)
        .agg(
            sites=("site_key", "count"),
            sites_snapped_within_max=("snap_within_max", "sum"),
            max_snap_distance_m=("snap_distance_m", "max"),
            fast_connectors_c_s=("c_s", "sum"),
            p_s_from_data=("p_s_status", lambda s: int(s.str.startswith("dato").sum())),
            p_s_assumed=("p_s_status", lambda s: int(s.str.startswith("supuesto").sum())),
            p_s_min_kw=("p_s_kw", "min"),
            p_s_max_kw=("p_s_kw", "max"),
            hours_from_data=("hours_status", lambda s: int(s.eq("dato").sum())),
            hours_assumed=("hours_status", lambda s: int(s.eq("supuesto").sum())),
            odt_sites=("odt_site", "sum"),
            colocated_sites=("colocated_group", lambda s: int(s.ne("").sum())),
        )
        .reset_index()
    )
    summary.to_csv(out_summary, index=False)
    # D24 y D25: potencia por estándar y compatibilidad de conectores (solo DC2025 trae tipos).
    std_rows = []
    for network, group in sites.groupby("network", sort=False):
        typed = group["n_ccs_connectors"].notna()
        row = {
            "network": network,
            "sites": int(len(group)),
            "sites_with_connector_types": int(typed.sum()),
            "sites_with_ccs": int((group["n_ccs_connectors"] > 0).sum()),
            "sites_with_gbt": int((group["n_gbt_connectors"] > 0).sum()),
            "sites_gbt_only": int(((group["n_gbt_connectors"] > 0) & (group["n_ccs_connectors"].fillna(0) == 0)).sum()),
            "ccs_connectors": float(group["n_ccs_connectors"].sum()),
            "gbt_connectors": float(group["n_gbt_connectors"].sum()),
            "p_s_base_from_ccs_data": int(group["p_s_status"].str.startswith("dato").sum()),
            "p_s_base_assumed": int(group["p_s_status"].str.startswith("supuesto").sum()),
            "p_s_base_changed_vs_bloqueA": int((group["p_s_kw"] != group["p_s_kw_nominal_bloqueA"]).sum()),
        }
        for col in gbt_cols:
            row[f"sites_{col}_differs_from_base"] = int((group[col] != group["p_s_kw"]).sum())
        std_rows.append(row)
    out_std = paths["tables_dir"] / "table_charger_power_and_connector_standard.csv"
    pd.DataFrame(std_rows).to_csv(out_std, index=False)
    matches.to_csv(out_match, index=False)
    checks.to_csv(out_checks, index=False)
    odt = l26.loc[l26["Operador"].astype(str).str.contains("OPERADORA DISTRITAL", case=False, na=False)].copy()
    odt["in_n5"] = odt["FID"].isin(n5_match["fid_2026"].dropna().astype(int))
    odt[["FID", "Ubicación", "Dirección", "Horario", "Fuente", "Operador", "Precio____", "Cargadores", "Cargador_1", "Cantidad_t", "in_n5"]].to_csv(out_odt, index=False)
    sites.loc[~sites["snap_within_max"]].to_csv(out_excl, index=False)

    fuente_counts = l26["Fuente"].value_counts().to_dict()
    manifest_path = paths["logs_dir"] / "build_charger_networks_manifest.json"
    write_manifest(
        manifest_path,
        script="scripts/11_build_charger_networks.py",
        task="C15",
        started=started,
        inputs=[Path(__file__), ROOT / "src/routing_ev/r1_io.py", n5_path, nodes_path, l25_path, l26_path],
        outputs=[out_sites, out_hours, out_table_sites, out_summary, out_std, out_match, out_checks, out_odt, out_excl],
        extra={
            "dc_fields_2025": dc_fields,
            "ac_fields_2025": ac_fields,
            "fuente_counts_2026": fuente_counts,
            "odt_sites_2026": odt["Ubicación"].tolist(),
            "summary": summary.to_dict(orient="records"),
        },
    )
    print(checks.to_string(index=False))
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
