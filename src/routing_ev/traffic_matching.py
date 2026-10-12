"""Funciones compartidas por 12 y 12b (revisión R1, C16).

Asociación de líneas medidas (tramos Waze, corredores Bitcarrier) a las aristas dirigidas de la red
OSM de 02, más utilidades de registro (SHA-256, versiones). Ningún parámetro de modelo vive aquí: los
umbrales llegan desde la sección [traffic] del TOML.
"""
from __future__ import annotations

from importlib import metadata
from pathlib import Path
import hashlib
import platform
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path, root: Path) -> dict[str, object]:
    path = Path(path)
    return {
        "path": str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def environment_record() -> dict[str, object]:
    packages = {}
    for name in ["numpy", "pandas", "geopandas", "shapely", "pyarrow", "pyogrio", "scipy", "requests"]:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
        "geos": shapely.geos_version_string,
    }


def azimuth_deg(x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray) -> np.ndarray:
    """Rumbo desde el norte, en grados [0, 360), en coordenadas planas."""
    return (np.degrees(np.arctan2(np.asarray(x1) - x0, np.asarray(y1) - y0)) + 360.0) % 360.0


def angle_diff_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = np.abs(np.asarray(a) - np.asarray(b)) % 360.0
    return np.minimum(diff, 360.0 - diff)


def load_directed_edges(path: Path, epsg: int) -> gpd.GeoDataFrame:
    """Aristas dirigidas de 02, proyectadas, con punto medio y rumbo de u a v.

    La geometría de 02 es un segmento de u a v (también en el sentido inverso de las vías de doble
    sentido), así que el rumbo sale de su primer y último vértice.
    """
    columns = ["u", "v", "highway", "name", "length_m", "speed_kph", "travel_min", "osm_id"]
    if Path(path).suffix == ".parquet":
        # GeoParquet de 02 --r1 (data/processed/r1/bogota_drive_edges_directed.parquet).
        edges = gpd.read_parquet(path, columns=columns + ["geometry"])
    else:
        edges = gpd.read_file(path, engine="pyogrio", columns=columns, use_arrow=True)
    if edges.duplicated(["u", "v"]).any():
        raise ValueError("Hay pares (u, v) repetidos en las aristas: la clave de arista no es única.")
    edges = edges.to_crs(epsg=epsg)
    coords = shapely.get_coordinates(edges.geometry.values)
    counts = shapely.get_num_coordinates(edges.geometry.values)
    if not np.all(counts == 2):
        raise ValueError("Se esperaban aristas de dos vértices (02 escribe un segmento por arista).")
    start = coords[0::2]
    end = coords[1::2]
    edges["x0"], edges["y0"] = start[:, 0], start[:, 1]
    edges["x1"], edges["y1"] = end[:, 0], end[:, 1]
    edges["mx"] = (edges["x0"] + edges["x1"]) / 2.0
    edges["my"] = (edges["y0"] + edges["y1"]) / 2.0
    edges["bearing_deg"] = azimuth_deg(edges["x0"].values, edges["y0"].values, edges["x1"].values, edges["y1"].values)
    edges["geom_len_m"] = shapely.length(edges.geometry.values)
    edges = edges.reset_index(drop=True)
    return edges


def explode_segments(lines: gpd.GeoDataFrame, id_col: str) -> pd.DataFrame:
    """Un renglón por segmento recto de cada línea, con su rumbo, en el orden de los vértices."""
    rows = []
    for line_idx, geom in enumerate(lines.geometry.values):
        parts = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
        for part in parts:
            xy = np.asarray(part.coords)[:, :2]
            if len(xy) < 2:
                continue
            seg = np.column_stack([xy[:-1], xy[1:]])
            keep = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]) > 1e-6
            seg = seg[keep]
            if len(seg) == 0:
                continue
            frame = pd.DataFrame(seg, columns=["sx0", "sy0", "sx1", "sy1"])
            frame["line_idx"] = line_idx
            rows.append(frame)
    segments = pd.concat(rows, ignore_index=True)
    segments[id_col] = lines[id_col].values[segments["line_idx"].values]
    segments["seg_bearing_deg"] = azimuth_deg(
        segments["sx0"].values, segments["sy0"].values, segments["sx1"].values, segments["sy1"].values
    )
    return segments


def match_edges_to_lines(
    edges: gpd.GeoDataFrame,
    lines: gpd.GeoDataFrame,
    id_col: str,
    max_distance_m: float,
    max_bearing_diff_deg: float,
    min_overlap_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Asocia aristas dirigidas a líneas dirigidas (mismo sistema de coordenadas plano).

    Criterio, por par (arista, línea):
    1. distancia del punto medio de la arista al segmento más cercano de la línea <= max_distance_m;
    2. diferencia de rumbo entre la arista y ese segmento <= max_bearing_diff_deg (respeta el sentido);
    3. fracción de la longitud de la arista dentro de la franja de max_distance_m alrededor de la línea
       >= min_overlap_fraction (evita que una arista larga que solo toca el extremo de la línea quede
       asociada).
    Si varias líneas cumplen, gana la de menor distancia; luego, menor diferencia de rumbo; luego, menor id.

    Devuelve (asociación elegida por arista, todos los pares que cumplen los tres criterios).
    """
    segments = explode_segments(lines, id_col)
    seg_geoms = shapely.linestrings(
        np.stack(
            [segments[["sx0", "sy0"]].values, segments[["sx1", "sy1"]].values],
            axis=1,
        )
    )
    tree = shapely.STRtree(seg_geoms)
    mids = shapely.points(edges["mx"].values, edges["my"].values)
    edge_idx, seg_idx = tree.query(mids, predicate="dwithin", distance=max_distance_m)
    dist = shapely.distance(mids[edge_idx], seg_geoms[seg_idx])
    bdiff = angle_diff_deg(edges["bearing_deg"].values[edge_idx], segments["seg_bearing_deg"].values[seg_idx])
    pairs = pd.DataFrame(
        {
            "edge_idx": edge_idx,
            "line_idx": segments["line_idx"].values[seg_idx],
            "dist_m": dist,
            "bearing_diff_deg": bdiff,
        }
    )
    pairs = pairs[(pairs["dist_m"] <= max_distance_m) & (pairs["bearing_diff_deg"] <= max_bearing_diff_deg)]
    # Por par (arista, línea), el segmento más cercano que cumple el rumbo.
    pairs = pairs.sort_values(["edge_idx", "line_idx", "dist_m", "bearing_diff_deg"]).drop_duplicates(
        ["edge_idx", "line_idx"], keep="first"
    )
    if pairs.empty:
        empty = pairs.assign(overlap_fraction=pd.Series(dtype=float))
        return empty, empty
    buffers = shapely.buffer(lines.geometry.values, max_distance_m)
    edge_geoms = edges.geometry.values
    inter = shapely.intersection(edge_geoms[pairs["edge_idx"].values], buffers[pairs["line_idx"].values])
    lengths = edges["geom_len_m"].values[pairs["edge_idx"].values]
    pairs["overlap_fraction"] = np.where(lengths > 0, shapely.length(inter) / lengths, 0.0)
    pairs = pairs[pairs["overlap_fraction"] >= min_overlap_fraction].copy()
    pairs[id_col] = lines[id_col].values[pairs["line_idx"].values]
    best = pairs.sort_values(["edge_idx", "dist_m", "bearing_diff_deg", id_col]).drop_duplicates("edge_idx", keep="first")
    return best.reset_index(drop=True), pairs.reset_index(drop=True)
