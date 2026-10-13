"""Figuras del manuscrito revisado (R1): área de estudio, método, RQ1, mapa por UTAM, RQ2 y RQ3.

Lee solo tablas y capas ya producidas por los scripts 02, 11, 12, 12b, 15, 16 y 20; no recalcula el
experimento. Escribe cada figura en PDF vectorial y en PNG de 600 dpi en [paths_r1].figures_dir y un
manifiesto con entradas y salidas (SHA-256) en [paths_r1].logs_dir.

Comando: `.venv/bin/python scripts/22_build_r1_figures.py`.

Figuras (los textos dentro de la figura van en inglés, como el manuscrito):

- fig_r1_study_area: (a) UTAM analizadas con el estrato de carga y los sitios de las tres redes;
  (b) aristas del grafo con velocidad Waze y con razón diaria Bitcarrier. EPSG de [project].map_epsg.
- fig_r1_method: (a) los cinco pasos del método; (b) regímenes de información y recurso tras una
  llegada fallida (regla de la etapa 2: cola solo si el sitio está abierto, tiene un punto DC que
  funciona y la espera realizada no supera W barra). Esquema sin cifras.
- fig_r1_rq1_empty_set: probabilidad de conjunto factible vacío según el SoC, por red, con IC 95 %,
  un panel por ocupación rho (con q base); causa del vacío por red y SoC en el nivel base.
- fig_r1_empty_by_utam: probabilidad de conjunto vacío por UTAM de origen con SoC 0,20 (especificación
  9b; columna `soc020` del GeoJSON de 20), nivel base, un panel por red, misma escala de color.
- fig_r1_rq2_ranking: compromiso tiempo-energía de las reglas (diferencias pareadas con la mejor regla
  en cada criterio, con IC 95 %), un panel por red; distribución del regret de T+W frente a min(T+W).
- fig_r1_rq3_information: por red y régimen de información, proporción de decisiones que cargan,
  tiempo hasta empezar a cargar frente al régimen completo (decisiones comunes), llegadas fallidas y
  varamientos por 1.000 decisiones; demanda fija (marcador lleno) y adaptada (marcador hueco).

Ninguna cifra de resultados está escrita en el código: todo valor que aparece en una figura sale de los
archivos de entrada. Las únicas constantes son de presentación (tamaños, colores, rótulos, clases).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import sys

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import box  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402
from routing_ev.r1_io import r1_paths, write_manifest  # noqa: E402

# ---------------------------------------------------------------------------------------------
# Presentación (no son cifras de resultados)
# ---------------------------------------------------------------------------------------------

FULL_WIDTH_IN = 6.5  # ancho de texto de una columna
PNG_DPI = 600
FONT_PT = 8.0  # letra mínima al tamaño final
LABEL_PT = 8.5
PANEL_PT = 9.5

# Paleta de Okabe e Ito (apta para daltónicos); la forma y el trazo separan las series en gris.
OI = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
}

NETWORK_LABEL = {"N5": "N5", "DC2025": "DC-2025", "DC2026": "DC-2026"}
NETWORK_STYLE = {
    "N5": dict(color=OI["black"], marker="o", ls="-"),
    "DC2025": dict(color=OI["blue"], marker="s", ls="--"),
    "DC2026": dict(color=OI["orange"], marker="^", ls="-."),
}

RULE_LABEL = {
    "min_tw": "min(T+W)-feasible",
    "replenish": "Time-to-replenish",
    "composite": "Composite",
    "fastest": "Fastest-feasible",
    "nearest": "Nearest-feasible",
    "energy": "Energy-feasible",
}
RULE_ORDER = ["min_tw", "replenish", "composite", "fastest", "nearest", "energy"]
RULE_STYLE = {
    "min_tw": dict(color=OI["black"], marker="o", ls="-"),
    "replenish": dict(color=OI["green"], marker="D", ls=(0, (1, 1))),
    "composite": dict(color=OI["blue"], marker="s", ls="--"),
    "fastest": dict(color=OI["vermillion"], marker="v", ls="-"),
    "nearest": dict(color=OI["purple"], marker="P", ls=(0, (6, 1.5, 1, 1.5, 1, 1.5))),
    "energy": dict(color=OI["orange"], marker="^", ls="-."),
}

# Causa del vacío, en el orden secuencial del motor ([experiment].empty_cause_order).
CAUSE_LABEL = {
    "battery": "Battery (no site reachable above the reserve)",
    "closed": "Site closed on arrival",
    "down": "Site down (no working DC point)",
    "saturated": "Saturated queue",
    "wait": "Wait above the {w:g}-min limit",  # el límite sale de [experiment].wait_max_min
}
CAUSE_STYLE = {
    "battery": dict(color=OI["blue"], hatch="////"),
    "closed": dict(color=OI["yellow"], hatch="...."),
    "down": dict(color=OI["black"], hatch=""),
    "saturated": dict(color=OI["vermillion"], hatch="xxxx"),
    "wait": dict(color=OI["sky"], hatch=""),
}

# Mapa
MAP_COLORS = {
    "freight": "#dcdcdc",
    "other": "#ffffff",
    "not_analyzed": "#ffffff",
    "utam_edge": "#8c8c8c",
    "hatch_edge": "#a0a0a0",
    "dc_boundary": "#000000",
    "roads": "#cfcfcf",
    "waze": OI["sky"],
    "bitcarrier": "#000000",
}
SITE_GROUP_STYLE = {
    "n5": dict(marker="o", facecolor=OI["black"], edgecolor="white", label="In N5, DC-2025 and DC-2026"),
    "dc2025_both": dict(marker="s", facecolor=OI["blue"], edgecolor="white", label="In DC-2025 and DC-2026"),
    "dc2025_only": dict(marker="s", facecolor="white", edgecolor=OI["blue"], label="In DC-2025 only"),
    "dc2026_only": dict(marker="^", facecolor=OI["orange"], edgecolor="black", label="In DC-2026 only"),
}
SITE_AREA_PER_POINT = 22.0  # pt^2 por punto de carga DC
MAP_MARGIN_M = 700.0
SCALEBAR_KM = 5

# Mapa por UTAM (D22): SoC del mapa (especificación 9b) y bordes de clase en % (presentación, no resultados).
MAP_SOC = 0.20
EMPTY_CLASS_EDGES = (0, 5, 10, 25, 50, 75, 100)
UTAM_MAP_SITE_AREA = 20.0  # pt^2, igual para todos los sitios

# RQ3: regímenes de la figura (claves de [stage2.regimes]) y demandas ([stage2].demand_models).
REGIME_ORDER = ["static", "static_rank_only", "availability", "complete"]
REGIME_LABEL = {
    "static": "Static, filtered",
    "static_rank_only": "Static, ranking only",
    "availability": "Availability",
    "complete": "Full (perfect information)",
}
REGIME_STYLE = {
    "static": dict(color=OI["vermillion"], marker="s"),
    "static_rank_only": dict(color=OI["orange"], marker="D"),
    "availability": dict(color=OI["blue"], marker="^"),
    "complete": dict(color=OI["black"], marker="o"),
}
DEMAND_ORDER = ["fixed", "adaptive"]

FIG_SIZES: dict = {}  # tamaño final y caja de contenido de cada figura (va al manifiesto)
BOUNDARY_LS = (0, (4, 2))


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": FONT_PT,
        "axes.labelsize": LABEL_PT,
        "axes.titlesize": LABEL_PT,
        "xtick.labelsize": FONT_PT,
        "ytick.labelsize": FONT_PT,
        "legend.fontsize": FONT_PT,
        "legend.title_fontsize": FONT_PT,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "lines.linewidth": 1.2,
        "hatch.linewidth": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        # STIX sans viene con matplotlib: símbolos y caligráficas (\mathcal) sin depender de fuentes del sistema.
        "mathtext.fontset": "stixsans",
        "savefig.dpi": PNG_DPI,
        "figure.dpi": 100,
    })


def panel_letter(ax, letter: str) -> None:
    """Letra de panel arriba a la izquierda, dentro del marco, sobre fondo blanco."""
    ax.text(0.03, 0.97, f"({letter})", transform=ax.transAxes, ha="left", va="top", fontsize=PANEL_PT,
            fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))


def save(fig, out_dir: Path, name: str, written: list[Path], sizes: dict | None = None) -> None:
    """Guarda al tamaño exacto (sin recorte automático) y falla si algo queda fuera del lienzo.

    Así el ancho del archivo es el ancho de impresión y la letra de 8 pt no se reduce al insertarla.
    """
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    W, H = fig.get_size_inches()
    tol = 0.01
    if bb.x0 < -tol or bb.y0 < -tol or bb.x1 > W + tol or bb.y1 > H + tol:
        raise ValueError(f"{name}: contenido fuera del lienzo: ({bb.x0:.2f}, {bb.y0:.2f}) a ({bb.x1:.2f}, {bb.y1:.2f}) "
                         f"en {W:.2f} x {H:.2f} in")
    for ext in ("pdf", "png"):
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=PNG_DPI if ext == "png" else None)
        written.append(path)
    sizes = FIG_SIZES if sizes is None else sizes
    sizes[name] = {"width_in": round(float(W), 3), "height_in": round(float(H), 3),
                   "content_bbox_in": [round(float(v), 3) for v in (bb.x0, bb.y0, bb.x1, bb.y1)]}
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Figura: área de estudio
# ---------------------------------------------------------------------------------------------


def _edge_lines(edges: gpd.GeoDataFrame, keys: pd.DataFrame | None, tol_m: float) -> list[np.ndarray]:
    """Geometrías de aristas (sin duplicar el sentido contrario), fusionadas y simplificadas."""
    sel = edges if keys is None else edges.merge(keys.drop_duplicates(), on=["u", "v"], how="inner")
    if sel.empty:
        return []
    a = np.where(sel["u"].to_numpy() < sel["v"].to_numpy(), sel["u"], sel["v"])
    b = np.where(sel["u"].to_numpy() < sel["v"].to_numpy(), sel["v"], sel["u"])
    sel = sel.assign(_a=a, _b=b).drop_duplicates(["_a", "_b"])
    merged = shapely.line_merge(shapely.union_all(sel.geometry.to_numpy()))
    merged = shapely.simplify(merged, tol_m)
    parts = shapely.get_parts(merged)
    return [np.asarray(shapely.get_coordinates(p)) for p in parts if not p.is_empty]


def _scalebar(ax, extent: tuple[float, float, float, float], km: int) -> None:
    """Barra de escala de dos tramos sobre un fondo blanco, abajo a la izquierda."""
    x0, y0, x1, y1 = extent
    w, hgt = x1 - x0, y1 - y0
    bx = x0 + 0.06 * w
    by = y0 + 0.03 * hgt
    length = km * 1000.0
    h = 0.010 * hgt
    ax.add_patch(Rectangle((bx - 0.03 * w, by - 0.015 * hgt), length + 0.14 * w, h + 0.06 * hgt,
                           facecolor="white", edgecolor="none", zorder=19))
    ax.add_patch(Rectangle((bx, by), length / 2, h, facecolor="black", edgecolor="black", lw=0.6, zorder=20))
    ax.add_patch(Rectangle((bx + length / 2, by), length / 2, h, facecolor="white", edgecolor="black", lw=0.6, zorder=20))
    ax.text(bx, by + h * 1.5, "0", ha="center", va="bottom", fontsize=FONT_PT, zorder=21)
    ax.text(bx + length, by + h * 1.5, f"{km:g} km", ha="center", va="bottom", fontsize=FONT_PT, zorder=21)


def _north_arrow(ax, extent: tuple[float, float, float, float]) -> None:
    x0, y0, x1, y1 = extent
    x = x0 + 0.09 * (x1 - x0)
    ytop = y1 - 0.085 * (y1 - y0)
    ylen = 0.055 * (y1 - y0)
    half = 0.035 * (x1 - x0)
    ax.add_patch(Polygon([[x, ytop], [x - half, ytop - ylen], [x, ytop - 0.72 * ylen]], closed=True,
                         facecolor="black", edgecolor="black", lw=0.6, zorder=20))
    ax.add_patch(Polygon([[x, ytop], [x + half, ytop - ylen], [x, ytop - 0.72 * ylen]], closed=True,
                         facecolor="white", edgecolor="black", lw=0.6, zorder=20))
    ax.text(x, ytop - ylen - 0.01 * (y1 - y0), "N", ha="center", va="top", fontsize=PANEL_PT, fontweight="bold", zorder=20)


def _site_groups(sites: pd.DataFrame) -> pd.DataFrame:
    """Un registro por sitio físico, con su pertenencia a las redes.

    El sitio físico es el de la capa de 2025 cuando el sitio de 2026 o de N5 está emparejado con ella
    (match_id_2025); si no, el sitio de 2026. Los puntos de carga DC (c_s) son los de la capa más
    reciente que lista el sitio.
    """
    rows = {}
    for _, r in sites[sites["included"]].iterrows():
        if r["network"] == "DC2025":
            key = f"2025-{int(r['source_id'])}"
        elif pd.notna(r["match_id_2025"]) and (
            (sites["network"].eq("DC2025") & sites["source_id"].eq(r["match_id_2025"])).any()
        ):
            key = f"2025-{int(r['match_id_2025'])}"
        else:
            key = f"{r['network']}-{int(r['source_id'])}"
        rec = rows.setdefault(key, {"networks": set(), "lon": r["lon"], "lat": r["lat"], "c_s": {}, "names": set()})
        rec["networks"].add(r["network"])
        rec["c_s"][r["network"]] = int(r["c_s"])
        rec["names"].add(r["site_name"])
        if r["network"] == "DC2026":  # coordenadas de la capa más reciente
            rec["lon"], rec["lat"] = r["lon"], r["lat"]
    out = []
    for key, rec in rows.items():
        nets = rec["networks"]
        if "N5" in nets:
            group = "n5"
        elif nets == {"DC2025", "DC2026"}:
            group = "dc2025_both"
        elif nets == {"DC2025"}:
            group = "dc2025_only"
        elif nets == {"DC2026"}:
            group = "dc2026_only"
        else:
            raise ValueError(f"Pertenencia de sitio no prevista: {key} {nets}")
        c_latest = rec["c_s"].get("DC2026", rec["c_s"].get("DC2025", rec["c_s"].get("N5")))
        out.append({"key": key, "group": group, "lon": rec["lon"], "lat": rec["lat"], "c_s": c_latest,
                    "networks": ",".join(sorted(nets)), "names": " / ".join(sorted(rec["names"]))})
    return pd.DataFrame(out)


def fig_study_area(cfg: dict, P: dict, inputs: list[Path], written: list[Path]) -> dict:
    epsg = int(cfg["project"]["map_epsg"])
    muni = cfg["origins"]["municipality_code"]
    utam_dir = ROOT / cfg["local_inputs"]["utam_shapefile_dir"]
    utam_shp = next(utam_dir.glob("*.shp"))
    registry_csv = P["tables_dir"] / "table_origin_registry.csv"
    sites_csv = P["processed_dir"] / "charger_sites_r1.csv"
    edges_pq = ROOT / cfg["traffic"]["edges_geojson"]
    waze_pq = P["processed_dir"] / "traffic_waze_edge_match.parquet"
    bitc_pq = P["processed_dir"] / "traffic_bitcarrier_corridor_edges.parquet"
    inputs += [utam_shp, registry_csv, sites_csv, edges_pq, waze_pq, bitc_pq]

    utam = gpd.read_file(utam_shp).to_crs(epsg)
    reg = pd.read_csv(registry_csv)
    analyzed = reg[reg["included"]]
    assert analyzed["UTAM"].is_unique
    u_an = utam.merge(analyzed[["UTAM", "freight_stratum"]], on="UTAM", how="inner")
    assert len(u_an) == len(analyzed), "UTAM analizadas sin polígono"
    u_dc = utam[utam["MUNCodigo"] == muni]
    u_not = u_dc[~u_dc["UTAM"].isin(analyzed["UTAM"])]
    dc_union = shapely.union_all(u_dc.geometry.buffer(1.0).to_numpy()).buffer(-1.0)

    sites = _site_groups(pd.read_csv(sites_csv))
    sg = gpd.GeoDataFrame(sites, geometry=gpd.points_from_xy(sites["lon"], sites["lat"]), crs=4326).to_crs(epsg)
    cent = gpd.GeoDataFrame(analyzed, geometry=gpd.points_from_xy(analyzed["lon"], analyzed["lat"]), crs=4326).to_crs(epsg)

    b_an = u_an.total_bounds
    b_s = sg.total_bounds
    extent = (min(b_an[0], b_s[0]) - MAP_MARGIN_M, min(b_an[1], b_s[1]) - MAP_MARGIN_M,
              max(b_an[2], b_s[2]) + MAP_MARGIN_M, max(b_an[3], b_s[3]) + MAP_MARGIN_M)
    frame = box(*extent)

    # Red vial: clases principales del TOML como contexto; aristas con Waze y con Bitcarrier.
    edges = gpd.read_parquet(edges_pq, columns=["u", "v", "highway", "geometry"])
    if edges.crs is None or edges.crs.to_epsg() != epsg:
        edges = edges.to_crs(epsg)
    principal = cfg["traffic"]["principal_classes"]
    lines_main = _edge_lines(edges[edges["highway"].isin(principal)], None, 8.0)
    waze_keys = pd.read_parquet(waze_pq, columns=["u", "v"])
    bitc_keys = pd.read_parquet(bitc_pq, columns=["u", "v"])
    lines_waze = _edge_lines(edges, waze_keys, 8.0)
    lines_bitc = _edge_lines(edges, bitc_keys, 8.0)

    w = extent[2] - extent[0]
    h = extent[3] - extent[1]
    panel_w = 3.1
    panel_h = panel_w * h / w
    legend_h = 1.36
    fig_h = panel_h + legend_h
    fig = plt.figure(figsize=(FULL_WIDTH_IN, fig_h))
    gap = (FULL_WIDTH_IN - 2 * panel_w) / FULL_WIDTH_IN
    bottom = legend_h / fig_h
    height = panel_h / fig_h
    axa = fig.add_axes([0.0, bottom, panel_w / FULL_WIDTH_IN, height])
    axb = fig.add_axes([panel_w / FULL_WIDTH_IN + gap, bottom, panel_w / FULL_WIDTH_IN, height])

    def frame_axes(ax):
        ax.set_xlim(extent[0], extent[2])
        ax.set_ylim(extent[1], extent[3])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)

    # Límite de Bogotá D.C. recortado al marco, como colección de líneas (geopandas no acepta trazos con
    # tupla en geometrías de varias partes).
    bnd = shapely.intersection(shapely.boundary(dc_union), frame)
    boundary_lines = [np.asarray(shapely.get_coordinates(g)) for g in shapely.get_parts(shapely.line_merge(bnd))]

    # (a) UTAM, estrato y sitios
    clip = lambda g: g.clip(frame)  # noqa: E731
    clip(u_an[u_an["freight_stratum"] == "freight"]).plot(ax=axa, facecolor=MAP_COLORS["freight"], edgecolor=MAP_COLORS["utam_edge"], lw=0.25)
    clip(u_an[u_an["freight_stratum"] != "freight"]).plot(ax=axa, facecolor=MAP_COLORS["other"], edgecolor=MAP_COLORS["utam_edge"], lw=0.25)
    if not u_not.empty:
        clip(u_not).plot(ax=axa, facecolor="white", edgecolor=MAP_COLORS["hatch_edge"], lw=0.25, hatch="....")
    axa.add_collection(LineCollection(boundary_lines, colors=MAP_COLORS["dc_boundary"], linewidths=1.0,
                                      linestyles=[BOUNDARY_LS], zorder=4))
    axa.scatter(cent.geometry.x, cent.geometry.y, s=1.6, color="black", lw=0, zorder=5)
    sg = sg.assign(_area=sg["c_s"] * SITE_AREA_PER_POINT).sort_values("_area", ascending=False)
    for grp in ["n5", "dc2025_both", "dc2025_only", "dc2026_only"]:
        st = SITE_GROUP_STYLE[grp]
        d = sg[sg["group"] == grp]
        axa.scatter(d.geometry.x, d.geometry.y, s=d["_area"], marker=st["marker"], facecolor=st["facecolor"],
                    edgecolor=st["edgecolor"], linewidths=0.7, zorder=10 if grp != "dc2025_only" else 11)
    frame_axes(axa)
    _scalebar(axa, extent, SCALEBAR_KM)
    _north_arrow(axa, extent)
    panel_letter(axa, "a")

    # (b) cobertura del tráfico medido
    axb.add_collection(LineCollection(lines_main, colors=MAP_COLORS["roads"], linewidths=0.45, zorder=1))
    axb.add_collection(LineCollection(lines_waze, colors=MAP_COLORS["waze"], linewidths=1.7, zorder=2, capstyle="round"))
    axb.add_collection(LineCollection(lines_bitc, colors=MAP_COLORS["bitcarrier"], linewidths=0.45, zorder=3))
    axb.add_collection(LineCollection(boundary_lines, colors=MAP_COLORS["dc_boundary"], linewidths=1.0,
                                      linestyles=[BOUNDARY_LS], zorder=4))
    frame_axes(axb)
    _scalebar(axb, extent, SCALEBAR_KM)
    _north_arrow(axb, extent)
    panel_letter(axb, "b")

    # Tres leyendas con título debajo de los paneles
    boundary_handle = Line2D([], [], color="black", lw=1.0, ls=BOUNDARY_LS, label="Bogotá D.C. boundary")
    leg_areas = [
        Patch(facecolor=MAP_COLORS["freight"], edgecolor=MAP_COLORS["utam_edge"], lw=0.5, label="Freight-stratum UTAM"),
        Patch(facecolor="white", edgecolor=MAP_COLORS["utam_edge"], lw=0.5, label="Other analyzed UTAM"),
        Patch(facecolor="white", edgecolor=MAP_COLORS["hatch_edge"], lw=0.5, hatch="....", label="D.C. UTAM not analyzed"),
        boundary_handle,
        Line2D([], [], color="black", marker="o", ms=2.2, lw=0, label="UTAM centroid (origin)"),
    ]
    leg_sites = []
    for grp in ["n5", "dc2025_both", "dc2025_only", "dc2026_only"]:
        st = SITE_GROUP_STYLE[grp]
        leg_sites.append(Line2D([], [], lw=0, marker=st["marker"], markerfacecolor=st["facecolor"],
                                markeredgecolor=st["edgecolor"] if st["edgecolor"] != "white" else "black",
                                markeredgewidth=0.7, ms=6, label=st["label"]))
    c_vals = sorted(int(c) for c in sg["c_s"].unique())
    for c in c_vals:
        leg_sites.append(Line2D([], [], lw=0, marker="o", markerfacecolor="#9a9a9a", markeredgecolor="black",
                                markeredgewidth=0.5, ms=np.sqrt(c * SITE_AREA_PER_POINT),
                                label=f"{c} DC charging point" + ("s" if c > 1 else "")))
    present = [c for c in cfg["traffic"]["principal_classes"] if c in set(edges["highway"].unique())]
    leg_roads = [
        Line2D([], [], color=MAP_COLORS["roads"], lw=1.2, label="Main road (" + ", ".join(present) + ")"),
        Line2D([], [], color=MAP_COLORS["waze"], lw=3.0, label="Waze hourly speed, Sep. 2025"),
        Line2D([], [], color=MAP_COLORS["bitcarrier"], lw=0.8, label="Bitcarrier daily ratio, 2022"),
        boundary_handle,
    ]
    top_y = (legend_h - 0.08) / fig_h
    common = dict(loc="upper left", frameon=False, borderaxespad=0.0, labelspacing=0.3, alignment="left")
    fig.legend(handles=leg_areas, title="(a) Areas and origins", bbox_to_anchor=(0.0, top_y),
               handlelength=1.6, **common)
    fig.legend(handles=leg_sites, title="(a) Charging sites", bbox_to_anchor=(1.72 / FULL_WIDTH_IN, top_y),
               handlelength=1.2, **common)
    fig.legend(handles=leg_roads, title="(b) Graph arcs", bbox_to_anchor=(3.72 / FULL_WIDTH_IN, top_y),
               handlelength=2.0, **common)

    save(fig, P["figures_dir"], "fig_r1_study_area", written)
    counts = sites.groupby("group").size().to_dict()
    return {"site_groups": counts, "analyzed_utam": int(len(u_an)), "not_analyzed_dc_utam_drawn": int(len(u_not)),
            "freight_utam": int((u_an["freight_stratum"] == "freight").sum()), "epsg": epsg,
            "c_s_values": [int(c) for c in c_vals]}


# ---------------------------------------------------------------------------------------------
# Figura: método
# ---------------------------------------------------------------------------------------------


def _box(ax, x0, y0, x1, y1, title, body="", fill="white", lw=0.8, ls="-", title_pt=FONT_PT + 0.5):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.05",
                                facecolor=fill, edgecolor="black", lw=lw, ls=ls, zorder=2))
    cx = (x0 + x1) / 2
    if body:
        ax.text(cx, y1 - 0.06, title, ha="center", va="top", fontsize=title_pt, fontweight="bold", zorder=3)
        ax.text(cx, y1 - 0.25, body, ha="center", va="top", fontsize=FONT_PT, zorder=3, linespacing=1.25)
    else:
        ax.text(cx, (y0 + y1) / 2, title, ha="center", va="center", fontsize=FONT_PT, zorder=3, linespacing=1.25)


def _diamond(ax, cx, cy, hw, hh, text, fill="#e6e6e6"):
    ax.add_patch(Polygon([[cx - hw, cy], [cx, cy + hh], [cx + hw, cy], [cx, cy - hh]], closed=True,
                         facecolor=fill, edgecolor="black", lw=0.8, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=FONT_PT, zorder=3, linespacing=1.2)


def _arrow(ax, p0, p1, label="", label_xy=None, ls="-", conn="arc3", ha="center", va="bottom"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, lw=0.8, color="black",
                                 linestyle=ls, connectionstyle=conn, zorder=1, shrinkA=0, shrinkB=0))
    if label:
        lx, ly = label_xy if label_xy else ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + 0.04)
        ax.text(lx, ly, label, ha=ha, va=va, fontsize=FONT_PT, zorder=3, style="italic")


def fig_method(P: dict, written: list[Path]) -> None:
    ha_ = 1.95  # alto del panel (a), en pulgadas
    hb_ = 3.82  # alto del panel (b); 0.16 in bajo cero para la caja gris de desenlaces
    gb_ = 0.16
    sep = 0.2
    tot = ha_ + hb_ + sep
    fig = plt.figure(figsize=(FULL_WIDTH_IN, tot))
    axa = fig.add_axes([0, (hb_ + sep) / tot, 1, ha_ / tot])
    axb = fig.add_axes([0, 0, 1, hb_ / tot])
    for ax, hh in ((axa, ha_), (axb, hb_)):
        ax.set_xlim(0, FULL_WIDTH_IN)
        ax.set_ylim(0, hh)
        ax.set_aspect("equal")
        ax.axis("off")

    # (a) cinco pasos
    axa.text(0.0, ha_, "(a)", ha="left", va="top", fontsize=PANEL_PT, fontweight="bold")
    axa.text(0.32, ha_ - 0.01, r"For each origin $o$, hour $h$, SoC $b$, charger network $n$, and Monte Carlo state $\omega$",
             ha="left", va="top", fontsize=FONT_PT, style="italic")
    y0, y1 = 0.74, 1.70
    ym = (y0 + y1) / 2
    _box(axa, 0.0, y0, 1.42, y1, "1  Generate",
         "Candidate set $\\mathcal{A}$: shortest\npaths from $o$ to each site\nof $n$ by distance, travel\ntime at $h$, and energy")
    _box(axa, 1.62, y0, 3.10, y1, "2  Filter",
         "Battery: $bB-E_a \\geq b_{\\min}B$\nSite open on arrival with\n≥1 working DC point\nWait: $W_s \\leq \\overline{W}$")
    _box(axa, 3.30, y0, 4.30, y1, "3  Feasible set",
         "$\\mathcal{F}$: candidates\nthat pass all\nthree checks")
    _diamond(axa, 4.82, ym, 0.36, 0.34, "$\\mathcal{F}$\nempty?")
    _box(axa, 5.34, y0, 6.5, y1, "4  Rank",
         "Select the candidate\nwith the lowest score\n$J_k(a)$ in $\\mathcal{F}$, for\neach ranking rule $k$")
    _box(axa, 4.04, 0.0, 5.60, 0.56, "5  Abstain", "Record the first check\nthat emptied $\\mathcal{F}$", fill="#e6e6e6")
    _arrow(axa, (1.42, ym), (1.62, ym))
    _arrow(axa, (3.10, ym), (3.30, ym))
    _arrow(axa, (4.30, ym), (4.46, ym))
    _arrow(axa, (5.18, ym), (5.34, ym), "no", (5.26, ym + 0.03))
    _arrow(axa, (4.82, ym - 0.34), (4.82, 0.56), "yes", (4.88, (ym - 0.34 + 0.56) / 2), ha="left", va="center")

    # (b) regímenes de información y recurso (etapa 2, src/routing_ev/stage2.py: simulate_regime)
    axb.set_ylim(-gb_, hb_ - gb_)
    axb.text(0.0, hb_ - gb_, "(b)", ha="left", va="top", fontsize=PANEL_PT, fontweight="bold")
    axb.text(0.32, hb_ - gb_ - 0.01, "Information regime: what the van knows when it filters and ranks "
             "(all regimes know the day's travel times)", ha="left", va="top", fontsize=FONT_PT, style="italic")
    ry0, ry1 = 2.62, 3.50
    reg_boxes = [
        ((0.0, 2.38), "Static (filtered / ranking only)",
         "Sites, opening hours and DC points.\nAssumes every point works and the\nexpected wait, which filters and\n"
         "ranks (filtered) or only ranks"),
        ((2.52, 4.52), "Availability",
         "Static, plus which sites have\n≥1 working DC point. The\nexpected wait filters and ranks"),
        ((4.66, 6.5), "Full (reference)",
         "Availability, plus the wait it\nwill find at each site (perfect\ninformation), which filters\nand ranks"),
    ]
    for (x0, x1), title, body in reg_boxes:
        _box(axb, x0, ry0, x1, ry1, title, body)
    A = (0.0, 1.42, 1.95, 2.00)
    B = (2.20, 1.42, 3.22, 2.00)
    dcx, dcy, dhw, dhh = 4.20, 1.71, 0.92, 0.52
    D = (5.36, 1.42, 6.5, 2.00)
    E = (5.36, 0.30, 6.5, 0.78)
    F = (3.28, 0.42, 5.12, 1.00)
    G = (0.0, -gb_, 2.42, 0.86)
    # conector común: el régimen que se corre alimenta la decisión
    ybus = 2.42
    xa = (A[0] + A[2]) / 2
    for (x0, x1), _, _ in reg_boxes:
        xm = (x0 + x1) / 2
        axb.plot([xm, xm], [ry0, ybus], color="black", lw=0.8, zorder=1)
    axb.plot([xa, (reg_boxes[-1][0][0] + reg_boxes[-1][0][1]) / 2], [ybus, ybus], color="black", lw=0.8, zorder=1)
    _arrow(axb, (xa, ybus), (xa, A[3]))
    _box(axb, *A, "Filter and rank from the\ncurrent position with the\nregime's information")
    _box(axb, *B, "Travel to the\nselected site")
    _diamond(axb, dcx, dcy, dhw, dhh, "Open, ≥1 working\nDC point and realized\nwait ≤ $\\overline{W}$?")
    _box(axb, *D, "Join the queue;\nthe realized\nwait counts")
    _box(axb, *E, "Start\ncharging", fill="#e6e6e6")
    _box(axb, *F, "Failed arrival: go on to\nthe next site; this one is\nnot visited again")
    axb.add_patch(FancyBboxPatch((G[0], G[1]), G[2] - G[0], G[3] - G[1], boxstyle="round,pad=0,rounding_size=0.05",
                                 facecolor="#e6e6e6", edgecolor="black", lw=0.8, zorder=2))
    axb.text(G[0] + 0.1, G[3] - 0.06, "Does not charge", ha="left", va="top", fontsize=FONT_PT + 0.5,
             fontweight="bold", zorder=3)
    axb.text(G[0] + 0.1, G[3] - 0.25,
             "Abstain: $\\mathcal{F}$ empty at the origin\nUnserved detour (no usable site\n    reachable above the reserve)\n"
             "No option: no site feasible to the regime\nSearch exhausted: third failed arrival",
             ha="left", va="top", fontsize=FONT_PT, zorder=3, linespacing=1.25)
    ym = (A[1] + A[3]) / 2
    _arrow(axb, (A[2], ym), (B[0], ym))
    _arrow(axb, (B[2], ym), (dcx - dhw, dcy))
    _arrow(axb, (dcx + dhw, dcy), (D[0], dcy), "yes", ((dcx + dhw + D[0]) / 2, dcy + 0.03))
    _arrow(axb, ((D[0] + D[2]) / 2, D[1]), ((E[0] + E[2]) / 2, E[3]))
    _arrow(axb, (dcx, dcy - dhh), (dcx, F[3]), "no", (dcx + 0.06, (dcy - dhh + F[3]) / 2), ha="left", va="center")
    # sin opción conocida desde la posición actual: abstención en el origen; desvío no atendido o sin opción en el recurso
    _arrow(axb, (0.45, A[1]), (0.45, G[3]), "$\\mathcal{F}$ empty", (0.52, (A[1] + G[3]) / 2), ha="left", va="center")
    # vuelta al filtro con menos de tres llegadas fallidas; búsqueda agotada en la tercera
    yr = 0.95
    xr = 1.62
    axb.plot([F[0], xr], [yr, yr], color="black", lw=0.8, zorder=1)
    _arrow(axb, (xr, yr), (xr, A[1]))
    axb.text((xr + F[0]) / 2 + 0.05, yr + 0.04, "fewer than three\nfailed arrivals", ha="center", va="bottom",
             fontsize=FONT_PT, style="italic", zorder=3)
    _arrow(axb, (F[0], 0.56), (G[2], 0.56), "third failed\narrival", ((F[0] + G[2]) / 2, 0.50), va="top")

    save(fig, P["figures_dir"], "fig_r1_method", written)


# ---------------------------------------------------------------------------------------------
# Figura: RQ1
# ---------------------------------------------------------------------------------------------


def _soc_axis(ax, levels: list[float], reserve: float) -> None:
    """Eje de SoC con espaciado proporcional al logaritmo de la carga sobre la reserva."""
    ax.set_xscale("function", functions=(lambda x: np.log(np.maximum(x - reserve, 1e-9)),
                                         lambda y: np.exp(y) + reserve))
    lo = reserve + (min(levels) - reserve) * 0.8
    hi = reserve + (max(levels) - reserve) * 1.2
    ax.set_xlim(lo, hi)
    ax.set_xticks(levels)
    ax.set_xticklabels([f"{100 * s:.0f}" for s in levels])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def fig_rq1(cfg: dict, P: dict, inputs: list[Path], written: list[Path]) -> dict:
    x = cfg["experiment"]
    prob_csv = P["tables_dir"] / "table_rq1_empty_probability.csv"
    cause_csv = P["tables_dir"] / "table_rq1_empty_causes.csv"
    inputs += [prob_csv, cause_csv]
    p = pd.read_csv(prob_csv, dtype={"hour": str, "soc": str, "stratum": str})
    c = pd.read_csv(cause_csv, dtype={"soc": str})
    networks = x["networks"]
    levels = [float(s) for s in x["soc_levels"]]
    reserve = float(x["soc_reserve"])
    q_base, rho_base = float(x["q_base"]), float(x["rho_base"])
    rhos = [float(r) for r in x["rho_levels"]]
    causes = list(x["empty_cause_order"])
    assert causes == list(CAUSE_LABEL), "orden de causas distinto del previsto"

    pp = p[(p["hour"] == "todas") & (p["stratum"] == "todos") & (p["soc"] != "todos")].copy()
    pp["soc_f"] = pp["soc"].astype(float)

    fig_h = 5.9
    fig = plt.figure(figsize=(FULL_WIDTH_IN, fig_h))
    gs = fig.add_gridspec(1, 3, wspace=0.12, left=0.115, right=0.99, top=0.93, bottom=0.645)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    used = {}
    for i, (ax, rho) in enumerate(zip(axes, rhos)):
        sel = pp[np.isclose(pp["q"], q_base) & np.isclose(pp["rho"], rho)]
        lv = sorted(sel["level"].unique())
        assert len(lv) == 1, f"nivel ambiguo para q={q_base}, rho={rho}: {lv}"
        used[f"rho={rho}"] = int(lv[0])
        for net in networks:
            d = sel[sel["network"] == net].sort_values("soc_f")
            assert len(d) == len(levels)
            st = NETWORK_STYLE[net]
            ax.fill_between(d["soc_f"], 100 * d["ci_lo"], 100 * d["ci_hi"], color=st["color"], alpha=0.22, lw=0)
            ax.plot(d["soc_f"], 100 * d["p_empty"], color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.6,
                    mfc=st["color"] if net != "DC2025" else "white", mew=0.8, label=NETWORK_LABEL[net])
        _soc_axis(ax, levels, reserve)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="#e3e3e3", lw=0.5)
        ax.set_axisbelow(True)
        if i == 0:
            ax.set_ylabel("Empty feasible set\n(% of decisions)")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("SoC at decision (%)")
        letter = "abc"[i]
        tag = f"$\\rho$ = {rho:g}" + (" (base)" if np.isclose(rho, rho_base) else "")
        ax.text(0.97, 0.97, f"({letter}) {tag}", transform=ax.transAxes, ha="right", va="top",
                fontsize=PANEL_PT, fontweight="bold")
    handles = [Line2D([], [], color=NETWORK_STYLE[n]["color"], ls=NETWORK_STYLE[n]["ls"], marker=NETWORK_STYLE[n]["marker"],
                      ms=4, mfc=NETWORK_STYLE[n]["color"] if n != "DC2025" else "white", mew=0.8, label=NETWORK_LABEL[n])
               for n in networks]
    handles.append(Patch(facecolor="#9a9a9a", alpha=0.45, lw=0, label="95% CI"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.53, 1.0),
               handlelength=2.6, columnspacing=1.6)

    # (d) causa del vacío, nivel base
    cb = c[np.isclose(c["q"], q_base) & np.isclose(c["rho"], rho_base) & (c["soc"] != "todos")].copy()
    cb["soc_f"] = cb["soc"].astype(float)
    # Los niveles de SoC desde el primero en que ni la batería ni el horario vacían ningún conjunto, en
    # ninguna red, se agrupan en una barra: desde ahí solo el estado de los sitios vacía el conjunto.
    no_bh = cb.groupby("soc_f").apply(lambda g: bool((g["n_battery"] == 0).all() and (g["n_closed"] == 0).all()),
                                      include_groups=False)
    pool_from = None
    for s in levels:
        if all(no_bh.get(t, False) for t in levels if t >= s):
            pool_from = s
            break
    groups = [([s], f"{100 * s:.0f}%") for s in levels if pool_from is None or s < pool_from]
    if pool_from is not None:
        groups.append(([s for s in levels if s >= pool_from], f"{100 * pool_from:.0f}–{100 * max(levels):.0f}%"))
    axd = fig.add_axes([0.115, 0.16, 0.765, 0.345])
    ylabels, ypos, y = [], [], 0.0
    group_centers = []
    for net in networks:
        start = y
        for socs, lab in groups:
            d = cb[(cb["network"] == net) & cb["soc_f"].isin(socs)]
            n_empty = d["empty"].sum()
            left = 0.0
            if n_empty > 0:
                for cause in causes:
                    share = 100 * d[f"n_{cause}"].sum() / n_empty
                    st = CAUSE_STYLE[cause]
                    axd.barh(y, share, left=left, height=0.78, color=st["color"], hatch=st["hatch"],
                             edgecolor="black", lw=0.4)
                    left += share
                assert abs(left - 100) < 1e-6
            txt = f"n = {int(n_empty):,}" if n_empty > 0 else "no empty sets"
            axd.text(101.5, y, txt, ha="left", va="center", fontsize=FONT_PT)
            ylabels.append(lab)
            ypos.append(y)
            y += 1.0
        group_centers.append(((start + y - 1.0) / 2, NETWORK_LABEL[net]))
        y += 0.6
    axd.set_yticks(ypos)
    axd.set_yticklabels(ylabels)
    axd.invert_yaxis()
    axd.set_xlim(0, 100)
    axd.set_ylim(y - 0.6 - 0.5, -0.5)
    axd.set_xlabel("Cause of the empty feasible set (% of the empty sets in each bar)")
    axd.spines["right"].set_visible(False)
    axd.spines["top"].set_visible(False)
    blend = matplotlib.transforms.blended_transform_factory(axd.transAxes, axd.transData)
    for yc, lab in group_centers:
        axd.text(-0.115, yc, lab, transform=blend, ha="center", va="center", fontsize=LABEL_PT, fontweight="bold",
                 rotation=90)
    axd.text(-0.012, -0.95, "SoC", transform=blend, ha="right", va="center", fontsize=FONT_PT)
    axd.text(0.0, 1.02, f"(d) Base scenario, $q$ = {q_base:g}, $\\rho$ = {rho_base:g}", transform=axd.transAxes,
             ha="left", va="bottom", fontsize=PANEL_PT, fontweight="bold")
    ch = [Patch(facecolor=CAUSE_STYLE[k]["color"], hatch=CAUSE_STYLE[k]["hatch"], edgecolor="black", lw=0.4,
                label=CAUSE_LABEL[k].format(w=float(x["wait_max_min"]))) for k in causes]
    axd.legend(handles=ch, loc="upper left", bbox_to_anchor=(-0.135, -0.2), ncol=3, frameon=False,
               handlelength=1.8, handleheight=1.1, columnspacing=1.2, borderaxespad=0.0)
    save(fig, P["figures_dir"], "fig_r1_rq1_empty_set", written)
    return {"levels_by_rho": used, "cause_soc_groups": [g[1] for g in groups],
            "cause_pool_from_soc": pool_from}


# ---------------------------------------------------------------------------------------------
# Figura: RQ2
# ---------------------------------------------------------------------------------------------


def fig_rq2(cfg: dict, P: dict, inputs: list[Path], written: list[Path]) -> dict:
    x = cfg["experiment"]
    met_csv = P["tables_dir"] / "table_rq2_rule_metrics.csv"
    fr_csv = P["tables_dir"] / "table_rq2_time_energy_frontier.csv"
    npz = P["processed_dir"] / "experiment_S5_state_sums.npz"
    meta_json = P["processed_dir"] / "experiment_S5_meta.json"
    inputs += [met_csv, fr_csv, npz, meta_json]
    met = pd.read_csv(met_csv, dtype={"soc": str})
    fr = pd.read_csv(fr_csv, dtype={"hour": str})
    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    hist_t = np.load(npz)["hist_t"]
    tb = float(meta["regret_bins"]["time_bin_min"])
    nets_meta = meta["dims"]["network"]
    rules_meta = meta["rules"]
    networks = x["networks"]

    m = met[met["soc"] == "todos"].set_index(["network", "rule"])
    f = fr[fr["hour"] == "todas"].set_index(["network", "rule"])
    # Coherencia entre la frontera y las métricas (mismas medias)
    for key in f.index:
        assert np.isclose(f.loc[key, "mean_TW_min"], m.loc[key, "TW"]) and np.isclose(f.loc[key, "mean_E_kwh"], m.loc[key, "E"])

    fig = plt.figure(figsize=(FULL_WIDTH_IN, 5.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], hspace=0.42, wspace=0.16,
                          left=0.125, right=0.985, top=0.875, bottom=0.085)
    top = [fig.add_subplot(gs[0, i]) for i in range(3)]
    bot = [fig.add_subplot(gs[1, i]) for i in range(3)]
    xmax_t = max(m["regTW_ci_hi"].max(), 1.0)
    ymax_e = m["regE_ci_hi"].max()
    out = {}
    for i, net in enumerate(networks):
        ax = top[i]
        on = [r for r in RULE_ORDER if bool(f.loc[(net, r), "on_frontier"])]
        fx = sorted([(m.loc[(net, r), "regTW"], m.loc[(net, r), "regE"]) for r in on])
        ax.plot([a for a, _ in fx], [b for _, b in fx], color="#7f7f7f", lw=0.8, zorder=1)
        for r in RULE_ORDER:
            row = m.loc[(net, r)]
            st = RULE_STYLE[r]
            dominated = not bool(f.loc[(net, r), "on_frontier"])
            ax.errorbar(row["regTW"], row["regE"],
                        xerr=[[row["regTW"] - row["regTW_ci_lo"]], [row["regTW_ci_hi"] - row["regTW"]]],
                        yerr=[[row["regE"] - row["regE_ci_lo"]], [row["regE_ci_hi"] - row["regE"]]],
                        fmt=st["marker"], ms=5.2, color=st["color"], mfc="white" if dominated else st["color"],
                        mec=st["color"] if r != "min_tw" else "black", mew=1.0, elinewidth=0.8, capsize=1.5, zorder=3)
        ax.set_xscale("symlog", linthresh=0.01, linscale=0.6)
        ax.set_xlim(-0.004, 10 ** np.ceil(np.log10(xmax_t)))
        ax.set_xticks([0, 0.01, 0.1, 1, 10])
        ax.set_xticklabels(["0", "0.01", "0.1", "1", "10"])
        ax.set_ylim(-0.012, ymax_e * 1.12)
        ax.grid(color="#e8e8e8", lw=0.5)
        ax.set_axisbelow(True)
        if i == 0:
            ax.set_ylabel("Extra energy over\nenergy-feasible (kWh)")
        else:
            ax.set_yticklabels([])
        ref_tw = m.loc[(net, "min_tw"), "TW"]
        ref_e = m.loc[(net, "energy"), "E"]
        ax.text(0.97, 0.97, f"({'abc'[i]}) {NETWORK_LABEL[net]}", transform=ax.transAxes, ha="right", va="top",
                fontsize=PANEL_PT, fontweight="bold")
        ax.text(0.04, 0.04, f"Axis zeros: {ref_tw:.1f} min\nand {ref_e:.2f} kWh", transform=ax.transAxes, ha="left",
                va="bottom", fontsize=FONT_PT)
        out[net] = {"frontier_rules": on}

        # distribución del regret de T+W (histogramas de 15, nivel base, todas las horas y SoC)
        axb = bot[i]
        ni = nets_meta.index(net)
        total_ref = None
        ymin = 1.0
        for r in RULE_ORDER:
            if r == "min_tw":
                continue
            h = hist_t[ni, :, rules_meta.index(r)].sum(0)
            total = h.sum()
            assert np.isclose(total, m.loc[(net, r), "decisions_nonempty"]), "histograma y tabla no cuadran"
            total_ref = total if total_ref is None else total_ref
            assert total == total_ref, "las reglas de una red deben tener el mismo denominador"
            surv = h[::-1].cumsum()[::-1] / total  # P(regret >= k * tb)
            k = np.arange(1, len(h))
            s = surv[1:]
            keep = s > 0
            xs, ys = k[keep] * tb, 100 * s[keep]
            ymin = min(ymin, ys.min())
            st = RULE_STYLE[r]
            mk = np.unique(np.searchsorted(xs, np.array([0.01, 0.1, 1.0, 10.0])).clip(0, len(xs) - 1))
            axb.step(xs, ys, where="post", color=st["color"], ls=st["ls"], lw=1.1)
            axb.plot(xs[mk], ys[mk], lw=0, marker=st["marker"], ms=3.8, color=st["color"],
                     mfc=st["color"], mec=st["color"])
        axb.set_xscale("log")
        axb.set_yscale("log")
        axb.set_xlim(0.7 * tb, 100)
        axb.set_ylim(10 ** np.floor(np.log10(ymin)), 100)
        axb.grid(color="#e8e8e8", lw=0.5, which="major")
        axb.set_axisbelow(True)
        axb.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        axb.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: np.format_float_positional(v, trim="-")))
        if i == 0:
            axb.set_ylabel("Decisions with regret $\\geq x$\n(% of nonempty feasible sets)")
        else:
            axb.set_yticklabels([])
        axb.text(0.04, 0.04, f"({'def'[i]}) {NETWORK_LABEL[net]}", transform=axb.transAxes, ha="left", va="bottom",
                 fontsize=PANEL_PT, fontweight="bold")
        out[net]["nonempty_decisions"] = int(total_ref)
    fig.text(0.54, 0.505, "Extra T+W over min(T+W)-feasible (min)", ha="center", va="top", fontsize=LABEL_PT)
    fig.text(0.54, 0.012, "Regret of T+W over min(T+W)-feasible, $x$ (min)", ha="center", va="bottom", fontsize=LABEL_PT)
    # misma escala vertical en los paneles de abajo
    lo = min(a.get_ylim()[0] for a in bot)
    for a in bot:
        a.set_ylim(lo, 100)

    handles = []
    for r in RULE_ORDER:
        st = RULE_STYLE[r]
        handles.append(Line2D([], [], color=st["color"], ls=st["ls"], marker=st["marker"], ms=5, mfc=st["color"],
                              mec=st["color"] if r != "min_tw" else "black", lw=1.1, label=RULE_LABEL[r]))
    handles.append(Line2D([], [], color="#7f7f7f", lw=0.8, label="Time-energy frontier"))
    handles.append(Line2D([], [], color="black", marker="o", ms=5, mfc="white", lw=0, label="Dominated rule (open marker)"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.54, 1.0),
               handlelength=2.6, columnspacing=1.2)
    save(fig, P["figures_dir"], "fig_r1_rq2_ranking", written)
    return out


# ---------------------------------------------------------------------------------------------
# Figura: RQ1 por UTAM (D22)
# ---------------------------------------------------------------------------------------------


def fig_empty_by_utam(cfg: dict, P: dict, inputs: list[Path], written: list[Path]) -> dict:
    """Coropletas de P(conjunto vacío) por UTAM de origen con el SoC del mapa, un panel por red.

    Fuente: GeoJSON de 20 (nivel base, demanda fija, información completa, horas juntas). Mismas clases y
    misma escala de color en todos los paneles; sitios de cada red encima con la forma de la Fig. 2.
    """
    epsg = int(cfg["project"]["map_epsg"])
    muni = cfg["origins"]["municipality_code"]
    networks = cfg["experiment"]["networks"]
    assert any(np.isclose(MAP_SOC, float(s)) for s in cfg["experiment"]["soc_levels"]), "SoC del mapa fuera de la rejilla"
    tag = f"soc{MAP_SOC:.2f}".replace(".", "")
    geo_path = P["tables_dir"] / "table_d22_empty_by_utam.geojson"
    sites_csv = P["processed_dir"] / "charger_sites_r1.csv"
    utam_dir = ROOT / cfg["local_inputs"]["utam_shapefile_dir"]
    utam_shp = next(utam_dir.glob("*.shp"))
    inputs += [geo_path, sites_csv, utam_shp]

    geo = gpd.read_file(geo_path).to_crs(epsg)
    cols = {n: f"p_empty_pct_{n}_{tag}" for n in networks}
    missing = [c for c in cols.values() if c not in geo.columns]
    assert not missing, f"columnas ausentes en el GeoJSON: {missing}"
    utam = gpd.read_file(utam_shp).to_crs(epsg)
    u_dc = utam[utam["MUNCodigo"] == muni]
    reg = pd.read_csv(P["tables_dir"] / "table_origin_registry.csv")
    analyzed = set(reg.loc[reg["included"], "UTAM"])
    assert len(analyzed) == len(geo), "el GeoJSON no tiene una fila por UTAM analizada"
    u_not = u_dc[~u_dc["UTAM"].isin(analyzed)]
    dc_union = shapely.union_all(u_dc.geometry.buffer(1.0).to_numpy()).buffer(-1.0)

    raw_sites = pd.read_csv(sites_csv)
    groups = _site_groups(raw_sites)
    sg = gpd.GeoDataFrame(groups, geometry=gpd.points_from_xy(groups["lon"], groups["lat"]), crs=4326).to_crs(epsg)

    b_an = geo.total_bounds
    b_s = sg.total_bounds
    extent = (min(b_an[0], b_s[0]) - MAP_MARGIN_M, min(b_an[1], b_s[1]) - MAP_MARGIN_M,
              max(b_an[2], b_s[2]) + MAP_MARGIN_M, max(b_an[3], b_s[3]) + MAP_MARGIN_M)
    frame = box(*extent)
    bnd = shapely.intersection(shapely.boundary(dc_union), frame)
    boundary_lines = [np.asarray(shapely.get_coordinates(g)) for g in shapely.get_parts(shapely.line_merge(bnd))]

    # Clases: 0 exacto en blanco; las demás con cividis invertida (más oscuro = más vacíos), legible en gris.
    edges = EMPTY_CLASS_EDGES
    cmap = matplotlib.colormaps["cividis_r"]
    class_colors = ["#ffffff"] + [matplotlib.colors.to_hex(cmap(v)) for v in np.linspace(0.12, 1.0, len(edges) - 1)]
    class_labels = ["0"] + [(">" if i == 0 else "") + f"{edges[i]:g} to " + ("<" if i + 1 < len(edges) - 1 else "")
                            + f"{edges[i + 1]:g}" for i in range(len(edges) - 1)]

    def classify(v: np.ndarray) -> np.ndarray:
        k = np.searchsorted(np.asarray(edges[1:-1], dtype=float), v, side="right") + 1  # 1..len-1 para v > 0
        return np.where(v <= 0.0, 0, k)

    w = extent[2] - extent[0]
    h = extent[3] - extent[1]
    gap = 0.07
    panel_w = (FULL_WIDTH_IN - 2 * gap) / 3
    panel_h = panel_w * h / w
    legend_h = 1.30
    title_h = 0.24
    fig_h = panel_h + legend_h + title_h
    fig = plt.figure(figsize=(FULL_WIDTH_IN, fig_h))
    counts = {}
    for i, net in enumerate(networks):
        ax = fig.add_axes([i * (panel_w + gap) / FULL_WIDTH_IN, legend_h / fig_h, panel_w / FULL_WIDTH_IN, panel_h / fig_h])
        v = geo[cols[net]].to_numpy(dtype=float)
        assert np.all((v >= 0) & (v <= 100)), "probabilidad fuera de [0, 100]"
        cls = classify(v)
        counts[net] = {class_labels[k]: int((cls == k).sum()) for k in range(len(class_colors))}
        g = geo.assign(_c=[class_colors[k] for k in cls]).clip(frame)
        g.plot(ax=ax, color=g["_c"], edgecolor="#9a9a9a", lw=0.2)
        if not u_not.empty:
            u_not.clip(frame).plot(ax=ax, facecolor="white", edgecolor=MAP_COLORS["hatch_edge"], lw=0.25, hatch="....")
        ax.add_collection(LineCollection(boundary_lines, colors=MAP_COLORS["dc_boundary"], linewidths=0.9,
                                         linestyles=[BOUNDARY_LS], zorder=4))
        in_net = sg[sg["networks"].str.split(",").apply(lambda s, n=net: n in s)]
        n_sites = int(raw_sites[(raw_sites["network"] == net) & raw_sites["included"]].shape[0])
        for grp in ["n5", "dc2025_both", "dc2025_only", "dc2026_only"]:
            st = SITE_GROUP_STYLE[grp]
            d = in_net[in_net["group"] == grp]
            if d.empty:
                continue
            ax.scatter(d.geometry.x, d.geometry.y, s=UTAM_MAP_SITE_AREA, marker=st["marker"], facecolor=st["facecolor"],
                       edgecolor="white" if st["edgecolor"] == "white" else st["edgecolor"], linewidths=0.8, zorder=10)
            if grp == "dc2025_only":  # borde blanco exterior para que el cuadrado hueco se vea sobre clases oscuras
                ax.scatter(d.geometry.x, d.geometry.y, s=UTAM_MAP_SITE_AREA * 1.9, marker="s", facecolor="none",
                           edgecolor="white", linewidths=0.6, zorder=9)
        ax.set_xlim(extent[0], extent[2])
        ax.set_ylim(extent[1], extent[3])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
        ax.text(0.0, 1.0 + 0.05 / panel_h, f"({'abc'[i]}) {NETWORK_LABEL[net]}, {n_sites} sites", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=PANEL_PT, fontweight="bold")
        if i == 0:
            _scalebar(ax, extent, SCALEBAR_KM)
            _north_arrow(ax, extent)
        assert len(in_net) <= n_sites  # Unicentro 1 y 2 comparten ubicación: un marcador

    cls_handles = [Patch(facecolor=c, edgecolor="#7f7f7f", lw=0.5, label=l) for c, l in zip(class_colors, class_labels)]
    leg_other = []
    for grp in ["n5", "dc2025_both", "dc2025_only", "dc2026_only"]:
        st = SITE_GROUP_STYLE[grp]
        leg_other.append(Line2D([], [], lw=0, marker=st["marker"], markerfacecolor=st["facecolor"],
                                markeredgecolor=st["edgecolor"] if st["edgecolor"] != "white" else "black",
                                markeredgewidth=0.7, ms=5.5, label=st["label"]))
    leg_other += [Patch(facecolor="white", edgecolor=MAP_COLORS["hatch_edge"], lw=0.5, hatch="....", label="D.C. UTAM not analyzed"),
                  Line2D([], [], color="black", lw=0.9, ls=BOUNDARY_LS, label="Bogotá D.C. boundary")]
    top_y = (legend_h - 0.10) / fig_h
    common = dict(loc="upper left", frameon=False, borderaxespad=0.0, labelspacing=0.3, alignment="left")
    fig.legend(handles=cls_handles, title=f"Empty feasible set at {100 * MAP_SOC:.0f}% SoC (% of decisions)",
               bbox_to_anchor=(0.0, top_y), ncol=2, handlelength=1.6, columnspacing=1.2, **common)
    fig.legend(handles=leg_other, title="Charging sites and areas", bbox_to_anchor=(3.42 / FULL_WIDTH_IN, top_y), ncol=1,
               handlelength=1.6, **common)
    save(fig, P["figures_dir"], "fig_r1_empty_by_utam", written)
    return {"soc": MAP_SOC, "class_edges_pct": list(edges), "utam_per_class": counts}


# ---------------------------------------------------------------------------------------------
# Figura: RQ3, valor de la información sobre los cargadores
# ---------------------------------------------------------------------------------------------


def fig_rq3(cfg: dict, P: dict, inputs: list[Path], written: list[Path]) -> dict:
    x = cfg["experiment"]
    s2 = cfg["stage2"]
    reg_csv = P["tables_dir"] / "table_rq3_regimes.csv"
    dif_csv = P["tables_dir"] / "table_rq3_regime_differences.csv"
    inputs += [reg_csv, dif_csv]
    r = pd.read_csv(reg_csv, dtype={"soc": str})
    d = pd.read_csv(dif_csv, dtype={"soc": str})
    networks = x["networks"]
    q_base, rho_base = float(x["q_base"]), float(x["rho_base"])
    rule = s2["rq3_rules"][0]  # min(T+W), la regla base de RQ3
    demands = list(s2["demand_models"])
    assert demands == DEMAND_ORDER, f"demandas no previstas: {demands}"
    for reg in REGIME_ORDER:
        assert reg in s2["regimes"], f"régimen ausente del TOML: {reg}"
    ref = "complete"
    pairs = [list(p) for p in s2["regime_comparisons"]]
    for reg in REGIME_ORDER:
        if reg != ref:
            assert [reg, ref] in pairs, f"comparación ausente: {reg} - {ref}"

    def base(df):
        return df[np.isclose(df["q"], q_base) & np.isclose(df["rho"], rho_base) & (df["soc"] == "todos") & (df["rule"] == rule)]

    rb = base(r)
    db = base(d)
    assert rb["level"].nunique() == 1 and db["level"].nunique() == 1, "nivel base ambiguo"

    def get_r(dem, net, reg, metric):
        row = rb[(rb["demand"] == dem) & (rb["network"] == net) & (rb["regime"] == reg) & (rb["metric"] == metric)]
        assert len(row) == 1, (dem, net, reg, metric, len(row))
        row = row.iloc[0]
        return float(row["value"]), float(row["ci_lo"]), float(row["ci_hi"]), float(row["decisions"])

    def get_d(dem, net, reg):
        row = db[(db["demand"] == dem) & (db["network"] == net) & (db["regime_a"] == reg) & (db["regime_b"] == ref)
                 & (db["metric"] == "time_to_charge_min_a_minus_b_common")]
        assert len(row) == 1, (dem, net, reg, len(row))
        row = row.iloc[0]
        return float(row["value"]), float(row["ci_lo"]), float(row["ci_hi"])

    # Mismo denominador en (a), (c) y (d): todas las decisiones de la celda, iguales entre regímenes y redes.
    dens = {get_r(dem, net, reg, "charged_pct")[3] for dem in demands for net in networks for reg in REGIME_ORDER}
    assert len(dens) == 1, f"denominadores distintos entre regímenes o redes: {dens}"

    fig = plt.figure(figsize=(FULL_WIDTH_IN, 5.2))
    gs = fig.add_gridspec(2, 2, hspace=0.26, wspace=0.30, left=0.105, right=0.99, top=0.885, bottom=0.055)
    axes = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]
    panels = [
        ("a", "charged_pct", "Decisions that start charging\n(% of all decisions)"),
        ("b", "time_common", "Extra time to start charging\nover full information (min)"),
        ("c", "failed_arrivals_per_1000", "Failed arrivals\nper 1,000 decisions"),
        ("d", "stranded_per_1000", "Unserved detours\nper 1,000 decisions"),
    ]
    reg_off = dict(zip(REGIME_ORDER, np.linspace(-0.33, 0.33, len(REGIME_ORDER))))
    dem_off = {"fixed": -0.045, "adaptive": 0.045}
    out = {}
    for ax, (letter, metric, ylab) in zip(axes, panels):
        ymax = 0.0
        for gi, net in enumerate(networks):
            for reg in REGIME_ORDER:
                if metric == "time_common" and reg == ref:
                    continue
                st = REGIME_STYLE[reg]
                for dem in demands:
                    if metric == "time_common":
                        v, lo, hi = get_d(dem, net, reg)
                    else:
                        v, lo, hi, _ = get_r(dem, net, reg, metric)
                    xx = gi + reg_off[reg] + dem_off[dem]
                    ax.errorbar(xx, v, yerr=[[v - lo], [hi - v]], fmt=st["marker"], ms=4.2, color=st["color"],
                                mfc=st["color"] if dem == "fixed" else "white", mec=st["color"], mew=0.9,
                                elinewidth=0.8, capsize=1.2, zorder=3)
                    ymax = max(ymax, hi)
                    out.setdefault(metric, {}).setdefault(net, {}).setdefault(reg, {})[dem] = round(v, 3)
        ax.set_xlim(-0.5, len(networks) - 0.5)
        ax.set_xticks(range(len(networks)))
        ax.set_xticklabels([NETWORK_LABEL[n] for n in networks], fontsize=LABEL_PT)
        ax.tick_params(axis="x", length=0)
        for b in np.arange(0.5, len(networks) - 0.5, 1.0):
            ax.axvline(b, color="#cfcfcf", lw=0.6, zorder=0)
        ax.grid(axis="y", color="#e8e8e8", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_ylabel(ylab)
        if metric == "charged_pct":
            ax.set_ylim(0, 100)
        elif metric == "time_common":
            ax.set_ylim(0, ymax * 1.25)
        else:  # los ceros del régimen completo quedan visibles sobre el eje
            ax.set_ylim(-0.025 * ymax * 1.12, ymax * 1.12)
        ax.text(0.015, 0.975, f"({letter})", transform=ax.transAxes, ha="left", va="top", fontsize=PANEL_PT,
                fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.9))
        if metric == "time_common":
            ax.axhline(0.0, color=REGIME_STYLE[ref]["color"], lw=1.0, zorder=2)
            ax.text(0.98, 0.03, "Full information = 0", transform=ax.transAxes, ha="right", va="bottom", fontsize=FONT_PT,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
            ax.text(0.105, 0.968, "Paired, over decisions that\ncharge under both regimes", transform=ax.transAxes,
                    ha="left", va="top", fontsize=FONT_PT, style="italic")
    # Leyenda común arriba
    handles = [Line2D([], [], lw=0, marker=REGIME_STYLE[g]["marker"], color=REGIME_STYLE[g]["color"], ms=5,
                      mfc=REGIME_STYLE[g]["color"], mec=REGIME_STYLE[g]["color"], label=REGIME_LABEL[g]) for g in REGIME_ORDER]
    handles += [
        Line2D([], [], lw=0, marker="o", color="#4d4d4d", ms=5, mfc="#4d4d4d", label="Fixed demand (filled)"),
        Line2D([], [], lw=0, marker="o", color="#4d4d4d", ms=5, mfc="white", label="Adaptive demand (open)"),
        matplotlib.container.ErrorbarContainer(
            (Line2D([], [], lw=0), None, [LineCollection([], color="#4d4d4d", lw=0.8)]), has_yerr=True, label="95% CI"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.53, 1.0),
               handlelength=1.4, columnspacing=1.6)
    save(fig, P["figures_dir"], "fig_r1_rq3_information", written)
    return {"rule": rule, "q": q_base, "rho": rho_base, "decisions_per_cell": int(dens.pop()), "values": out}


def main() -> None:
    started = datetime.now(timezone.utc)
    cfg = load_config()
    P = r1_paths(cfg)
    P["figures_dir"].mkdir(parents=True, exist_ok=True)
    set_style()
    inputs: list[Path] = []
    written: list[Path] = []
    info = {}
    info["study_area"] = fig_study_area(cfg, P, inputs, written)
    fig_method(P, written)
    info["rq1"] = fig_rq1(cfg, P, inputs, written)
    info["empty_by_utam"] = fig_empty_by_utam(cfg, P, inputs, written)
    info["rq2"] = fig_rq2(cfg, P, inputs, written)
    info["rq3"] = fig_rq3(cfg, P, inputs, written)
    write_manifest(P["logs_dir"] / "build_r1_figures_manifest.json", script="scripts/22_build_r1_figures.py",
                   task="Figuras R1: área de estudio, método, RQ1, mapa por UTAM, RQ2 y RQ3", started=started,
                   inputs=sorted(set(inputs)), outputs=written, extra={"figures": info, "figure_sizes": FIG_SIZES, "png_dpi": PNG_DPI,
                                                                        "matplotlib": matplotlib.__version__})
    for path in written:
        print(path.relative_to(ROOT))
    print(json.dumps(info, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
