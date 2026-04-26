from __future__ import annotations

from pathlib import Path
import json
import sys
import textwrap
import urllib.request

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
from shapely import affinity
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402


INK = "#20323c"
MUTED = "#66747b"
GRID = "#d8dee3"
PAPER = "#ffffff"
BACKGROUND = "#f7f9fa"

CB_COLORBLIND_SAFE = [
    "#332288",
    "#117733",
    "#88CCEE",
    "#CC6677",
    "#44AA99",
    "#882255",
    "#999933",
    "#AA4499",
]

BLUE = "#24536a"
STEEL = "#566673"
ORANGE = "#b8782b"
GREEN = "#3f7f6f"
RED = "#a64a3d"
PURPLE = "#8063a8"
SKY = "#6fa8c5"
CORAL = ORANGE
SAND = "#f3ead8"
YELLOW = "#d6a21f"
PALE_STEEL = "#aeb9c1"
DARK_STEEL = "#34434e"
PM25_URL = (
    "https://mapas.ambientebogota.gov.co/server/rest/services/"
    "Calidad_aire/PM25_Promedio_Anual_2024/MapServer/0/query?"
    "where=1%3D1&outFields=*&returnGeometry=true&f=geojson"
)
ECONOMIC_FACTORS = {
    "diesel_price_cop_per_gal": 9065.0,
    "electricity_price_cop_per_kwh": 882.2969,
    "diesel_l_per_km": 0.12,
    "gal_to_l": 3.78541,
    "colombia_grid_kgco2e_per_kwh": 0.220,
    "diesel_kgco2_per_gal": 10.133,
}

CHARGER_COLORS = {
    "C1": BLUE,
    "C2": ORANGE,
    "C3": GREEN,
    "C4": PURPLE,
    "C5": RED,
}

CHARGER_ALIAS: dict[str, str] = {}


def _charger_alias(name: object) -> str:
    text = str(name)
    if text.startswith("C") and text[1:].isdigit():
        return text
    if text not in CHARGER_ALIAS:
        CHARGER_ALIAS[text] = f"C{len(CHARGER_ALIAS) + 1}"
    return CHARGER_ALIAS[text]


def _charger_color(name: object) -> str:
    return CHARGER_COLORS.get(_charger_alias(name), INK)


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.4,
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.titlesize": 8.2,
            "axes.titleweight": "semibold",
            "axes.labelsize": 7.2,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.6,
            "legend.frameon": False,
            "axes.labelpad": 2.8,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linestyle": "-",
            "grid.linewidth": 0.45,
            "grid.alpha": 0.72,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=360, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def _rotate(gdf: gpd.GeoDataFrame, degrees: float, origin) -> gpd.GeoDataFrame:
    if abs(degrees) < 1e-9:
        return gdf.copy()
    rotated = gdf.copy()
    try:
        rotated["geometry"] = rotated.geometry.rotate(degrees, origin=origin)
    except AttributeError:
        rotated["geometry"] = rotated.geometry.apply(lambda geom: affinity.rotate(geom, degrees, origin=origin))
    return rotated


def _pad_bounds(bounds: tuple[float, float, float, float], fraction: float = 0.05) -> tuple[float, float, float, float]:
    xmin, ymin, xmax, ymax = bounds
    dx = xmax - xmin
    dy = ymax - ymin
    return xmin - dx * fraction, ymin - dy * fraction, xmax + dx * fraction, ymax + dy * fraction


def _clean_axes(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _panel_title(ax: plt.Axes, text: str, fontsize: float = 8.2) -> None:
    ax.set_title(text, fontsize=fontsize, fontweight="semibold", pad=3)


def _panel_letter(ax: plt.Axes, letter: str) -> None:
    ax.text(
        0.012,
        0.965,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=7.8,
        fontweight="bold",
        color=INK,
        va="top",
        ha="left",
    )


def _format_panel_axis(ax: plt.Axes, xlabel: str | None = None, ylabel: str | None = None) -> None:
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=7.2)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=7.2)
    ax.grid(axis="both", color=GRID, linewidth=0.55, alpha=0.66)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)


def _format_axis_numbers(ax: plt.Axes) -> None:
    ax.tick_params(axis="both", which="both", labelsize=6.5)


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.6, alpha=0.75)
    ax.set_axisbelow(True)


def _lollipoph(ax: plt.Axes, labels: pd.Series, values: pd.Series, color: str, x_label: str) -> None:
    y = np.arange(len(values))
    ax.hlines(y, 0, values, color=color, linewidth=1.2, alpha=0.62)
    ax.scatter(values, y, s=52, color=color, edgecolor="#ffffff", linewidth=0.65, zorder=3)
    ax.set_yticks(y, labels)
    ax.set_xlabel(x_label, fontsize=7.2)
    ax.grid(axis="x", color=GRID, linewidth=0.6, alpha=0.75)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)


def _line_geometries(geom):
    if geom is None or geom.is_empty:
        return
    geom_type = geom.geom_type
    if geom_type in {"LineString", "LinearRing"}:
        yield geom
    elif geom_type == "MultiLineString":
        for part in geom.geoms:
            yield from _line_geometries(part)
    elif geom_type == "Polygon":
        yield geom.exterior
        for ring in geom.interiors:
            yield ring
    elif geom_type == "MultiPolygon":
        for part in geom.geoms:
            yield from _line_geometries(part)
    elif geom_type == "GeometryCollection":
        for part in geom.geoms:
            yield from _line_geometries(part)


def _normalizer(bounds: tuple[float, float, float, float]):
    xmin, ymin, xmax, ymax = bounds
    scale = max(xmax - xmin, ymax - ymin, 1.0)

    def convert(values_x, values_y):
        x = (np.asarray(values_x, dtype=float) - xmin) / scale
        y = (np.asarray(values_y, dtype=float) - ymin) / scale
        return x, y

    return convert, (xmax - xmin) / scale, (ymax - ymin) / scale


def _plot_lines_3d(
    ax,
    geoms,
    bounds: tuple[float, float, float, float],
    z: float,
    color: str,
    linewidth: float,
    alpha: float,
    max_lines: int | None = None,
) -> None:
    convert, _, _ = _normalizer(bounds)
    line_count = 0
    for geom in geoms:
        for line in _line_geometries(geom):
            coords = np.asarray(line.coords)
            if len(coords) < 2:
                continue
            x, y = convert(coords[:, 0], coords[:, 1])
            ax.plot(x, y, np.full_like(x, z), color=color, linewidth=linewidth, alpha=alpha, zorder=2)
            line_count += 1
            if max_lines is not None and line_count >= max_lines:
                return


def _scatter_3d(ax, gdf: gpd.GeoDataFrame, bounds: tuple[float, float, float, float], z: float, **kwargs) -> None:
    if gdf.empty:
        return
    convert, _, _ = _normalizer(bounds)
    points = gdf.geometry.representative_point()
    x, y = convert(points.x.to_numpy(), points.y.to_numpy())
    ax.scatter(x, y, np.full_like(x, z), **kwargs)


def _add_layer_plane(ax, z: float, width: float, height: float, edge: str, face: str, alpha: float = 0.12) -> None:
    verts = [[(0, 0, z), (width, 0, z), (width, height, z), (0, height, z)]]
    plane = Poly3DCollection(verts, facecolors=face, edgecolors=edge, linewidths=0.55, alpha=alpha)
    ax.add_collection3d(plane)


def _load_pm25_layer(cache_path: Path, epsg: int) -> gpd.GeoDataFrame:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not cache_path.exists():
        with urllib.request.urlopen(PM25_URL, timeout=45) as response:
            payload = json.load(response)
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
    else:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))

    records = []
    for feature in payload.get("features", []):
        properties = dict(feature.get("properties", {}))
        properties["geometry"] = shape(feature["geometry"])
        records.append(properties)
    if not records:
        return gpd.GeoDataFrame(columns=["conc_pm25", "geometry"], geometry="geometry", crs="EPSG:4326").to_crs(epsg=epsg)
    pm25 = gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326").to_crs(epsg=epsg)
    pm25["conc_pm25"] = pd.to_numeric(pm25["conc_pm25"], errors="coerce")
    return pm25.sort_values("conc_pm25").reset_index(drop=True)


def _draw_bogota_basemap(
    ax: plt.Axes,
    mvi: gpd.GeoDataFrame,
    zones: gpd.GeoDataFrame | None,
    bounds: tuple[float, float, float, float],
    *,
    road_color: str = "#9caab2",
    road_alpha: float = 0.34,
    road_lw: float = 0.075,
) -> None:
    xmin, ymin, xmax, ymax = bounds
    ax.set_facecolor("#fbfcfc")
    if zones is not None and not zones.empty:
        zones.cx[xmin:xmax, ymin:ymax].plot(
            ax=ax,
            facecolor="#eef2f2",
            edgecolor="#ffffff",
            linewidth=0.12,
            alpha=0.72,
            zorder=0,
        )
    roads = mvi.cx[xmin:xmax, ymin:ymax].copy()
    if len(roads) > 28000:
        roads = roads.sample(28000, random_state=42)
    if not roads.empty:
        roads.plot(ax=ax, color=road_color, linewidth=road_lw, alpha=road_alpha, zorder=1)


def _build_economic_screening(tables_dir: Path) -> pd.DataFrame:
    seed = pd.read_csv(tables_dir / "table_seed_route_summary.csv")
    safe = seed.loc[seed["strategy"].eq("safe_masked_policy")].iloc[0]
    routes = int(safe["routes"])
    distance_km = float(safe["mean_distance_km"]) * routes
    ev_energy_kwh = float(safe["mean_energy_kwh"]) * routes
    diesel_l = distance_km * ECONOMIC_FACTORS["diesel_l_per_km"]
    diesel_gal = diesel_l / ECONOMIC_FACTORS["gal_to_l"]
    diesel_cost = diesel_gal * ECONOMIC_FACTORS["diesel_price_cop_per_gal"]
    ev_cost = ev_energy_kwh * ECONOMIC_FACTORS["electricity_price_cop_per_kwh"]
    diesel_co2e = diesel_gal * ECONOMIC_FACTORS["diesel_kgco2_per_gal"]
    electric_co2e = ev_energy_kwh * ECONOMIC_FACTORS["colombia_grid_kgco2e_per_kwh"]
    screening = pd.DataFrame(
        [
            {
                "case": "Bogota safe graph decision",
                "distance_km": distance_km,
                "ev_energy_kwh": ev_energy_kwh,
                "diesel_l": diesel_l,
                "diesel_gal": diesel_gal,
                "diesel_co2e_kg": diesel_co2e,
                "electric_co2e_kg": electric_co2e,
                "avoided_co2e_kg": diesel_co2e - electric_co2e,
                "co2e_reduction_pct": 100.0 * (diesel_co2e - electric_co2e) / diesel_co2e,
                "diesel_price_cop_per_gal": ECONOMIC_FACTORS["diesel_price_cop_per_gal"],
                "electricity_price_cop_per_kwh": ECONOMIC_FACTORS["electricity_price_cop_per_kwh"],
                "diesel_cost_cop": diesel_cost,
                "electric_cost_cop": ev_cost,
                "cost_savings_cop": diesel_cost - ev_cost,
                "cost_reduction_pct": 100.0 * (diesel_cost - ev_cost) / diesel_cost,
                "calculation_basis": "24 safe masked route-charger decisions",
            }
        ]
    )
    screening.to_csv(tables_dir / "table_freight_economic_screening.csv", index=False)
    return screening


def _load_bundle(cfg: dict) -> dict[str, object]:
    epsg = int(cfg["project"]["map_epsg"])
    degrees = float(cfg["figures"]["rotation_degrees"])
    raw_dir = ROOT / cfg["paths"]["raw_dir"]
    ref_dir = ROOT / cfg["paths"]["reference_dir"]
    processed_dir = ROOT / cfg["paths"]["processed_dir"]
    tables_dir = ROOT / cfg["paths"]["tables_dir"]

    zones_raw = gpd.read_file(ref_dir / "priority_utam.geojson").to_crs(epsg=epsg)
    origin = zones_raw.geometry.union_all().centroid
    zones = _rotate(zones_raw, degrees, origin)

    origins_df = pd.read_csv(processed_dir / "bogota_origin_nodes.csv")
    chargers_df = pd.read_csv(processed_dir / "bogota_charger_nodes.csv")
    origins = gpd.GeoDataFrame(
        origins_df,
        geometry=gpd.points_from_xy(origins_df["lon"], origins_df["lat"]),
        crs="EPSG:4326",
    ).to_crs(epsg=epsg)
    chargers = gpd.GeoDataFrame(
        chargers_df,
        geometry=gpd.points_from_xy(chargers_df["lon"], chargers_df["lat"]),
        crs="EPSG:4326",
    ).to_crs(epsg=epsg)

    routes = gpd.read_file(processed_dir / "bogota_seed_routes.geojson").to_crs(epsg=epsg)
    mvi_raw = gpd.read_file(raw_dir / "malla_vial_integral_sdm.geojson").to_crs(epsg=epsg)
    loading_zones_raw = gpd.read_file(raw_dir / "zonas_cargue_descargue.geojson").to_crs(epsg=epsg)
    pm25_raw = _load_pm25_layer(raw_dir / "pm25_promedio_anual_2024_sda.geojson", epsg)
    economic_screening = _build_economic_screening(tables_dir)

    return {
        "zones": zones,
        "zones_raw": zones_raw,
        "origins": _rotate(origins, degrees, origin),
        "origins_raw": origins,
        "chargers": _rotate(chargers, degrees, origin),
        "chargers_raw": chargers,
        "routes": _rotate(routes, degrees, origin),
        "mvi": _rotate(mvi_raw, degrees, origin),
        "mvi_raw": mvi_raw,
        "loading_zones": _rotate(loading_zones_raw, degrees, origin),
        "pm25": _rotate(pm25_raw, degrees, origin),
        "pm25_raw": pm25_raw,
        "economic_screening": economic_screening,
        "route_summary": pd.read_csv(tables_dir / "table_seed_route_summary.csv"),
        "route_results": pd.read_csv(tables_dir / "table_seed_route_results.csv"),
        "charger_dependency": pd.read_csv(tables_dir / "table_seed_charger_dependency.csv"),
        "robustness": pd.read_csv(tables_dir / "table_safe_policy_robustness.csv")
        if (tables_dir / "table_safe_policy_robustness.csv").exists()
        else pd.DataFrame(),
        "decision_summary": pd.read_csv(tables_dir / "table_graph_decision_layer_summary.csv")
        if (tables_dir / "table_graph_decision_layer_summary.csv").exists()
        else pd.DataFrame(),
        "monte_carlo_summary": pd.read_csv(tables_dir / "table_graph_decision_monte_carlo_summary.csv")
        if (tables_dir / "table_graph_decision_monte_carlo_summary.csv").exists()
        else pd.DataFrame(),
        "charger_criticality": pd.read_csv(tables_dir / "table_charger_criticality.csv")
        if (tables_dir / "table_charger_criticality.csv").exists()
        else pd.DataFrame(),
        "candidate_actions": pd.read_csv(tables_dir / "table_safe_policy_candidate_actions.csv")
        if (tables_dir / "table_safe_policy_candidate_actions.csv").exists()
        else pd.DataFrame(),
        "graph_metrics": pd.read_csv(tables_dir / "table_graph_coverage_metrics.csv"),
        "mvi_summary": pd.read_csv(tables_dir / "table_malla_vial_integral_summary.csv"),
        "mvi_attributes": pd.read_csv(tables_dir / "table_malla_vial_integral_attributes.csv"),
    }


def _metric(metrics: pd.DataFrame, name: str) -> float:
    rows = metrics.loc[metrics["metric"].eq(name), "value"]
    if rows.empty:
        return 0.0
    return float(rows.iloc[0])


def _figure_freight_context(bundle: dict[str, object], output: Path) -> None:
    pm25: gpd.GeoDataFrame = bundle["pm25"]
    pm25_raw: gpd.GeoDataFrame = bundle["pm25_raw"]
    zones: gpd.GeoDataFrame = bundle["zones"]
    zones_raw: gpd.GeoDataFrame = bundle["zones_raw"]
    origins: gpd.GeoDataFrame = bundle["origins"]
    origins_raw: gpd.GeoDataFrame = bundle["origins_raw"]
    chargers: gpd.GeoDataFrame = bundle["chargers"]
    mvi: gpd.GeoDataFrame = bundle["mvi"]
    loading_zones: gpd.GeoDataFrame = bundle["loading_zones"]
    screening: pd.DataFrame = bundle["economic_screening"]
    tables_dir = ROOT / "outputs" / "tables"

    joined = gpd.sjoin(
        origins_raw[["zone_id", "geometry"]].copy(),
        pm25_raw[["conc_pm25", "geometry"]].copy(),
        predicate="within",
        how="left",
    )
    if joined["conc_pm25"].isna().any() and not pm25_raw.empty:
        missing = joined.loc[joined["conc_pm25"].isna(), ["zone_id", "geometry"]].drop(columns=["index_right"], errors="ignore")
        nearest = gpd.sjoin_nearest(missing, pm25_raw[["conc_pm25", "geometry"]], how="left")
        joined = joined.dropna(subset=["conc_pm25"]).drop(columns=["index_right"], errors="ignore")
        joined = pd.concat([joined, nearest], ignore_index=True)

    pm25_stats = joined["conc_pm25"].dropna()
    source_rows = pd.DataFrame(
        [
            {"metric": "priority_origin_count", "value": float(len(origins_raw)), "unit": "origins"},
            {"metric": "priority_origin_pm25_mean", "value": float(pm25_stats.mean()), "unit": "ug/m3"},
            {"metric": "priority_origin_pm25_min", "value": float(pm25_stats.min()), "unit": "ug/m3"},
            {"metric": "priority_origin_pm25_max", "value": float(pm25_stats.max()), "unit": "ug/m3"},
            {"metric": "road_dust_pm25_share_2023", "value": 40.0, "unit": "percent_total_pm25"},
            {"metric": "on_road_mobile_pm25_share_2023", "value": 28.0, "unit": "percent_total_pm25"},
            {"metric": "freight_share_within_mobile_pm25_2023", "value": 33.0, "unit": "percent_mobile_pm25"},
        ]
    )
    source_rows.to_csv(tables_dir / "table_bogota_air_quality_freight_context.csv", index=False)

    bounds = _pad_bounds(tuple(zones.total_bounds), 0.10)
    xmin, ymin, xmax, ymax = bounds
    pm_view = pm25.cx[xmin:xmax, ymin:ymax]
    zones_view = zones.cx[xmin:xmax, ymin:ymax]
    loading_view = loading_zones.cx[xmin:xmax, ymin:ymax]
    chargers_view = chargers.cx[xmin:xmax, ymin:ymax].copy()
    origins_view = origins.cx[xmin:xmax, ymin:ymax]

    fig = plt.figure(figsize=(7.35, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 0.88, 0.98], wspace=0.50)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    ax0.set_title("(a) PM2.5 and freight-priority origins", fontsize=7.3, fontweight="semibold", loc="left", pad=2)
    if not pm_view.empty:
        norm = Normalize(vmin=float(pm25["conc_pm25"].min()), vmax=float(pm25["conc_pm25"].max()))
        pm_plot = pm_view.plot(
            ax=ax0,
            column="conc_pm25",
            cmap="cividis",
            norm=norm,
            linewidth=0.25,
            edgecolor="#ffffff",
            alpha=0.74,
            zorder=0,
        )
        sm = plt.cm.ScalarMappable(norm=norm, cmap="cividis")
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax0, orientation="horizontal", fraction=0.055, pad=0.020)
        cbar.set_label("PM2.5 (ug/m3)", fontsize=5.9, labelpad=1.0)
        cbar.ax.tick_params(labelsize=5.6, length=2)
    _draw_bogota_basemap(ax0, mvi, None, bounds, road_color="#62727b", road_alpha=0.20, road_lw=0.06)
    if not loading_view.empty:
        loading_view.plot(ax=ax0, color="#ffffff", edgecolor=ORANGE, linewidth=0.30, alpha=0.46, zorder=2)
    zones_view.boundary.plot(ax=ax0, color="#ffffff", linewidth=0.36, alpha=0.92, zorder=3)
    origins_view.plot(ax=ax0, color=INK, markersize=12, alpha=0.92, zorder=4)
    chargers_view["color"] = chargers_view["site_name"].map(_charger_color)
    chargers_view.plot(
        ax=ax0,
        color=chargers_view["color"],
        marker="^",
        markersize=52,
        edgecolor="#ffffff",
        linewidth=0.6,
        zorder=5,
    )
    ax0.set_xlim(xmin, xmax)
    ax0.set_ylim(ymin, ymax)
    ax0.set_aspect("equal")
    _clean_axes(ax0)
    if not pm25_stats.empty:
        ax0.text(
            0.025,
            0.965,
            f"Origins: {pm25_stats.mean():.1f} ug/m3 mean\n"
            f"range {pm25_stats.min():.1f}-{pm25_stats.max():.1f}",
            transform=ax0.transAxes,
            fontsize=5.9,
            color=INK,
            va="top",
            bbox={"facecolor": PAPER, "edgecolor": "none", "alpha": 0.88, "pad": 3.0},
            zorder=10,
        )

    ax1.set_title("(b) PM2.5 source pressure", fontsize=7.3, fontweight="semibold", loc="left", pad=2)
    source_labels = ["Road dust", "On-road\nmobile", "Freight\nwithin mobile"]
    source_values = [40.0, 28.0, 33.0]
    source_colors = [STEEL, BLUE, GREEN]
    y = np.arange(len(source_values))
    source_bars = ax1.barh(y, source_values, color=source_colors, height=0.48, alpha=0.88, edgecolor=INK, linewidth=0.45)
    for bar, hatch in zip(source_bars, ["////", "\\\\\\\\", "xx"]):
        bar.set_hatch(hatch)
    ax1.set_yticks(y, source_labels)
    ax1.set_xlim(0, 45)
    ax1.set_xlabel("Reported share (%)", fontsize=6.2)
    ax1.tick_params(axis="both", labelsize=5.9)
    ax1.grid(axis="x", color=GRID, linewidth=0.6, alpha=0.75)
    for idx, value in enumerate(source_values):
        ax1.text(value + 0.8, idx, f"{value:.0f}%", va="center", fontsize=6.1)
    ax1.text(
        0.02,
        -0.24,
        "Freight share is nested\nwithin mobile sources.",
        transform=ax1.transAxes,
        fontsize=5.6,
        color=MUTED,
        va="top",
    )
    for spine in ["top", "right", "left"]:
        ax1.spines[spine].set_visible(False)

    ax2.set_title("(c) Diesel-to-electric screening", fontsize=7.3, fontweight="semibold", loc="left", pad=2)
    row = screening.iloc[0]
    diesel_cost = row["diesel_cost_cop"] / 1000.0
    electric_cost = row["electric_cost_cop"] / 1000.0
    groups = ["CO2e", "Energy\ncost"]
    diesel_values = [100.0, 100.0]
    electric_values = [
        row["electric_co2e_kg"] / row["diesel_co2e_kg"] * 100.0,
        row["electric_cost_cop"] / row["diesel_cost_cop"] * 100.0,
    ]
    x = np.arange(len(groups))
    width = 0.34
    diesel_bars = ax2.bar(x - width / 2, diesel_values, width, color=RED, label="Diesel reference", alpha=0.88, edgecolor=INK, linewidth=0.45)
    electric_bars = ax2.bar(x + width / 2, electric_values, width, color=BLUE, label="Electric safe policy", alpha=0.88, edgecolor=INK, linewidth=0.45)
    for bar in diesel_bars:
        bar.set_hatch("\\\\\\\\")
    for bar in electric_bars:
        bar.set_hatch("...")
    ax2.set_xticks(x, groups)
    ax2.set_ylabel("Relative to diesel reference (%)")
    ax2.tick_params(axis="both", labelsize=5.9)
    ax2.set_ylim(0, 118)
    ax2.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.75)
    ax2.legend(frameon=False, loc="upper right", fontsize=5.9, handlelength=1.3)
    ax2.text(x[0] - width / 2, 96, f"{row['diesel_co2e_kg']:.1f} kg", ha="center", fontsize=5.8, color="#ffffff")
    ax2.text(x[0] + width / 2, electric_values[0] + 4, f"{row['electric_co2e_kg']:.1f} kg", ha="center", fontsize=5.8, color=BLUE)
    ax2.text(x[1] - width / 2, 96, f"{diesel_cost:.1f}k", ha="center", fontsize=5.8, color="#ffffff")
    ax2.text(x[1] + width / 2, electric_values[1] + 4, f"{electric_cost:.1f}k", ha="center", fontsize=5.8, color=BLUE)
    ax2.text(
        0.02,
        0.06,
        f"Cost reduction: {row['cost_reduction_pct']:.1f}%",
        transform=ax2.transAxes,
        fontsize=5.7,
        color=MUTED,
    )
    for spine in ["top", "right", "left"]:
        ax2.spines[spine].set_visible(False)

    fig.tight_layout(w_pad=0.85)
    _save(fig, output)


def _figure_workflow(bundle: dict[str, object], output: Path) -> None:
    graph = bundle["graph_metrics"]
    mvi_summary = bundle["mvi_summary"]
    summary = bundle["route_summary"]
    zones_gdf: gpd.GeoDataFrame = bundle["zones"]
    origins_gdf: gpd.GeoDataFrame = bundle["origins"]
    chargers_gdf: gpd.GeoDataFrame = bundle["chargers"]
    routes_gdf: gpd.GeoDataFrame = bundle["routes"]
    mvi: gpd.GeoDataFrame = bundle["mvi"]

    nodes = int(_metric(graph, "nodes"))
    edges = int(_metric(graph, "directed_edges"))
    mvi_segments = int(_metric(mvi_summary, "segments"))
    origin_count = int(_metric(graph, "snapped_origin_zones"))
    charger_count = int(_metric(graph, "snapped_chargers"))
    feasible = int(summary["feasible_routes"].sum())
    route_count = int(summary["routes"].sum())
    candidate_actions: pd.DataFrame = bundle["candidate_actions"]
    action_count = int(len(candidate_actions)) if not candidate_actions.empty else route_count
    if {"status", "battery_feasible"}.issubset(candidate_actions.columns):
        feasible_action_count = int(candidate_actions["status"].eq("ok").mul(candidate_actions["battery_feasible"].astype(bool)).sum())
    else:
        feasible_action_count = feasible

    target_strategy = "safe_masked_policy" if "safe_masked_policy" in set(routes_gdf["strategy"]) else "energy_aware"
    policy_routes = routes_gdf.loc[routes_gdf["strategy"].eq(target_strategy)].copy()
    bounds = _pad_bounds(tuple(policy_routes.total_bounds), 0.20)
    xmin, ymin, xmax, ymax = bounds
    mvi_view = mvi.cx[xmin:xmax, ymin:ymax].copy()
    zones_view = zones_gdf.cx[xmin:xmax, ymin:ymax].copy()
    origins_view = origins_gdf.cx[xmin:xmax, ymin:ymax].copy()
    chargers_view = chargers_gdf.cx[xmin:xmax, ymin:ymax].copy()
    convert, width_norm, height_norm = _normalizer(bounds)

    fig, ax = plt.subplots(figsize=(7.35, 3.25))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    map_x = 0.055
    map_y = 0.145
    map_w = 0.315
    map_h = 0.365
    shear = 0.095
    layer_gap = 0.074

    def iso_coords(x_values, y_values, layer_index: int):
        return (
            map_x + np.asarray(x_values) * map_w + np.asarray(y_values) * shear,
            map_y + layer_index * layer_gap + np.asarray(y_values) * map_h,
        )

    def draw_plane(layer_index: int, face: str, edge: str) -> None:
        x0, y0 = iso_coords([0], [0], layer_index)
        x1, y1 = iso_coords([width_norm], [0], layer_index)
        x2, y2 = iso_coords([width_norm], [height_norm], layer_index)
        x3, y3 = iso_coords([0], [height_norm], layer_index)
        patch = Polygon(
            [(x0[0], y0[0]), (x1[0], y1[0]), (x2[0], y2[0]), (x3[0], y3[0])],
            closed=True,
            facecolor=face,
            edgecolor=edge,
            linewidth=0.65,
            alpha=0.86,
            zorder=1 + layer_index * 4,
        )
        ax.add_patch(patch)

    def plot_iso_lines(geoms, layer_index: int, color: str, linewidth: float, alpha: float, max_lines: int | None = None) -> None:
        drawn = 0
        for geom in geoms:
            for line in _line_geometries(geom):
                coords = np.asarray(line.coords)
                if len(coords) < 2:
                    continue
                x_norm, y_norm = convert(coords[:, 0], coords[:, 1])
                x_iso, y_iso = iso_coords(x_norm, y_norm, layer_index)
                ax.plot(
                    x_iso,
                    y_iso,
                    color=color,
                    linewidth=linewidth,
                    alpha=alpha,
                    solid_capstyle="round",
                    zorder=3 + layer_index * 4,
                )
                drawn += 1
                if max_lines is not None and drawn >= max_lines:
                    return

    def scatter_iso(gdf: gpd.GeoDataFrame, layer_index: int, **kwargs) -> None:
        if gdf.empty:
            return
        points = gdf.geometry.representative_point()
        x_norm, y_norm = convert(points.x.to_numpy(), points.y.to_numpy())
        x_iso, y_iso = iso_coords(x_norm, y_norm, layer_index)
        ax.scatter(x_iso, y_iso, zorder=4 + layer_index * 4, **kwargs)

    ax.text(0.055, 0.955, "Layered evidence chain", fontsize=9.2, fontweight="semibold", color=INK, va="top")
    ax.text(
        0.055,
        0.912,
        "The same Bogota map is read upward: road fabric, freight-priority zones, chargers, candidate actions, and executable service routes.",
        fontsize=6.55,
        color=MUTED,
        va="top",
        linespacing=1.12,
    )

    layer_specs = [
        ("road", "1 Road graph", "#eef3f5", STEEL),
        ("demand", "2 Freight-priority zones", "#edf6f2", GREEN),
        ("chargers", "3 Public chargers", "#fff3e5", ORANGE),
        ("actions", "4 Candidate actions", "#f3eff8", PURPLE),
        ("mask", "5 Safe executable action", "#faeeee", RED),
    ]
    if len(mvi_view) > 1300:
        mvi_plot = mvi_view.sample(650, random_state=42)
    else:
        mvi_plot = mvi_view

    for layer_index, (key, label, face, edge) in enumerate(layer_specs):
        draw_plane(layer_index, face, edge)
        label_x, label_y = iso_coords([width_norm + 0.035], [0.04], layer_index)
        ax.text(
            label_x[0],
            label_y[0],
            label,
            fontsize=5.85,
            color=edge,
            fontweight="semibold",
            va="center",
            zorder=30,
        )

    plot_iso_lines(mvi_plot.geometry, 0, color="#8e9aa1", linewidth=0.18, alpha=0.48, max_lines=800)
    plot_iso_lines(zones_view.boundary.geometry, 1, color=GREEN, linewidth=0.36, alpha=0.62, max_lines=300)
    scatter_iso(origins_view, 1, s=11, color=GREEN, edgecolor=PAPER, linewidth=0.25, alpha=0.96)
    scatter_iso(chargers_view, 2, s=30, marker="^", color=ORANGE, edgecolor=PAPER, linewidth=0.38, alpha=0.98)
    for charger_name, subset in policy_routes.groupby("charger_name"):
        plot_iso_lines(subset.geometry, 3, color=_charger_color(charger_name), linewidth=0.48, alpha=0.58, max_lines=80)
    plot_iso_lines(policy_routes.geometry, 4, color=RED, linewidth=0.62, alpha=0.48, max_lines=90)

    ax.plot([0.49, 0.49], [0.105, 0.885], color=GRID, linewidth=0.75)
    ax.text(0.535, 0.955, "Methodological storyline", fontsize=9.2, fontweight="semibold", color=INK, va="top")
    ax.text(
        0.535,
        0.912,
        "Each step adds one decision layer and one testable claim; extensions remain outside the validated claim.",
        fontsize=6.55,
        color=MUTED,
        va="top",
        linespacing=1.18,
    )

    def workflow_card(x: float, y: float, w: float, h: float, title: str, body: str, color: str) -> None:
        card = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.006,rounding_size=0.008",
            linewidth=0.7,
            edgecolor="#cbd4d9",
            facecolor=PAPER,
            zorder=20,
        )
        ax.add_patch(card)
        ax.plot([x + 0.012, x + 0.012], [y + 0.016, y + h - 0.016], color=color, linewidth=2.0, solid_capstyle="round", zorder=21)
        ax.text(x + 0.030, y + h - 0.030, title, fontsize=6.85, fontweight="semibold", color=color, va="top", zorder=22)
        ax.text(x + 0.030, y + h - 0.067, body, fontsize=5.8, color=INK, va="top", linespacing=1.14, zorder=22)

    flow_items = [
        (
            "City substrate",
            f"MVI: {mvi_segments:,} official segments\nOSM: {nodes:,} nodes, {edges:,} directed edges",
            STEEL,
        ),
        (
            "Freight-priority zones",
            f"{origin_count} priority UTAM origins plus archive fields\nfor service windows, fleet and dispatch state",
            GREEN,
        ),
        (
            "Route-charger actions",
            f"{charger_count} public chargers generate {action_count} candidates\n{feasible_action_count} pass seed feasibility checks",
            ORANGE,
        ),
        (
            "Safety-first selection",
            "SoC, availability, wait and return-path\nconstraints remove unsafe actions before scoring",
            RED,
        ),
        (
            "Evidence boundary",
            "Deterministic stress, Monte Carlo ablation,\nand archive validation test the freight decision benchmark",
            PURPLE,
        ),
    ]
    y0 = 0.790
    box_h = 0.102
    for idx, (title, body, color) in enumerate(flow_items):
        y = y0 - idx * 0.122
        workflow_card(0.535, y, 0.405, box_h, title, body, color)
        if idx < len(flow_items) - 1:
            ax.annotate(
                "",
                xy=(0.738, y - 0.020),
                xytext=(0.738, y - 0.002),
                arrowprops={"arrowstyle": "-|>", "color": PALE_STEEL, "linewidth": 0.72, "mutation_scale": 7.5},
            )

    extension = FancyBboxPatch(
        (0.535, 0.035),
        0.405,
        0.075,
        boxstyle="round,pad=0.006,rounding_size=0.008",
        linewidth=0.65,
        edgecolor="#8a9298",
        facecolor="#f7f8f8",
        linestyle=(0, (3, 2)),
    )
    ax.add_patch(extension)
    ax.text(
        0.555,
        0.073,
        "Transfer boundary: multi-depot and waste-management uses are\nfuture applications, not empirical claims of this benchmark.",
        fontsize=5.55,
        color="#4f5960",
        linespacing=1.15,
        va="center",
    )
    fig.tight_layout(pad=0.05)
    _save(fig, output)


def _figure_decision_layer(bundle: dict[str, object], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.35, 2.55))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def add_box(x: float, y: float, w: float, h: float, title: str, body: str, color: str, face: str) -> None:
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.008,rounding_size=0.010",
            linewidth=0.8,
            edgecolor=color,
            facecolor=face,
        )
        ax.add_patch(box)
        ax.plot([x + 0.015, x + 0.015], [y + 0.025, y + h - 0.025], color=color, linewidth=2.0, solid_capstyle="round")
        ax.text(
            x + 0.034,
            y + h - 0.043,
            title,
            fontsize=7.2,
            fontweight="semibold",
            color=color,
            va="top",
        )
        ax.text(x + 0.034, y + h - 0.088, body, fontsize=5.95, linespacing=1.18, va="top", color=INK)

    def arrow(x0: float, y0: float, x1: float, y1: float, color: str = "#8d99a3") -> None:
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 0.85, "mutation_scale": 8.0},
        )

    ax.text(0.040, 0.930, "Safety-first graph decision architecture", fontsize=9.4, fontweight="semibold")
    ax.text(
        0.040,
        0.875,
        "A deterministic score or learned decoder can rank route-charger actions, but only actions that pass the hard mask enter the executable policy.",
        fontsize=6.45,
        color=MUTED,
    )

    blocks = [
        (
            "Graph state",
            "$G_t=(V,E,X_t,A_t)$\nroads, zones, chargers,\nservice and base nodes",
            STEEL,
            "#eef3f5",
        ),
        (
            "Graph-state encoder",
            "$H_t=\\phi_\\theta(G_t)$\noptional message passing\nor engineered graph features",
            BLUE,
            "#eef5f7",
        ),
        (
            "Candidate scores",
            "$f_\\theta(H_t,z_t)$\nroute, charge, wait,\nreturn, reroute scores",
            CORAL,
            "#fff4e8",
        ),
        (
            "Vehicle state",
            "$z_t=[p_t,b_t,u_t,\\Delta_t,\\chi_t,r_t]$\nposition, SoC, load,\nconnector, route history",
            PURPLE,
            "#f4f0f8",
        ),
        (
            "Hard feasibility mask",
            "$m(a_t)\\in\\{0,-\\infty\\}$\nSoC margin, availability,\nwaiting, return-path checks",
            RED,
            "#faeeee",
        ),
        (
            "Executable action",
            "$\\pi_\\theta(a_t|s_t)$\nfeasible routing or\ncharging decision",
            GREEN,
            "#eef6f2",
        ),
    ]
    width = 0.245
    height = 0.205
    top_positions = [(0.055, 0.535), (0.355, 0.535), (0.655, 0.535)]
    bottom_positions = [(0.055, 0.220), (0.355, 0.220), (0.655, 0.220)]
    for (x, y), (title, body, color, face) in zip(top_positions, blocks[:3]):
        add_box(x, y, width, height, title, body, color, face)
    for (x, y), (title, body, color, face) in zip(bottom_positions, blocks[3:]):
        add_box(x, y, width, height, title, body, color, face)

    arrow(0.300, 0.638, 0.350, 0.638)
    arrow(0.600, 0.638, 0.650, 0.638)
    arrow(0.180, 0.535, 0.180, 0.430)
    arrow(0.300, 0.323, 0.350, 0.323)
    arrow(0.600, 0.323, 0.650, 0.323)
    arrow(0.778, 0.535, 0.778, 0.430)

    ax.text(
        0.50,
        0.135,
            "$\\pi_\\theta(a_t|s_t)=\\mathrm{softmax}\\left(f_\\theta(H_t,z_t)+m(a_t)\\right)$",
        ha="center",
        fontsize=7.9,
        color=INK,
        bbox={"facecolor": PAPER, "edgecolor": "none", "alpha": 0.95, "pad": 2.5},
    )
    ax.text(
        0.50,
        0.058,
        "Implemented here as deterministic masked scoring; the learned extension trains only a feasibility decoder while preserving the hard safety layer.",
        ha="center",
        fontsize=5.85,
        color=MUTED,
    )
    fig.tight_layout(pad=0.05)
    _save(fig, output)


def _figure_malla_diagnostics(bundle: dict[str, object], output: Path) -> None:
    zones: gpd.GeoDataFrame = bundle["zones"]
    mvi: gpd.GeoDataFrame = bundle["mvi"]
    attrs: pd.DataFrame = bundle["mvi_attributes"]
    summary: pd.DataFrame = bundle["mvi_summary"]

    centroids = mvi.geometry.representative_point()
    xmin = float(centroids.x.quantile(0.01))
    xmax = float(centroids.x.quantile(0.995))
    ymin = float(centroids.y.quantile(0.01))
    ymax = float(centroids.y.quantile(0.995))
    xmin, ymin, xmax, ymax = _pad_bounds((xmin, ymin, xmax, ymax), 0.045)
    view = mvi.cx[xmin:xmax, ymin:ymax].copy()
    view["speed_label"] = view["MVI_VELREG"].astype("string").fillna("No data")
    view["speed_label"] = view["speed_label"].replace({"30.0": "30 km/h", "60.0": "60 km/h", "<NA>": "No data"})
    speed_colors = {"30 km/h": BLUE, "60 km/h": RED, "No data": PALE_STEEL}

    direction = attrs.loc[attrs["attribute"].eq("MVISVIA")].copy()
    state = attrs.loc[attrs["attribute"].eq("MVIEVIA")].copy()
    total_km = _metric(summary, "total_length_km")
    direction = direction.sort_values("length_km", ascending=True)
    state = state.sort_values("length_km", ascending=True)
    direction["pct"] = 100.0 * direction["length_km"] / total_km
    state["pct"] = 100.0 * state["length_km"] / total_km
    speed_segments = int(_metric(summary, "segments_with_regulated_speed"))
    all_segments = int(_metric(summary, "segments"))

    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.55), gridspec_kw={"width_ratios": [1.24, 0.86, 0.86]})
    for ax in axes:
        _clean_axes(ax)

    axes[0].set_title("(a) Regulated speed coverage")
    for label in ["No data", "30 km/h", "60 km/h"]:
        subset = view.loc[view["speed_label"].eq(label)]
        if subset.empty:
            continue
        subset.plot(ax=axes[0], color=speed_colors[label], linewidth=0.11 if label == "No data" else 0.17, alpha=0.7)
    axes[0].set_xlim(xmin, xmax)
    axes[0].set_ylim(ymin, ymax)
    axes[0].set_aspect("equal")
    handles = [
        Line2D([0], [0], color=speed_colors["30 km/h"], lw=1.8, label="30 km/h"),
        Line2D([0], [0], color=speed_colors["60 km/h"], lw=1.8, label="60 km/h"),
        Line2D([0], [0], color=speed_colors["No data"], lw=1.8, label="No data"),
    ]
    axes[0].legend(handles=handles, loc="lower left", frameon=False, ncol=3, handlelength=2.3)
    axes[0].text(
        0.01,
        0.985,
        f"{speed_segments:,}/{all_segments:,} segments report regulated speed",
        transform=axes[0].transAxes,
        fontsize=8.2,
        va="top",
        bbox={"facecolor": PAPER, "edgecolor": "none", "alpha": 0.86, "pad": 3.0},
    )

    axes[1].set_title("(b) Directionality by segment length share")
    axes[1].hlines(np.arange(len(direction)), 0, direction["length_km"], color=STEEL, linewidth=1.9, alpha=0.66)
    axes[1].scatter(direction["length_km"], np.arange(len(direction)), s=54, color=BLUE, edgecolor="#ffffff", linewidth=0.55, zorder=3)
    axes[1].set_yticks(np.arange(len(direction)))
    axes[1].set_yticklabels(direction["label"])
    axes[1].set_xlabel("Official segment length (km)")
    for idx, row in enumerate(direction.itertuples(index=False)):
        axes[1].text(row.length_km + total_km * 0.011, idx, f"{row.pct:.1f}%", va="center", fontsize=7.4)
    axes[1].set_xlim(0, direction["length_km"].max() * 1.22)
    axes[1].set_ylim(-0.5, len(direction) - 0.5)
    axes[1].grid(axis="x", color=GRID, linewidth=0.6, alpha=0.72)
    axes[1].set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        axes[1].spines[spine].set_visible(False)

    axes[2].set_title("(c) Surface state as an energy-risk proxy")
    axes[2].hlines(np.arange(len(state)), 0, state["length_km"], color=STEEL, linewidth=1.9, alpha=0.66)
    axes[2].scatter(state["length_km"], np.arange(len(state)), s=54, color=RED, edgecolor="#ffffff", linewidth=0.55, zorder=3)
    axes[2].set_yticks(np.arange(len(state)))
    axes[2].set_yticklabels(state["label"])
    axes[2].set_xlabel("Official segment length (km)")
    for idx, row in enumerate(state.itertuples(index=False)):
        axes[2].text(row.length_km + total_km * 0.009, idx, f"{row.pct:.1f}%", va="center", fontsize=7.4)
    axes[2].set_xlim(0, state["length_km"].max() * 1.26)
    axes[2].set_ylim(-0.5, len(state) - 0.5)
    axes[2].grid(axis="x", color=GRID, linewidth=0.6, alpha=0.72)
    axes[2].set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        axes[2].spines[spine].set_visible(False)

    fig.suptitle("Decision-readiness diagnostics from official road layers", fontsize=8.8, y=1.020)
    fig.tight_layout(w_pad=0.55)
    _save(fig, output)


def _figure_route_geography(bundle: dict[str, object], output: Path) -> None:
    zones: gpd.GeoDataFrame = bundle["zones"]
    origins: gpd.GeoDataFrame = bundle["origins"]
    chargers: gpd.GeoDataFrame = bundle["chargers"]
    routes: gpd.GeoDataFrame = bundle["routes"]
    mvi: gpd.GeoDataFrame = bundle["mvi"]
    dependency: pd.DataFrame = bundle["charger_dependency"]

    policy_name = "safe_masked_policy" if "safe_masked_policy" in set(routes["strategy"]) else "energy_aware"
    policy_routes = routes.loc[routes["strategy"].eq(policy_name)].copy()
    xmin, ymin, xmax, ymax = _pad_bounds(tuple(policy_routes.total_bounds), 0.18)
    bounds = (xmin, ymin, xmax, ymax)
    mvi_view = mvi.cx[xmin:xmax, ymin:ymax]
    zone_view = zones.cx[xmin:xmax, ymin:ymax]
    origin_view = origins.cx[xmin:xmax, ymin:ymax]
    charger_view = chargers.cx[xmin:xmax, ymin:ymax].copy()

    charger_view["alias"] = charger_view["site_name"].map(_charger_alias)
    energy_dep = dependency.loc[dependency["strategy"].eq(policy_name), ["charger_name", "routes"]].copy()
    all_chargers = pd.DataFrame({"charger_name": charger_view["alias"].tolist()})
    energy_dep = all_chargers.merge(energy_dep, on="charger_name", how="left").fillna({"routes": 0})
    energy_dep = energy_dep.sort_values("routes", ascending=True)

    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.68), gridspec_kw={"width_ratios": [0.95, 1.28, 0.83]})
    axes[0].set_aspect("equal")
    axes[1].set_aspect("equal")

    axes[0].set_title("(a) Freight-priority origins", fontsize=7.4, fontweight="semibold", loc="left", pad=2)
    _draw_bogota_basemap(axes[0], mvi, None, bounds, road_color="#7d8b93", road_alpha=0.22, road_lw=0.06)
    zones.plot(ax=axes[0], column="priority_norm", cmap="YlOrRd", linewidth=0.18, edgecolor="#ffffff", alpha=0.82, legend=False, zorder=2)
    origins.plot(ax=axes[0], color=INK, markersize=12, alpha=0.9)
    chargers.plot(ax=axes[0], color="#ffffff", edgecolor=INK, linewidth=0.65, markersize=42, marker="^", zorder=5)
    for _, row in chargers.iterrows():
        axes[0].annotate(
            _charger_alias(row["site_name"]),
            xy=(row.geometry.x, row.geometry.y),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=5.6,
            color=INK,
        )
    axes[0].set_xlim(xmin, xmax)
    axes[0].set_ylim(ymin, ymax)
    _clean_axes(axes[0])
    axes[0].text(
        0.03,
        0.035,
        "24 priority UTAM origins and 5 public fast chargers",
        transform=axes[0].transAxes,
        fontsize=5.9,
        bbox={"facecolor": PAPER, "edgecolor": "none", "alpha": 0.86, "pad": 2.0},
    )

    axes[1].set_title("(b) Safe-policy route assignments", fontsize=7.4, fontweight="semibold", loc="left", pad=2)
    _draw_bogota_basemap(axes[1], mvi, zone_view, bounds, road_color="#65747c", road_alpha=0.28, road_lw=0.065)
    zone_view.boundary.plot(ax=axes[1], color="#cfd7d9", linewidth=0.16, alpha=0.90)
    for charger_name, subset in policy_routes.groupby("charger_name"):
        subset.plot(
            ax=axes[1],
            color=_charger_color(charger_name),
            linewidth=1.15,
            alpha=0.66,
            label=_charger_alias(charger_name),
        )
    origin_view.plot(ax=axes[1], color="#ffffff", edgecolor=INK, linewidth=0.45, markersize=17, zorder=4)
    charger_view["color"] = charger_view["site_name"].map(_charger_color)
    charger_view.plot(
        ax=axes[1],
        color=charger_view["color"],
        marker="^",
        markersize=62,
        edgecolor="#ffffff",
        linewidth=0.6,
        zorder=5,
    )
    for _, row in charger_view.iterrows():
        axes[1].annotate(
            _charger_alias(row["site_name"]),
            xy=(row.geometry.x, row.geometry.y),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=5.7,
            color=INK,
        )
    axes[1].set_xlim(xmin, xmax)
    axes[1].set_ylim(ymin, ymax)
    _clean_axes(axes[1])
    axes[1].legend(loc="lower left", frameon=False, ncol=1, handlelength=1.6, fontsize=5.8, title="Charger", title_fontsize=6.0)

    axes[2].set_title("(c) Charger concentration", fontsize=7.4, fontweight="semibold", loc="left", pad=2)
    colors = [_charger_color(name) for name in energy_dep["charger_name"]]
    dep_labels = energy_dep["charger_name"].map(_charger_alias)
    y = np.arange(len(energy_dep))
    axes[2].hlines(y, 0, energy_dep["routes"], color=colors, linewidth=2.0, alpha=0.76)
    axes[2].scatter(energy_dep["routes"], y, s=78, color=colors, edgecolor="#ffffff", linewidth=0.6, zorder=3)
    axes[2].set_yticks(y, dep_labels)
    for y_pos, value in enumerate(energy_dep["routes"]):
        axes[2].text(value + 0.22, y_pos, f"{int(value)}", va="center", fontsize=6.1)
    axes[2].set_xlabel("Safe-policy origin assignments", fontsize=6.3)
    axes[2].tick_params(axis="both", labelsize=5.9)
    axes[2].set_xlim(0, max(12, float(energy_dep["routes"].max()) * 1.22))
    axes[2].grid(axis="x", color=GRID, linewidth=0.6, alpha=0.75)
    axes[2].set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        axes[2].spines[spine].set_visible(False)

    fig.tight_layout(w_pad=0.68)
    _save(fig, output)


def _figure_tradeoff(bundle: dict[str, object], output: Path) -> None:
    summary: pd.DataFrame = bundle["route_summary"].copy()
    results: pd.DataFrame = bundle["route_results"].loc[lambda df: df["status"].eq("ok")].copy()
    routes: gpd.GeoDataFrame = bundle["routes"]
    mvi: gpd.GeoDataFrame = bundle["mvi"]
    origins: gpd.GeoDataFrame = bundle["origins"]
    chargers: gpd.GeoDataFrame = bundle["chargers"]

    base = summary.loc[summary["strategy"].eq("fastest_time")].iloc[0]
    summary["delta_energy_pct_vs_fastest"] = (summary["mean_energy_kwh"] / base["mean_energy_kwh"] - 1.0) * 100.0
    summary["delta_time_pct_vs_fastest"] = (summary["mean_travel_min"] / base["mean_travel_min"] - 1.0) * 100.0

    wide_energy = results.pivot_table(index="zone_id", columns="strategy", values="energy_kwh")
    wide_time = results.pivot_table(index="zone_id", columns="strategy", values="travel_min")
    target_strategy = "safe_masked_policy" if "safe_masked_policy" in wide_energy.columns else "energy_aware"
    zone_gain = pd.DataFrame(
        {
            "zone_id": wide_energy.index,
            "energy_delta_kwh": wide_energy[target_strategy] - wide_energy["fastest_time"],
            "time_delta_min": wide_time[target_strategy] - wide_time["fastest_time"],
        }
    ).sort_values("energy_delta_kwh")

    route_view = routes.loc[routes["strategy"].isin(["fastest_time", target_strategy])].copy()
    xmin, ymin, xmax, ymax = _pad_bounds(tuple(route_view.total_bounds), 0.16)
    mvi_view = mvi.cx[xmin:xmax, ymin:ymax]
    origin_view = origins.cx[xmin:xmax, ymin:ymax]
    charger_view = chargers.cx[xmin:xmax, ymin:ymax].copy()
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.65), gridspec_kw={"width_ratios": [1.04, 1.04, 1.05]})

    for ax, strategy, title in [
        (axes[0], "fastest_time", "(a) Fastest-time route choices"),
        (axes[1], target_strategy, "(b) Safe masked route choices"),
    ]:
        ax.set_title(title)
        _draw_bogota_basemap(ax, mvi, None, (xmin, ymin, xmax, ymax), road_color="#65747c", road_alpha=0.27, road_lw=0.065)
        subset = route_view.loc[route_view["strategy"].eq(strategy)]
        for charger_name, group in subset.groupby("charger_name"):
            if len(group) == 0:
                continue
            group.plot(
                ax=ax,
                color=_charger_color(charger_name),
                linewidth=1.05,
                alpha=0.72,
                label=_charger_alias(charger_name),
            )
        origin_view.plot(ax=ax, color="#ffffff", edgecolor=INK, linewidth=0.45, markersize=15, zorder=4)
        charger_view["color"] = charger_view["site_name"].map(_charger_color)
        charger_view.plot(ax=ax, color=charger_view["color"], marker="^", markersize=70, edgecolor="#ffffff", linewidth=0.55, zorder=5)
        for _, row in charger_view.iterrows():
            ax.annotate(_charger_alias(row["site_name"]), xy=(row.geometry.x, row.geometry.y), xytext=(3, 3), textcoords="offset points", fontsize=7.0)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")
        _clean_axes(ax)
        if strategy == target_strategy:
            ax.legend(loc="lower left", frameon=False, ncol=1, fontsize=7.5, handlelength=1.7)

    axes[2].set_title("(c) Per-origin movement (travel time, energy)")
    fastest_points = results.loc[results["strategy"].eq("fastest_time")].set_index("zone_id")
    safe_points = results.loc[results["strategy"].eq(target_strategy)].set_index("zone_id")
    common = fastest_points.index.intersection(safe_points.index)
    all_min_t = min(fastest_points.loc[common, "travel_min"].min(), safe_points.loc[common, "travel_min"].min())
    all_max_t = max(fastest_points.loc[common, "travel_min"].max(), safe_points.loc[common, "travel_min"].max())
    all_min_e = min(fastest_points.loc[common, "energy_kwh"].min(), safe_points.loc[common, "energy_kwh"].min())
    all_max_e = max(fastest_points.loc[common, "energy_kwh"].max(), safe_points.loc[common, "energy_kwh"].max())
    for zone_id in common:
        f = fastest_points.loc[zone_id]
        s = safe_points.loc[zone_id]
        color = RED if s["energy_kwh"] <= f["energy_kwh"] else STEEL
        axes[2].annotate(
            "",
            xy=(s["travel_min"], s["energy_kwh"]),
            xytext=(f["travel_min"], f["energy_kwh"]),
            arrowprops={"arrowstyle": "->", "color": color, "linewidth": 0.72, "alpha": 0.55},
        )
    axes[2].scatter(
        fastest_points.loc[common, "travel_min"],
        fastest_points.loc[common, "energy_kwh"],
        s=22,
        color=CORAL,
        label="Fastest",
        alpha=0.75,
        edgecolor="#ffffff",
        linewidth=0.45,
    )
    axes[2].scatter(
        safe_points.loc[common, "travel_min"],
        safe_points.loc[common, "energy_kwh"],
        s=26,
        color=BLUE,
        label="Safe masked",
        alpha=0.8,
        edgecolor="#ffffff",
        linewidth=0.45,
    )
    axes[2].plot(
        [all_min_t * 0.95, all_max_t * 1.04],
        [all_min_e * 0.95, all_max_e * 1.04],
        color=GRID,
        lw=0.75,
        ls="--",
        alpha=0.55,
    )
    axes[2].set_xlabel("Travel time (min)")
    axes[2].set_ylabel("Energy (kWh)")
    axes[2].grid(color=GRID, linewidth=0.65, alpha=0.78)
    axes[2].legend(frameon=False, loc="upper left")
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)
    axes[2].text(
        0.02,
        0.94,
        f"{int((zone_gain['energy_delta_kwh'] <= 0).sum())}/{len(zone_gain)} origins reduce energy with safe masking.",
        transform=axes[2].transAxes,
        fontsize=7.6,
        color=INK,
        bbox={"facecolor": PAPER, "edgecolor": "none", "alpha": 0.88, "pad": 3.0},
    )

    fig.suptitle("Network-level policy comparison and trajectory movement", fontsize=8.8, y=1.020)
    fig.tight_layout(w_pad=0.55)
    _save(fig, output)


def _figure_route_disagreement(bundle: dict[str, object], output: Path) -> None:
    routes: gpd.GeoDataFrame = bundle["routes"]
    mvi: gpd.GeoDataFrame = bundle["mvi"]
    zones: gpd.GeoDataFrame = bundle["zones"]
    origins: gpd.GeoDataFrame = bundle["origins"]
    chargers: gpd.GeoDataFrame = bundle["chargers"]

    fast = routes.loc[routes["strategy"].eq("fastest_time") & routes["status"].eq("ok")]
    near = routes.loc[routes["strategy"].eq("nearest_charger") & routes["status"].eq("ok")]
    cols = ["zone_id", "geometry", "charger_name", "distance_km", "energy_kwh", "travel_min"]
    fast = fast[cols].rename(
        columns={
            "charger_name": "charger_fast",
            "distance_km": "distance_fast_km",
            "energy_kwh": "energy_fast_kwh",
            "travel_min": "travel_fast_min",
        }
    )
    near = near[cols].rename(
        columns={
            "charger_name": "charger_near",
            "distance_km": "distance_near_km",
            "energy_kwh": "energy_near_kwh",
            "travel_min": "travel_near_min",
        }
    )

    mismatch = fast.merge(near, on="zone_id", suffixes=("_fast", "_near"))
    mismatch = mismatch.loc[mismatch["charger_fast"].astype(str).ne(mismatch["charger_near"].astype(str))]
    if mismatch.empty:
        return

    mismatch = mismatch.sort_values("zone_id")
    mismatch_fast = gpd.GeoDataFrame(
        mismatch[["zone_id", "charger_fast", "distance_fast_km", "energy_fast_kwh", "travel_fast_min"]].copy(),
        geometry=mismatch["geometry_fast"],
        crs=routes.crs,
    )
    mismatch_near = gpd.GeoDataFrame(
        mismatch[["zone_id", "charger_near", "distance_near_km", "energy_near_kwh", "travel_near_min"]].copy(),
        geometry=mismatch["geometry_near"],
        crs=routes.crs,
    )

    union = mismatch_fast.geometry.union_all()
    xmin, ymin, xmax, ymax = union.bounds
    xmin, ymin, xmax, ymax = _pad_bounds((xmin, ymin, xmax, ymax), 0.12)
    mvi_view = mvi.cx[xmin:xmax, ymin:ymax]
    zone_view = zones.cx[xmin:xmax, ymin:ymax]
    origin_view = origins.cx[xmin:xmax, ymin:ymax]
    charger_view = chargers.cx[xmin:xmax, ymin:ymax].copy()

    fig, axes = plt.subplots(1, 2, figsize=(7.35, 2.75), gridspec_kw={"width_ratios": [1.06, 1.06]})

    for ax, data, title, label_col in [
        (axes[0], mismatch_fast, "(a) Network-aware route choices", "charger_fast"),
        (axes[1], mismatch_near, "(b) Nearest-charger policy", "charger_near"),
    ]:
        _draw_bogota_basemap(ax, mvi, zone_view, (xmin, ymin, xmax, ymax), road_color="#65747c", road_alpha=0.27, road_lw=0.065)
        zone_view.boundary.plot(ax=ax, color="#cfd7d9", linewidth=0.18, alpha=0.90)
        for charger_name, group in data.groupby(label_col):
            g = group.copy()
            g.plot(
                ax=ax,
                color=_charger_color(_charger_alias(charger_name)),
                linewidth=1.10,
                alpha=0.85,
                label=_charger_alias(charger_name),
            )
        origin_view.plot(ax=ax, color="#ffffff", edgecolor=INK, linewidth=0.5, markersize=16, zorder=5)
        charger_view["color"] = charger_view["site_name"].map(_charger_color)
        charger_view.plot(
            ax=ax,
            color=charger_view["color"],
            marker="^",
            markersize=86,
            edgecolor="#ffffff",
            linewidth=0.65,
            zorder=6,
        )
        for _, row in charger_view.iterrows():
            ax.annotate(
                _charger_alias(row["site_name"]),
                xy=(row.geometry.x, row.geometry.y),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=7.2,
                fontweight="semibold",
            )
        for _, row in origin_view.iterrows():
            if len(mismatch) <= 6:
                ax.annotate(
                    row["zone_id"],
                    xy=(row.geometry.x, row.geometry.y),
                    xytext=(3, -3),
                    textcoords="offset points",
                    fontsize=6.4,
                    color=INK,
                )

        _clean_axes(ax)
        _panel_title(ax, title)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")
        if label_col == "charger_fast":
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                unique = []
                used = set()
                for h, l in zip(handles, labels):
                    if l in used:
                        continue
                    used.add(l)
                    unique.append((h, l))
                handles, labels = zip(*unique)
                ax.legend(handles, labels, loc="lower left", frameon=False, ncol=1, fontsize=7.4)

    fig.suptitle("Route-level disagreement: safe masked vs. nearest-charger", fontsize=8.8, y=0.990)
    _format_axis_numbers(axes[0])
    _format_axis_numbers(axes[1])
    fig.tight_layout(w_pad=0.65, h_pad=0.4, rect=[0, 0, 1, 0.97])
    _save(fig, output)


def _write_route_disagreement_table(routes: gpd.GeoDataFrame, output: Path) -> None:
    fast = routes.loc[routes["strategy"].eq("fastest_time") & routes["status"].eq("ok")]
    near = routes.loc[routes["strategy"].eq("nearest_charger") & routes["status"].eq("ok")]
    cols = ["zone_id", "charger_name", "distance_km", "energy_kwh", "travel_min"]
    fast = fast[cols].rename(
        columns={
            "charger_name": "charger_fast",
            "distance_km": "distance_fast_km",
            "energy_kwh": "energy_fast_kwh",
            "travel_min": "travel_fast_min",
        }
    )
    near = near[cols].rename(
        columns={
            "charger_name": "charger_near",
            "distance_km": "distance_near_km",
            "energy_kwh": "energy_near_kwh",
            "travel_min": "travel_near_min",
        }
    )

    mismatch = fast.merge(near, on="zone_id", suffixes=("_fast", "_near"))
    mismatch = mismatch.loc[
        mismatch["charger_fast"].astype(str).ne(mismatch["charger_near"].astype(str))
    ].copy()
    if mismatch.empty:
        output.write_text(
            "% Auto-generated from table_seed_route_results.csv\n"
            "\\begin{table*}[tbp]\n"
            "\\centering\n"
            "\\caption{Route-policy disagreement between fastest-time and nearest-charger assignments for all valid mismatched zones.}\n"
            "\\label{tab:route-disagreement}\n"
            "\\small\n"
            "\\setlength{\\tabcolsep}{3.2pt}\n"
            "\\begin{tabular}{lccccccccc}\n"
            "\\toprule\n"
            "UTAM zone & Fastest-time charger & Nearest charger & Fast dist. (km) & Near dist. (km) & "
            "$\\Delta$dist (\\%) & Fast E (kWh) & Near E (kWh) & $\\Delta$E (\\%)\\\\\n"
            "\\midrule\n"
            "\\multicolumn{9}{c}{No mismatched valid zone pairs in this instance.}\\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
            "\\end{table*}\n",
            encoding="utf-8",
        )
        return

    mismatch = mismatch.sort_values("zone_id")
    mismatch["delta_dist_pct"] = (
        (mismatch["distance_near_km"] - mismatch["distance_fast_km"]) / mismatch["distance_fast_km"] * 100.0
    )
    mismatch["delta_energy_pct"] = (
        (mismatch["energy_near_kwh"] - mismatch["energy_fast_kwh"]) / mismatch["energy_fast_kwh"] * 100.0
    )

    rows = []
    for row in mismatch.itertuples():
        rows.append(
            f"{row.zone_id} & {_charger_alias(row.charger_fast)} & {_charger_alias(row.charger_near)} & "
            f"{row.distance_fast_km:.2f} & {row.distance_near_km:.2f} & "
            f"{row.delta_dist_pct:+.1f} & {row.energy_fast_kwh:.2f} & {row.energy_near_kwh:.2f} & "
            f"{row.delta_energy_pct:+.1f} \\\\"
        )

    output.write_text(
        "% Auto-generated from table_seed_route_results.csv\n"
        "\\begin{table*}[tbp]\n"
        "\\centering\n"
        "\\caption{Route-policy disagreement between fastest-time and nearest-charger assignments for all valid mismatched zones.}\n"
        "\\label{tab:route-disagreement}\n"
        "\\small\n"
        "\\setlength{\\tabcolsep}{3.2pt}\n"
        "\\begin{tabular}{lcccccccc}\n"
        "\\toprule\n"
        "UTAM zone & Fastest-time charger & Nearest charger & Fast dist. (km) & Near dist. (km) & "
        "$\\Delta$dist (\\%) & Fast E (kWh) & Near E (kWh) & $\\Delta$E (\\%)\\\\\n"
        "\\midrule\n"
        f"{chr(10).join(rows)}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\par\\smallskip\n"
        "\\footnotesize Distances and energy are route-level seed values. Positive $\\Delta$ values indicate larger distance/energy for the nearest-charger assignment.\n"
        "\\end{table*}\n",
        encoding="utf-8",
    )


def _figure_decision_results(bundle: dict[str, object], output: Path) -> None:
    decision = bundle["decision_summary"].copy()
    if decision.empty:
        return

    scenario_order = ["nominal", "low_soc", "charger_outage", "charging_delay", "compound_stress"]
    scenario_labels = {
        "nominal": "Nom.",
        "low_soc": "Low\nSoC",
        "charger_outage": "Outage",
        "charging_delay": "Delay",
        "compound_stress": "Comp.\nstress",
    }
    policy_labels = {
        "fastest_unmasked": "Fastest unmasked",
        "fastest_feasible": "Fastest feasible",
        "energy_feasible": "Energy feasible",
        "safe_graph_decision": "Safe graph decision",
    }
    colors = {
        "fastest_unmasked": CORAL,
        "fastest_feasible": GREEN,
        "energy_feasible": PURPLE,
        "safe_graph_decision": BLUE,
    }
    policies = [policy for policy in policy_labels if policy in set(decision["policy"])]
    x = np.arange(len(scenario_order))

    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.60), gridspec_kw={"width_ratios": [1.05, 1.05, 1.08]})

    axes[0].set_title("(a) Executable decisions under stress")
    for policy in policies:
        series = (
            decision.loc[decision["policy"].eq(policy)]
            .set_index("scenario")
            .reindex(scenario_order)["valid_rate"]
        )
        axes[0].plot(
            x,
            series * 100.0,
            marker="o",
            linewidth=1.8 if policy == "safe_graph_decision" else 1.15,
            markersize=5.5,
            color=colors[policy],
            label=policy_labels[policy],
        )
    axes[0].set_xticks(x, [scenario_labels[item] for item in scenario_order], rotation=0)
    axes[0].set_ylim(0, 106)
    axes[0].set_ylabel("Valid decisions (%)")
    axes[0].grid(axis="y", color=GRID, linewidth=0.7, alpha=0.75)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(frameon=False, loc="lower left")

    axes[1].set_title("(b) Operational time includes charger waiting")
    for policy in policies:
        series = (
            decision.loc[decision["policy"].eq(policy)]
            .set_index("scenario")
            .reindex(scenario_order)["mean_operational_time_min"]
        )
        axes[1].plot(
            x,
            series,
            marker="o",
            linewidth=1.8 if policy == "safe_graph_decision" else 1.15,
            markersize=5.5,
            color=colors[policy],
            label=policy_labels[policy],
        )
    axes[1].set_xticks(x, [scenario_labels[item] for item in scenario_order], rotation=0)
    axes[1].set_ylabel("Mean operational time (min)")
    axes[1].grid(axis="y", color=GRID, linewidth=0.7, alpha=0.75)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    axes[2].set_title("(c) Diagnostic vs feasible policies")
    heat = (
        decision.pivot_table(index="policy", columns="scenario", values="invalid_decisions")
        .reindex(index=policies, columns=scenario_order)
        .fillna(0.0)
    )
    heat_max = max(1, float(heat.to_numpy().max()))
    image = axes[2].imshow(heat.to_numpy(), cmap="cividis", vmin=0, vmax=heat_max)
    axes[2].set_xticks(x, [scenario_labels[item] for item in scenario_order], rotation=0)
    axes[2].set_yticks(np.arange(len(policies)), [policy_labels[item] for item in policies])
    for row_idx, policy in enumerate(policies):
        for col_idx, scenario in enumerate(scenario_order):
            value = int(heat.loc[policy, scenario])
            text_color = "#ffffff" if value > heat_max * 0.55 else INK
            axes[2].text(col_idx, row_idx, str(value), ha="center", va="center", fontsize=8, color=text_color)
    for spine in axes[2].spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(image, ax=axes[2], fraction=0.046, pad=0.02)
    cbar.set_label("Invalid decisions")

    fig.suptitle("Route-charger decisions under stressed graph states", fontsize=8.6, y=1.010)
    fig.tight_layout(w_pad=0.85)
    _save(fig, output)


def _figure_decision_results_column(bundle: dict[str, object], output: Path) -> None:
    decision = bundle["decision_summary"].copy()
    if decision.empty:
        return

    scenario_order = ["nominal", "low_soc", "charger_outage", "charging_delay", "compound_stress"]
    scenario_labels = {
        "nominal": "Nom.",
        "low_soc": "Low\nSoC",
        "charger_outage": "Chg.\nout.",
        "charging_delay": "Chg.\ndelay",
        "compound_stress": "Comp.\nstress",
    }
    policy_labels = {
        "fastest_unmasked": "Fastest",
        "fastest_feasible": "Fast.\nfeas.",
        "energy_feasible": "Energy\nfeas.",
        "safe_graph_decision": "Safe",
    }
    colors = {
        "fastest_unmasked": CORAL,
        "fastest_feasible": GREEN,
        "energy_feasible": PURPLE,
        "safe_graph_decision": BLUE,
    }
    policies = [policy for policy in policy_labels if policy in set(decision["policy"])]
    x = np.arange(len(scenario_order))

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(3.55, 6.65),
        gridspec_kw={"height_ratios": [1.05, 1.0, 1.18]},
    )

    axes[0].set_title("(a) Executable decisions under stress", loc="left", fontsize=8.7)
    for policy in policies:
        series = (
            decision.loc[decision["policy"].eq(policy)]
            .set_index("scenario")
            .reindex(scenario_order)["valid_rate"]
        )
        axes[0].plot(
            x,
            series * 100.0,
            marker="o",
            linewidth=1.55 if policy == "safe_graph_decision" else 1.0,
            markersize=4.4,
            color=colors[policy],
            label=policy_labels[policy],
        )
    axes[0].set_xticks(x, [scenario_labels[item] for item in scenario_order])
    axes[0].set_ylim(0, 106)
    axes[0].set_ylabel("Valid (%)")
    axes[0].grid(axis="y", color=GRID, linewidth=0.6, alpha=0.75)
    axes[0].legend(frameon=False, loc="lower left", ncol=2, fontsize=6.8)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].set_title("(b) Operational time with charging delay", loc="left", fontsize=8.7)
    for policy in policies:
        series = (
            decision.loc[decision["policy"].eq(policy)]
            .set_index("scenario")
            .reindex(scenario_order)["mean_operational_time_min"]
        )
        axes[1].plot(
            x,
            series,
            marker="o",
            linewidth=1.55 if policy == "safe_graph_decision" else 1.0,
            markersize=4.4,
            color=colors[policy],
        )
    axes[1].set_xticks(x, [scenario_labels[item] for item in scenario_order])
    axes[1].set_ylabel("Time (min)")
    axes[1].grid(axis="y", color=GRID, linewidth=0.6, alpha=0.75)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    axes[2].set_title("(c) Diagnostic vs feasible policies", loc="left", fontsize=8.7)
    heat = (
        decision.pivot_table(index="policy", columns="scenario", values="invalid_decisions")
        .reindex(index=policies, columns=scenario_order)
        .fillna(0.0)
    )
    heat_max = max(1, float(heat.to_numpy().max()))
    image = axes[2].imshow(heat.to_numpy(), cmap="cividis", vmin=0, vmax=heat_max, aspect="auto")
    axes[2].set_xticks(x, [scenario_labels[item] for item in scenario_order])
    axes[2].set_yticks(np.arange(len(policies)), [policy_labels[item] for item in policies])
    for row_idx, policy in enumerate(policies):
        for col_idx, scenario in enumerate(scenario_order):
            value = int(heat.loc[policy, scenario])
            text_color = "#ffffff" if value > heat_max * 0.55 else INK
            axes[2].text(col_idx, row_idx, str(value), ha="center", va="center", fontsize=6.9, color=text_color)
    for spine in axes[2].spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(image, ax=axes[2], fraction=0.046, pad=0.02)
    cbar.set_label("Invalid", fontsize=7.2)
    cbar.ax.tick_params(labelsize=6.8)

    fig.suptitle("Route-charger decisions under stressed graph states", fontsize=9.2, y=0.995)
    fig.tight_layout(h_pad=1.05, rect=[0, 0, 1, 0.975])
    _save(fig, output)


def _figure_monte_carlo_ablation(bundle: dict[str, object], output: Path) -> None:
    monte_carlo = bundle["monte_carlo_summary"].copy()
    criticality = bundle["charger_criticality"].copy()
    if monte_carlo.empty:
        return

    policy_order = [
        "fastest_unmasked",
        "battery_mask_only",
        "availability_mask_only",
        "fastest_feasible",
        "energy_feasible",
        "safe_graph_decision",
    ]
    policy_labels = {
        "fastest_unmasked": "Unmasked",
        "battery_mask_only": "Battery",
        "availability_mask_only": "Avail.",
        "fastest_feasible": "Fast-feas.",
        "energy_feasible": "Energy-feas.",
        "safe_graph_decision": "Safe",
    }
    policy_colors = {
        "fastest_unmasked": CORAL,
        "battery_mask_only": SAND,
        "availability_mask_only": PALE_STEEL,
        "fastest_feasible": GREEN,
        "energy_feasible": PURPLE,
        "safe_graph_decision": BLUE,
    }
    monte_carlo = monte_carlo.loc[monte_carlo["policy"].isin(policy_order)].copy()
    monte_carlo["order"] = monte_carlo["policy"].map({name: idx for idx, name in enumerate(policy_order)})
    monte_carlo = monte_carlo.sort_values("order")

    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.60), gridspec_kw={"width_ratios": [1.0, 1.08, 1.05]})
    x = np.arange(len(monte_carlo))
    colors = [policy_colors[name] for name in monte_carlo["policy"]]

    axes[0].set_title("(a) Valid decisions under random states", loc="left", fontsize=8.4)
    axes[0].plot(x, monte_carlo["valid_rate"] * 100.0, color=INK, linewidth=1.1, alpha=0.52)
    axes[0].scatter(x, monte_carlo["valid_rate"] * 100.0, s=96, color=colors, edgecolor="#ffffff", linewidth=0.7, zorder=3)
    axes[0].set_xticks(x, [policy_labels[name] for name in monte_carlo["policy"]], rotation=28, ha="right")
    axes[0].tick_params(axis="x", labelsize=6.7)
    axes[0].set_ylabel("Valid decisions (%)")
    axes[0].set_ylim(0, 105.0)
    axes[0].grid(axis="y", color=GRID, linewidth=0.7, alpha=0.75)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    for xpos, row in zip(x, monte_carlo.itertuples()):
        axes[0].text(
            xpos,
            row.valid_rate * 100 + 1.2,
            f"{row.valid_rate * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
        axes[0].text(
            xpos,
            5.0,
            f"{row.invalid_decisions_per_state:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.4,
            color="#4f565a",
        )

    axes[1].set_title("(b) Operational-time trade-off", loc="left", fontsize=8.4)
    axes[1].vlines(x, monte_carlo["mean_operational_time_min"], monte_carlo["p95_operational_time_min"], color=GRID, linewidth=2.4, zorder=1)
    axes[1].scatter(x, monte_carlo["mean_operational_time_min"], s=78, color=STEEL, edgecolor="#ffffff", linewidth=0.7, label="Mean", zorder=3)
    axes[1].scatter(x, monte_carlo["p95_operational_time_min"], s=78, color=RED, edgecolor="#ffffff", linewidth=0.7, label="P95", zorder=3)
    axes[1].set_xticks(x, [policy_labels[name] for name in monte_carlo["policy"]], rotation=28, ha="right")
    axes[1].tick_params(axis="x", labelsize=6.7)
    axes[1].set_ylabel("Operational time (min)")
    axes[1].legend(frameon=False, loc="upper right")
    axes[1].grid(axis="y", color=GRID, linewidth=0.7, alpha=0.75)
    for spine in ["top", "right", "left"]:
        axes[1].spines[spine].set_visible(False)
    for xpos, value in zip(x, monte_carlo["mean_operational_time_min"]):
        axes[1].text(xpos, value + 0.65, f"{value:.1f}", ha="center", fontsize=7.3)

    axes[2].set_title("(c) Charger-removal criticality", loc="left", fontsize=8.4)
    if not criticality.empty:
        criticality["removed_charger"] = criticality["removed_charger"].fillna("None")
        criticality = criticality.loc[criticality["removed_charger"].ne("None")].copy()
        criticality = criticality.sort_values("delta_travel_min", ascending=True)
        labels = criticality["removed_charger"].map(_charger_alias)
        y = np.arange(len(criticality))
        axes[2].hlines(y, 0, criticality["delta_travel_min"], color=BLUE, linewidth=2.0, alpha=0.72)
        axes[2].scatter(criticality["delta_travel_min"], y, s=86, color=BLUE, edgecolor="#ffffff", linewidth=0.7, zorder=3)
        axes[2].set_yticks(y, labels)
        for y_pos, value in enumerate(criticality["delta_travel_min"]):
            axes[2].text(value + 0.05, y_pos, f"+{value:.2f}", va="center", fontsize=7.6)
        axes[2].set_xlabel("Mean travel increase if removed (min)")
        axes[2].set_xlim(0, max(3.5, float(criticality["delta_travel_min"].max()) * 1.22))
        axes[2].grid(axis="x", color=GRID, linewidth=0.7, alpha=0.75)
        for spine in ["top", "right", "left"]:
            axes[2].spines[spine].set_visible(False)
    else:
        axes[2].axis("off")

    fig.suptitle("Ablation and infrastructure-criticality tests for the graph decision layer", fontsize=8.8, y=1.020)
    fig.tight_layout(w_pad=0.75)
    _save(fig, output)


def _figure_monte_carlo_ablation_column(bundle: dict[str, object], output: Path) -> None:
    monte_carlo = bundle["monte_carlo_summary"].copy()
    criticality = bundle["charger_criticality"].copy()
    if monte_carlo.empty:
        return

    policy_order = [
        "fastest_unmasked",
        "battery_mask_only",
        "availability_mask_only",
        "fastest_feasible",
        "energy_feasible",
        "safe_graph_decision",
    ]
    policy_labels = {
        "fastest_unmasked": "Fastest",
        "battery_mask_only": "Batt.",
        "availability_mask_only": "Avail.",
        "fastest_feasible": "Fast.\nfeas.",
        "energy_feasible": "Energy\nfeas.",
        "safe_graph_decision": "Safe",
    }
    policy_colors = {
        "fastest_unmasked": CORAL,
        "battery_mask_only": SAND,
        "availability_mask_only": PALE_STEEL,
        "fastest_feasible": GREEN,
        "energy_feasible": PURPLE,
        "safe_graph_decision": BLUE,
    }
    monte_carlo = monte_carlo.loc[monte_carlo["policy"].isin(policy_order)].copy()
    monte_carlo["order"] = monte_carlo["policy"].map({name: idx for idx, name in enumerate(policy_order)})
    monte_carlo = monte_carlo.sort_values("order")
    x = np.arange(len(monte_carlo))
    colors = [policy_colors[name] for name in monte_carlo["policy"]]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(3.55, 6.25),
        gridspec_kw={"height_ratios": [1.05, 1.0, 0.92]},
    )

    axes[0].set_title("(a) Randomized states validate masking", loc="left", fontsize=8.7)
    axes[0].plot(x, monte_carlo["valid_rate"] * 100.0, color=INK, linewidth=0.9, alpha=0.48)
    axes[0].scatter(x, monte_carlo["valid_rate"] * 100.0, s=58, color=colors, edgecolor="#ffffff", linewidth=0.6, zorder=3)
    axes[0].set_xticks(x, [policy_labels[name] for name in monte_carlo["policy"]])
    axes[0].set_ylabel("Valid (%)")
    axes[0].set_ylim(0, 105.0)
    axes[0].grid(axis="y", color=GRID, linewidth=0.6, alpha=0.75)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    for xpos, row in zip(x, monte_carlo.itertuples()):
        axes[0].text(xpos, row.valid_rate * 100 + 1.2, f"{row.valid_rate * 100:.1f}%", ha="center", va="bottom", fontsize=6.7)
        axes[0].text(xpos, 5.0, f"{row.invalid_decisions_per_state:.2f}", ha="center", va="bottom", fontsize=6.4, color="#4f565a")
    axes[0].text(0.02, 0.08, "invalid/state", transform=axes[0].transAxes, fontsize=6.5, color="#4f565a")

    axes[1].set_title("(b) Waiting-aware scoring changes time tails", loc="left", fontsize=8.7)
    axes[1].vlines(x, monte_carlo["mean_operational_time_min"], monte_carlo["p95_operational_time_min"], color=GRID, linewidth=1.9, zorder=1)
    axes[1].scatter(x, monte_carlo["mean_operational_time_min"], s=48, color=STEEL, edgecolor="#ffffff", linewidth=0.6, label="Mean", zorder=3)
    axes[1].scatter(x, monte_carlo["p95_operational_time_min"], s=48, color=RED, edgecolor="#ffffff", linewidth=0.6, label="P95", zorder=3)
    axes[1].set_xticks(x, [policy_labels[name] for name in monte_carlo["policy"]])
    axes[1].set_ylabel("Time (min)")
    axes[1].legend(frameon=False, loc="upper right", fontsize=6.8)
    axes[1].grid(axis="y", color=GRID, linewidth=0.6, alpha=0.75)
    for spine in ["top", "right", "left"]:
        axes[1].spines[spine].set_visible(False)

    axes[2].set_title("(c) Charger-removal criticality", loc="left", fontsize=8.7)
    if not criticality.empty:
        criticality["removed_charger"] = criticality["removed_charger"].fillna("None")
        criticality = criticality.loc[criticality["removed_charger"].ne("None")].copy()
        criticality = criticality.sort_values("delta_travel_min", ascending=True)
        labels = criticality["removed_charger"].map(_charger_alias)
        y = np.arange(len(criticality))
        axes[2].hlines(y, 0, criticality["delta_travel_min"], color=BLUE, linewidth=1.5, alpha=0.72)
        axes[2].scatter(criticality["delta_travel_min"], y, s=50, color=BLUE, edgecolor="#ffffff", linewidth=0.6, zorder=3)
        axes[2].set_yticks(y, labels)
        for y_pos, value in enumerate(criticality["delta_travel_min"]):
            axes[2].text(value + 0.05, y_pos, f"+{value:.2f}", va="center", fontsize=6.8)
        axes[2].set_xlabel("Mean travel increase if removed (min)")
        axes[2].set_xlim(0, max(3.5, float(criticality["delta_travel_min"].max()) * 1.22))
        axes[2].grid(axis="x", color=GRID, linewidth=0.6, alpha=0.75)
        for spine in ["top", "right", "left"]:
            axes[2].spines[spine].set_visible(False)
    else:
        axes[2].axis("off")

    fig.suptitle("Monte Carlo ablation and charger-node criticality", fontsize=9.2, y=0.995)
    fig.tight_layout(h_pad=1.05, rect=[0, 0, 1, 0.975])
    _save(fig, output)


def _write_generated_tex(bundle: dict[str, object], output: Path) -> None:
    graph = bundle["graph_metrics"]
    summary = bundle["route_summary"].copy()
    mvi_summary = bundle["mvi_summary"]
    dependency_table = bundle["charger_dependency"].copy()
    robustness = bundle["robustness"].copy()
    decision_summary = bundle["decision_summary"].copy()
    monte_carlo = bundle["monte_carlo_summary"].copy()

    nodes = int(_metric(graph, "nodes"))
    edges = int(_metric(graph, "directed_edges"))
    ways = int(_metric(graph, "osm_input_ways"))
    total_directed_km = _metric(graph, "total_directed_length_km")
    mvi_segments = int(_metric(mvi_summary, "segments"))
    mvi_km = _metric(mvi_summary, "total_length_km")
    origins = int(_metric(graph, "snapped_origin_zones"))
    chargers = int(_metric(graph, "snapped_chargers"))

    labels = {
        "shortest_distance": "Shortest distance",
        "fastest_time": "Fastest time",
        "energy_aware": "Energy aware",
        "nearest_charger": "Nearest charger",
        "safe_masked_policy": "Safe masked policy",
    }
    summary["label"] = summary["strategy"].map(labels)
    fastest = summary.loc[summary["strategy"].eq("fastest_time")].iloc[0]
    energy = summary.loc[summary["strategy"].eq("energy_aware")].iloc[0]
    safe = summary.loc[summary["strategy"].eq("safe_masked_policy")].iloc[0] if "safe_masked_policy" in set(summary["strategy"]) else energy
    shortest = summary.loc[summary["strategy"].eq("shortest_distance")].iloc[0]
    energy_delta = (safe["mean_energy_kwh"] / fastest["mean_energy_kwh"] - 1.0) * 100.0
    time_delta = (safe["mean_travel_min"] / fastest["mean_travel_min"] - 1.0) * 100.0

    result_rows = []
    result_order = [
        strategy
        for strategy in ["shortest_distance", "fastest_time", "energy_aware", "nearest_charger", "safe_masked_policy"]
        if strategy in set(summary["strategy"])
    ]
    for strategy in result_order:
        row = summary.loc[summary["strategy"].eq(strategy)].iloc[0]
        result_rows.append(
            f"{labels[strategy]} & {int(row['routes'])} & {row['mean_distance_km']:.2f} & "
            f"{row['mean_travel_min']:.2f} & {row['mean_peak_travel_min']:.2f} & "
            f"{row['mean_energy_kwh']:.2f} & {row['min_soc_margin_fraction']:.3f} \\\\"
        )

    dep_rows = []
    dependency_strategy = "safe_masked_policy" if "safe_masked_policy" in set(dependency_table["strategy"]) else "energy_aware"
    dependency = dependency_table.loc[lambda df: df["strategy"].eq(dependency_strategy)].copy()
    for row in dependency.sort_values("routes", ascending=False).itertuples():
        dep_rows.append(f"{_charger_alias(row.charger_name)} & {int(row.routes)} & {row.mean_travel_min:.2f} & {row.mean_energy_kwh:.2f} \\\\")

    scenario_labels = {
        "nominal_soc": "Nominal SoC",
        "moderate_low_soc": "Moderate low SoC",
        "low_soc": "Low SoC",
        "very_low_soc": "Very low SoC",
        "dominant_charger_outage": "Dominant charger outage",
    }
    robustness_rows = []
    for row in robustness.itertuples():
        robustness_rows.append(
            f"{scenario_labels.get(row.scenario, row.scenario)} & {row.initial_soc_fraction:.2f} & "
            f"{int(row.feasible_origins)}/{int(row.origins)} & {row.mean_masked_actions:.1f} & "
            f"{row.mean_travel_min:.2f} & {row.mean_energy_kwh:.2f} \\\\"
        )
    policy_labels = {
        "fastest_unmasked": "Fastest unmasked",
        "energy_unmasked": "Energy unmasked",
        "nearest_route_unmasked": "Nearest-route unmasked",
        "fastest_feasible": "Fastest feasible",
        "energy_feasible": "Energy feasible",
        "nearest_available": "Nearest available",
        "safe_no_wait": "Safe no-wait",
        "safe_graph_decision": "Safe graph decision",
    }
    decision_scenario_labels = {
        "nominal": "Nominal",
        "low_soc": "Low SoC",
        "charger_outage": "Charger outage",
        "charging_delay": "Charging delay",
        "compound_stress": "Compound stress",
    }
    decision_scenario_order = ["nominal", "low_soc", "charger_outage", "charging_delay", "compound_stress"]
    decision_rows = []
    decision_policy_order = [
        "fastest_unmasked",
        "fastest_feasible",
        "energy_feasible",
        "nearest_available",
        "safe_no_wait",
        "safe_graph_decision",
    ]
    decision_view = decision_summary.loc[decision_summary["policy"].isin(decision_policy_order)].copy()
    decision_view["policy_order"] = decision_view["policy"].map(
        {name: idx for idx, name in enumerate(decision_policy_order)}
    )
    decision_view["scenario_order"] = decision_view["scenario"].map(
        {name: idx for idx, name in enumerate(decision_scenario_order)}
    )
    decision_view = decision_view.sort_values(["scenario_order", "policy_order"])
    for row in decision_view.itertuples():
        decision_rows.append(
            f"{decision_scenario_labels.get(row.scenario, row.scenario)} & {policy_labels.get(row.policy, row.policy)} & "
            f"{int(row.valid_decisions)}/{int(row.decisions)} & {int(row.invalid_decisions)} & "
            f"{row.mean_operational_time_min:.2f} & {row.mean_waiting_min:.2f} & "
            f"{row.mean_energy_kwh:.2f} & {row.mean_masked_feasible_actions:.1f} \\\\"
        )

    monte_carlo_labels = {
        "fastest_unmasked": "Fastest unmasked",
        "battery_mask_only": "Battery mask only",
        "availability_mask_only": "Availability mask only",
        "fastest_feasible": "Fastest feasible",
        "energy_feasible": "Energy feasible",
        "nearest_available": "Nearest available",
        "safe_no_wait": "Safe no-wait",
        "safe_graph_decision": "Safe graph decision",
    }
    monte_carlo_order = {
        "fastest_unmasked": 0,
        "battery_mask_only": 1,
        "availability_mask_only": 2,
        "fastest_feasible": 3,
        "energy_feasible": 4,
        "nearest_available": 5,
        "safe_no_wait": 6,
        "safe_graph_decision": 7,
    }
    monte_carlo_rows = []
    if not monte_carlo.empty:
        monte_carlo["order"] = monte_carlo["policy"].map(monte_carlo_order)
        monte_carlo = monte_carlo.sort_values("order")
        for row in monte_carlo.itertuples():
            monte_carlo_rows.append(
                f"{monte_carlo_labels.get(row.policy, row.policy)} & {row.valid_rate * 100:.1f} & "
                f"{row.invalid_decisions_per_state:.2f} & {row.mean_operational_time_min:.2f} & "
                f"{row.p95_operational_time_min:.2f} & {row.mean_waiting_min:.2f} & "
                f"{row.mean_energy_kwh:.2f} & {row.p05_soc_margin_fraction:.3f} \\\\"
            )
    monte_carlo_states = int(monte_carlo["states"].iloc[0]) if not monte_carlo.empty else 0

    route_text = rf"""
% Auto-generated by scripts/06_build_plot_support_assets.py
The implemented Bogot\'a electric-freight graph-decision experiment combines the official Malla Vial Integral with an operational OpenStreetMap road graph. The official layer contains {mvi_segments:,} road segments and {mvi_km:,.0f} km of centerline length. The routable graph contains {nodes:,} nodes, {edges:,} directed edges, and {total_directed_km:,.0f} directed km derived from {ways:,} OSM road ways. The experiment snaps {origins} freight-priority UTAM origins and {chargers} public fast-charging sites to the graph.

\begin{{table*}}[tbp]
\centering
\caption{{Implemented routing baselines for the Bogot\'a electric-freight graph-decision experiment.}}
\label{{tab:seed-results}}
\small
\setlength{{\tabcolsep}}{{5.0pt}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
Objective & Routes & Dist. & Travel & Peak & Energy & Min. SoC \\
\midrule
{chr(10).join(result_rows)}
\bottomrule
\end{{tabular}}
\par\smallskip
\footnotesize Dist. is reported in km; travel and peak travel in min; energy in kWh; SoC margin as a fraction.
\end{{table*}}

Relative to the fastest-time baseline, the safe masked policy changes mean energy use by {energy_delta:.1f}\% and mean travel time by +{time_delta:.1f}\%. The shortest-distance baseline is nearly identical in distance to the safe masked policy in this seed instance ({shortest['mean_distance_km']:.2f} km versus {safe['mean_distance_km']:.2f} km), but the comparison remains useful because the safe decision layer is the extensible component for battery, charger, service-access, and regulation-aware feasibility masks.
""".strip()

    decision_text = rf"""
% Auto-generated by scripts/06_build_plot_support_assets.py
\begin{{table*}}[tbp]
\centering
\caption{{Operational decision-layer results by scenario and policy under graph-state perturbations.}}
\label{{tab:decision-layer-results}}
\footnotesize
\setlength{{\tabcolsep}}{{4.0pt}}
\begin{{tabular}}{{llrrrrrr}}
\toprule
Scenario & Policy & Valid/Total & Invalid & Op. time (min) & Waiting (min) & Energy (kWh) & Feasible actions \\
\midrule
{chr(10).join(decision_rows)}
\bottomrule
\end{{tabular}}
\par\smallskip
\footnotesize Values are shown per scenario and policy. Op. time and Waiting are in min; Energy is in kWh. Feasible actions is the mean number of candidate actions passing the safety mask (or all actions when a policy is unmasked).
\end{{table*}}
""".strip()

    monte_carlo_text = rf"""
% Auto-generated by scripts/06_build_plot_support_assets.py
\begin{{table*}}[tbp]
\centering
\caption{{Monte Carlo ablation of the graph decision layer under random SoC, traffic, charger-outage, and waiting-time states.}}
\label{{tab:monte-carlo-ablation}}
\footnotesize
\setlength{{\tabcolsep}}{{4.0pt}}
\begin{{tabular}}{{lrrrrrrr}}
\toprule
Policy & Valid & Invalid/state & Op. time & P95 time & Wait & Energy & P05 SoC \\
\midrule
{chr(10).join(monte_carlo_rows)}
\bottomrule
\end{{tabular}}
\par\smallskip
\footnotesize Valid is reported as a percentage across {monte_carlo_states} random graph states; Op. time, P95 time, and Wait are in min; Energy is in kWh; P05 SoC is the fifth percentile of the post-action SoC margin.
\end{{table*}}
    """.strip()
    output.write_text(route_text + "\n", encoding="utf-8")
    _write_route_disagreement_table(bundle["routes"], output.parent / "generated_route_disagreement.tex")
    (output.parent / "generated_decision_results.tex").write_text(decision_text + "\n", encoding="utf-8")
    (output.parent / "generated_monte_carlo.tex").write_text(monte_carlo_text + "\n", encoding="utf-8")


def _write_highlights(output: Path) -> None:
    output.write_text(
        "\n".join(
            [
                "A battery- and charger-safe graph decision framework is developed for electric urban freight charger access in Bogota.",
                "The graph experiment integrates 136,957 official road segments with a 401,053-node routable graph.",
                "Twenty-four freight-priority UTAM origins are evaluated against five public fast-charging sites.",
                "A feasibility mask removes actions that violate battery, charger-access, and availability constraints.",
                "Operational decision states compare diagnostic unmasked policies with fair feasible baselines.",
                "Monte Carlo ablations quantify safety-mask, availability-mask, and waiting-awareness effects.",
                "Official PM2.5 and anonymized operating records ground the air-quality, cost, and CO2e layers.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    cfg = load_config()
    _set_style()
    bundle = _load_bundle(cfg)

    figures_dir = ROOT / cfg["paths"]["figures_dir"]
    _figure_freight_context(bundle, figures_dir / "fig_00_air_quality_freight_context")
    _figure_workflow(bundle, figures_dir / "fig_01_reproducible_case_pipeline")
    _figure_decision_layer(bundle, figures_dir / "fig_02_safe_graph_decision_layer")
    _figure_malla_diagnostics(bundle, figures_dir / "fig_02_official_malla_diagnostics")
    _figure_route_geography(bundle, figures_dir / "fig_03_route_geography_dependency")
    _figure_tradeoff(bundle, figures_dir / "fig_04_energy_time_frontier")
    _figure_route_disagreement(bundle, figures_dir / "fig_05_route_policy_disagreement")
    _figure_decision_results(bundle, figures_dir / "fig_05_graph_decision_layer_results")
    _figure_decision_results_column(bundle, figures_dir / "fig_05_graph_decision_layer_results_column")
    _figure_monte_carlo_ablation(bundle, figures_dir / "fig_06_monte_carlo_ablation_criticality")
    _figure_monte_carlo_ablation_column(bundle, figures_dir / "fig_06_monte_carlo_ablation_criticality_column")

    _write_generated_tex(bundle, ROOT / "paper" / "article" / "generated_results.tex")
    _write_highlights(ROOT / "paper" / "article" / "highlights.txt")

    for name in [
        "fig_00_air_quality_freight_context",
        "fig_01_reproducible_case_pipeline",
        "fig_02_safe_graph_decision_layer",
        "fig_02_official_malla_diagnostics",
        "fig_03_route_geography_dependency",
        "fig_04_energy_time_frontier",
        "fig_05_route_policy_disagreement",
        "fig_05_graph_decision_layer_results",
        "fig_05_graph_decision_layer_results_column",
        "fig_06_monte_carlo_ablation_criticality",
        "fig_06_monte_carlo_ablation_criticality_column",
    ]:
        print(f"Saved {figures_dir / (name + '.png')} and .pdf")
    print("Updated generated result snippets and highlights.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
