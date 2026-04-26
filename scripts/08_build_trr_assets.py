from __future__ import annotations

from pathlib import Path
import importlib.util
import sys

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
import numpy as np
import pandas as pd
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402


def _load_plot_support_module():
    module_path = ROOT / "scripts" / "06_build_plot_support_assets.py"
    spec = importlib.util.spec_from_file_location("plot_support_assets", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EA = _load_plot_support_module()

INK = "#20323c"
MUTED = "#66747b"
GRID = "#d8dee3"
PAPER = "#ffffff"
ROAD = "#87939a"
BLUE = "#24536a"
GREEN = "#3f7f6f"
ORANGE = "#b8782b"
RED = "#a64a3d"
PURPLE = "#8063a8"
STEEL = "#566673"
YELLOW = "#c69214"
PALE = "#edf1f3"

POLICY_LABELS = {
    "fastest_unmasked": "Fastest\nunmasked",
    "energy_unmasked": "Energy\nunmasked",
    "nearest_route_unmasked": "Nearest-route\nunmasked",
    "fastest_feasible": "Fastest\nfeasible",
    "energy_feasible": "Energy\nfeasible",
    "nearest_available": "Nearest\navailable",
    "safe_graph_decision": "Safe graph\ndecision",
    "battery_mask_only": "Battery\nmask",
    "availability_mask_only": "Availability\nmask",
    "safe_no_wait": "Safe\nno wait",
}

SCENARIO_LABELS = {
    "nominal": "Nominal",
    "low_soc": "Low SoC",
    "charger_outage": "Charger\noutage",
    "charging_delay": "Charging\ndelay",
    "compound_stress": "Compound\nstress",
}


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.2,
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.titlesize": 8.0,
            "axes.titleweight": "semibold",
            "axes.labelsize": 7.0,
            "axes.linewidth": 0.65,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "legend.fontsize": 6.2,
            "legend.frameon": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.55,
            "grid.alpha": 0.72,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(output.with_suffix(".png"), dpi=360, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def _clean_map(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _despine(ax: plt.Axes, grid_axis: str = "y") -> None:
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    if grid_axis == "x":
        ax.grid(axis="x", color=GRID, linewidth=0.55, alpha=0.72)
        ax.grid(axis="y", visible=False)
    else:
        ax.grid(axis="y", color=GRID, linewidth=0.55, alpha=0.72)
        ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)


def _truck_marker() -> MplPath:
    verts = [
        (-1.00, -0.42),
        (0.25, -0.42),
        (0.25, -0.15),
        (0.70, -0.15),
        (0.98, 0.12),
        (0.98, 0.42),
        (-1.00, 0.42),
        (-1.00, -0.42),
        (-0.70, -0.42),
        (-0.60, -0.60),
        (-0.44, -0.42),
        (0.48, -0.42),
        (0.58, -0.60),
        (0.74, -0.42),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.LINETO,
        MplPath.LINETO,
        MplPath.LINETO,
        MplPath.LINETO,
        MplPath.LINETO,
        MplPath.CLOSEPOLY,
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.LINETO,
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.LINETO,
    ]
    return MplPath(verts, codes)


TRUCK_MARKER = _truck_marker()


def _draw_truck(ax: plt.Axes, x: float, y: float, scale: float, color: str, *, transform=None, zorder: int = 20) -> None:
    trans = transform or ax.transAxes
    ax.add_patch(
        Rectangle(
            (x, y),
            1.45 * scale,
            0.58 * scale,
            transform=trans,
            facecolor=color,
            edgecolor=INK,
            linewidth=0.55,
            zorder=zorder,
        )
    )
    ax.add_patch(
        Rectangle(
            (x + 1.45 * scale, y + 0.12 * scale),
            0.58 * scale,
            0.46 * scale,
            transform=trans,
            facecolor=color,
            edgecolor=INK,
            linewidth=0.55,
            zorder=zorder,
        )
    )
    ax.add_patch(
        Polygon(
            [
                (x + 1.90 * scale, y + 0.58 * scale),
                (x + 2.18 * scale, y + 0.38 * scale),
                (x + 2.03 * scale, y + 0.12 * scale),
                (x + 1.45 * scale, y + 0.12 * scale),
            ],
            closed=True,
            transform=trans,
            facecolor=color,
            edgecolor=INK,
            linewidth=0.55,
            zorder=zorder,
        )
    )
    for wheel_x in (x + 0.42 * scale, x + 1.62 * scale):
        ax.add_patch(Circle((wheel_x, y - 0.02 * scale), 0.14 * scale, transform=trans, facecolor=INK, edgecolor=PAPER, linewidth=0.35, zorder=zorder + 1))


def _draw_topdown_truck(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    color: str,
    *,
    transform=None,
    zorder: int = 20,
    alpha: float = 1.0,
) -> None:
    """Draw a reproducible top-down freight-truck icon in axis coordinates."""
    trans = transform or ax.transAxes
    trailer_w = 0.62 * w
    cab_w = 0.30 * w
    gap = 0.025 * w
    trailer = FancyBboxPatch(
        (x, y),
        trailer_w,
        h,
        boxstyle=f"round,pad=0,rounding_size={0.06 * h}",
        transform=trans,
        facecolor="#cfd9d6",
        edgecolor="#6f7d7e",
        linewidth=0.55,
        alpha=alpha,
        zorder=zorder,
    )
    cab = FancyBboxPatch(
        (x + trailer_w + gap, y + 0.09 * h),
        cab_w,
        0.82 * h,
        boxstyle=f"round,pad=0,rounding_size={0.14 * h}",
        transform=trans,
        facecolor=color,
        edgecolor=INK,
        linewidth=0.55,
        alpha=alpha,
        zorder=zorder + 1,
    )
    ax.add_patch(trailer)
    ax.add_patch(cab)
    ax.add_patch(
        Rectangle(
            (x + trailer_w + gap + 0.10 * cab_w, y + 0.24 * h),
            0.30 * cab_w,
            0.52 * h,
            transform=trans,
            facecolor="#d9eef2",
            edgecolor="none",
            alpha=0.80 * alpha,
            zorder=zorder + 2,
        )
    )
    ax.add_patch(
        Rectangle(
            (x + trailer_w + gap + 0.56 * cab_w, y + 0.27 * h),
            0.12 * cab_w,
            0.46 * h,
            transform=trans,
            facecolor="#f7cf56",
            edgecolor="none",
            alpha=0.90 * alpha,
            zorder=zorder + 2,
        )
    )
    for wx in (x + 0.12 * w, x + 0.49 * w, x + 0.70 * w):
        for wy in (y - 0.08 * h, y + 0.93 * h):
            ax.add_patch(
                Rectangle(
                    (wx, wy),
                    0.105 * w,
                    0.15 * h,
                    transform=trans,
                    facecolor=INK,
                    edgecolor=PAPER,
                    linewidth=0.25,
                    alpha=0.85 * alpha,
                    zorder=zorder + 3,
                )
            )
    ax.text(
        x + 0.42 * w,
        y + 0.50 * h,
        "EV",
        transform=trans,
        ha="center",
        va="center",
        fontsize=4.9,
        color=GREEN,
        fontweight="bold",
        alpha=alpha,
        zorder=zorder + 4,
    )


def _draw_topdown_car(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    color: str,
    *,
    transform=None,
    zorder: int = 18,
    alpha: float = 1.0,
) -> None:
    trans = transform or ax.transAxes
    body = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={0.18 * h}",
        transform=trans,
        facecolor=color,
        edgecolor=INK,
        linewidth=0.45,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(body)
    for xx in (x + 0.22 * w, x + 0.58 * w):
        ax.add_patch(
            Rectangle(
                (xx, y + 0.18 * h),
                0.18 * w,
                0.64 * h,
                transform=trans,
                facecolor="#9fc2d0",
                edgecolor="none",
                alpha=0.75 * alpha,
                zorder=zorder + 1,
            )
        )
    for wx in (x + 0.12 * w, x + 0.76 * w):
        for wy in (y - 0.07 * h, y + 0.93 * h):
            ax.add_patch(
                Rectangle(
                    (wx, wy),
                    0.12 * w,
                    0.15 * h,
                    transform=trans,
                    facecolor=INK,
                    edgecolor="none",
                    alpha=0.72 * alpha,
                    zorder=zorder + 2,
                )
            )


def _charger_alias(name: object) -> str:
    return EA._charger_alias(name)


def _charger_color(name: object) -> str:
    return EA._charger_color(name)


def _load_bundle() -> dict[str, object]:
    cfg = load_config()
    return EA._load_bundle(cfg)


def _metric(metrics: pd.DataFrame, name: str) -> float:
    return EA._metric(metrics, name)


def _figure_layered_workflow(bundle: dict[str, object], output: Path) -> None:
    graph = bundle["graph_metrics"]
    mvi_summary = bundle["mvi_summary"]
    zones: gpd.GeoDataFrame = bundle["zones"]
    origins: gpd.GeoDataFrame = bundle["origins"]
    chargers: gpd.GeoDataFrame = bundle["chargers"]
    routes: gpd.GeoDataFrame = bundle["routes"]
    mvi: gpd.GeoDataFrame = bundle["mvi"]
    candidates: pd.DataFrame = bundle["candidate_actions"]

    safe_routes = routes.loc[routes["strategy"].eq("safe_masked_policy")].copy()
    if safe_routes.empty:
        safe_routes = routes.loc[routes["strategy"].eq("energy_aware")].copy()
    bounds = EA._pad_bounds(tuple(safe_routes.total_bounds), 0.22)
    xmin, ymin, xmax, ymax = bounds
    zones_view = zones.cx[xmin:xmax, ymin:ymax]
    origins_view = origins.cx[xmin:xmax, ymin:ymax]
    chargers_view = chargers.cx[xmin:xmax, ymin:ymax]
    mvi_view = mvi.cx[xmin:xmax, ymin:ymax]
    if len(mvi_view) > 1100:
        mvi_view = mvi_view.sample(1100, random_state=11)
    convert, width_norm, height_norm = EA._normalizer(bounds)

    nodes = int(_metric(graph, "nodes"))
    edges = int(_metric(graph, "directed_edges"))
    mvi_segments = int(_metric(mvi_summary, "segments"))
    action_count = len(candidates) if not candidates.empty else 360
    origin_count = len(origins)
    charger_count = len(chargers)

    fig, ax = plt.subplots(figsize=(7.35, 3.78))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    map_x, map_y = 0.055, 0.115
    map_w, map_h = 0.345, 0.360
    shear, layer_gap = 0.095, 0.075

    def iso_coords(x_values, y_values, layer_index: int):
        x_arr = np.asarray(x_values)
        y_arr = np.asarray(y_values)
        return map_x + x_arr * map_w + y_arr * shear, map_y + layer_index * layer_gap + y_arr * map_h

    def plane(layer_index: int, face: str, edge: str) -> None:
        p0 = iso_coords([0], [0], layer_index)
        p1 = iso_coords([width_norm], [0], layer_index)
        p2 = iso_coords([width_norm], [height_norm], layer_index)
        p3 = iso_coords([0], [height_norm], layer_index)
        ax.add_patch(
            Polygon(
                [(p0[0][0], p0[1][0]), (p1[0][0], p1[1][0]), (p2[0][0], p2[1][0]), (p3[0][0], p3[1][0])],
                closed=True,
                facecolor=face,
                edgecolor=edge,
                linewidth=0.65,
                alpha=0.90,
                zorder=2 + 4 * layer_index,
            )
        )

    def plot_lines(geoms, layer_index: int, color: str, lw: float, alpha: float, max_lines: int | None = None) -> None:
        drawn = 0
        for geom in geoms:
            for line in EA._line_geometries(geom):
                coords = np.asarray(line.coords)
                if len(coords) < 2:
                    continue
                x_norm, y_norm = convert(coords[:, 0], coords[:, 1])
                x_iso, y_iso = iso_coords(x_norm, y_norm, layer_index)
                ax.plot(x_iso, y_iso, color=color, linewidth=lw, alpha=alpha, solid_capstyle="round", zorder=4 + 4 * layer_index)
                drawn += 1
                if max_lines and drawn >= max_lines:
                    return

    def scatter_points(gdf: gpd.GeoDataFrame, layer_index: int, **kwargs) -> None:
        if gdf.empty:
            return
        points = gdf.geometry.representative_point()
        x_norm, y_norm = convert(points.x.to_numpy(), points.y.to_numpy())
        x_iso, y_iso = iso_coords(x_norm, y_norm, layer_index)
        ax.scatter(x_iso, y_iso, zorder=5 + 4 * layer_index, **kwargs)

    ax.text(0.055, 0.955, "Layered electric-truck decision stack", fontsize=9.8, fontweight="semibold", va="top")
    ax.text(
        0.055,
        0.910,
        "Road fabric -> freight origins -> chargers -> candidates -> executable decisions.",
        fontsize=6.45,
        color=MUTED,
        va="top",
    )
    layers = [
        ("Road graph", "#edf2f4", STEEL),
        ("Freight origins", "#ecf6f1", GREEN),
        ("Charging nodes", "#fff3e4", ORANGE),
        ("Route-charger candidates", "#eef4fa", BLUE),
        ("Safe executable layer", "#faeeee", RED),
    ]
    for idx, (label, face, edge) in enumerate(layers):
        plane(idx, face, edge)
        lx, ly = iso_coords([width_norm + 0.035], [0.045], idx)
        ax.text(lx[0], ly[0], label, fontsize=5.8, color=edge, fontweight="semibold", va="center", zorder=40)

    plot_lines(mvi_view.geometry, 0, ROAD, 0.18, 0.50, max_lines=1000)
    plot_lines(zones_view.boundary.geometry, 1, GREEN, 0.35, 0.62, max_lines=280)
    scatter_points(origins_view, 1, s=50, marker=TRUCK_MARKER, color=GREEN, edgecolor=PAPER, linewidth=0.45)
    scatter_points(chargers_view, 2, s=58, marker="^", color=ORANGE, edgecolor=PAPER, linewidth=0.50)
    for charger_name, group in safe_routes.groupby("charger_name"):
        plot_lines(group.geometry, 3, _charger_color(charger_name), 0.55, 0.56, max_lines=80)
    plot_lines(safe_routes.geometry, 4, RED, 0.72, 0.50, max_lines=80)

    _draw_truck(ax, 0.060, 0.050, 0.020, GREEN, zorder=50)
    ax.text(0.115, 0.057, "Electric freight vehicle", fontsize=5.8, color=INK, va="center")

    ax.plot([0.510, 0.510], [0.095, 0.885], color=GRID, linewidth=0.8)
    ax.text(0.548, 0.955, "TRR-style experimental chain", fontsize=9.8, fontweight="semibold", va="top")
    ax.text(0.548, 0.895, "Mathematical object, observable test, and claim boundary.", fontsize=6.25, color=MUTED, va="top")

    cards = [
        (r"$G=(V,E,X,A)$", f"{nodes:,} nodes, {edges:,} directed edges\n{mvi_segments:,} official road segments", STEEL),
        (r"$\mathcal{O},\mathcal{C}$", f"{origin_count} freight-priority origins\n{charger_count} public fast-charging sites", GREEN),
        (r"$\mathcal{A}_z=\{(r,c)\}$", f"{action_count} route-charger actions\n3 route modes x charger choices", BLUE),
        (r"$m(a)\in\{0,-\infty\}$", "SoC, charger availability,\nwaiting and return-path checks", RED),
        (r"$a_z^*=\arg\min J(a)$", "Deterministic stress and\n300-state Monte Carlo tests", PURPLE),
    ]
    y0 = 0.735
    for idx, (title, body, color) in enumerate(cards):
        y = y0 - 0.133 * idx
        patch = FancyBboxPatch((0.548, y), 0.385, 0.102, boxstyle="round,pad=0.007,rounding_size=0.006", facecolor=PAPER, edgecolor="#cbd4d9", linewidth=0.72)
        ax.add_patch(patch)
        ax.plot([0.563, 0.563], [y + 0.018, y + 0.084], color=color, linewidth=2.2, solid_capstyle="round")
        ax.text(0.582, y + 0.073, title, fontsize=6.35, color=color, fontweight="semibold", va="top")
        ax.text(0.582, y + 0.033, body, fontsize=5.55, color=INK, va="top", linespacing=1.06)

    ax.text(
        0.548,
        0.052,
        "Claim boundary: the empirical test is electric urban freight charger access in Bogota. Multi-depot dispatch and waste-management variants remain extensions.",
        fontsize=5.55,
        color=MUTED,
        va="bottom",
        wrap=True,
    )
    _save(fig, output)


def _figure_case_map(bundle: dict[str, object], output: Path) -> None:
    zones: gpd.GeoDataFrame = bundle["zones"]
    origins: gpd.GeoDataFrame = bundle["origins"]
    chargers: gpd.GeoDataFrame = bundle["chargers"]
    routes: gpd.GeoDataFrame = bundle["routes"]
    mvi: gpd.GeoDataFrame = bundle["mvi"]
    dependency: pd.DataFrame = bundle["charger_dependency"]

    safe_routes = routes.loc[routes["strategy"].eq("safe_masked_policy")].copy()
    if safe_routes.empty:
        safe_routes = routes.loc[routes["strategy"].eq("energy_aware")].copy()
    xmin, ymin, xmax, ymax = EA._pad_bounds(tuple(safe_routes.total_bounds), 0.17)
    bounds = (xmin, ymin, xmax, ymax)
    zones_view = zones.cx[xmin:xmax, ymin:ymax]
    origins_view = origins.cx[xmin:xmax, ymin:ymax]
    chargers_view = chargers.cx[xmin:xmax, ymin:ymax].copy()

    dep = dependency.loc[dependency["strategy"].eq("safe_masked_policy"), ["charger_name", "routes"]].copy()
    all_chargers = pd.DataFrame({"charger_name": sorted({_charger_alias(n) for n in chargers["site_name"]})})
    dep["charger_name"] = dep["charger_name"].map(_charger_alias)
    dep = all_chargers.merge(dep, on="charger_name", how="left").fillna({"routes": 0}).sort_values("routes", ascending=True)

    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.62), gridspec_kw={"width_ratios": [1.02, 1.26, 0.82]})
    for ax in axes[:2]:
        ax.set_aspect("equal")

    axes[0].set_title("(a) Freight origins and charging sites", loc="left")
    EA._draw_bogota_basemap(axes[0], mvi, zones_view, bounds, road_color=ROAD, road_alpha=0.28, road_lw=0.065)
    zones_view.plot(ax=axes[0], column="priority_norm", cmap="YlOrRd", linewidth=0.15, edgecolor=PAPER, alpha=0.72, zorder=2)
    axes[0].scatter(origins_view.geometry.x, origins_view.geometry.y, s=58, marker=TRUCK_MARKER, color=GREEN, edgecolor=PAPER, linewidth=0.45, zorder=4)
    chargers_view["color"] = chargers_view["site_name"].map(_charger_color)
    chargers_view.plot(ax=axes[0], color=chargers_view["color"], marker="^", markersize=58, edgecolor=PAPER, linewidth=0.55, zorder=5)
    for _, row in chargers_view.iterrows():
        axes[0].annotate(_charger_alias(row["site_name"]), (row.geometry.x, row.geometry.y), xytext=(3, 3), textcoords="offset points", fontsize=5.8)
    axes[0].set_xlim(xmin, xmax)
    axes[0].set_ylim(ymin, ymax)
    _clean_map(axes[0])

    axes[1].set_title("(b) Safe-policy truck routes", loc="left")
    EA._draw_bogota_basemap(axes[1], mvi, zones_view, bounds, road_color=ROAD, road_alpha=0.30, road_lw=0.065)
    zones_view.boundary.plot(ax=axes[1], color="#d4dcdf", linewidth=0.16, alpha=0.95)
    for charger_name, subset in safe_routes.groupby("charger_name"):
        subset.plot(ax=axes[1], color=_charger_color(charger_name), linewidth=1.12, alpha=0.68, label=_charger_alias(charger_name))
    axes[1].scatter(origins_view.geometry.x, origins_view.geometry.y, s=46, marker=TRUCK_MARKER, color=PAPER, edgecolor=INK, linewidth=0.55, zorder=4)
    chargers_view.plot(ax=axes[1], color=chargers_view["color"], marker="^", markersize=64, edgecolor=PAPER, linewidth=0.55, zorder=5)
    axes[1].set_xlim(xmin, xmax)
    axes[1].set_ylim(ymin, ymax)
    _clean_map(axes[1])
    axes[1].legend(loc="lower left", title="Charger", title_fontsize=6.0, frameon=False, fontsize=5.8, handlelength=1.5)

    axes[2].set_title("(c) Charger assignments", loc="left")
    colors = [_charger_color(c) for c in dep["charger_name"]]
    y = np.arange(len(dep))
    axes[2].hlines(y, 0, dep["routes"], color=colors, linewidth=2.2, alpha=0.72)
    axes[2].scatter(dep["routes"], y, s=82, color=colors, edgecolor=PAPER, linewidth=0.65, zorder=3)
    axes[2].set_yticks(y, dep["charger_name"])
    axes[2].set_xlabel("Origins assigned")
    axes[2].set_xlim(0, max(12, dep["routes"].max() * 1.20))
    for idx, value in enumerate(dep["routes"]):
        axes[2].text(value + 0.22, idx, f"{int(value)}", va="center", fontsize=6.1)
    _despine(axes[2], grid_axis="x")

    fig.tight_layout(w_pad=0.52)
    _save(fig, output)


def _figure_decision_math(bundle: dict[str, object], output: Path) -> None:
    decision = bundle["decision_summary"].copy()
    safe = decision.loc[decision["policy"].eq("safe_graph_decision")].copy()
    safe["scenario_label"] = safe["scenario"].map(SCENARIO_LABELS)
    safe["masked_out"] = 15.0 - safe["mean_masked_feasible_actions"]
    safe["kept"] = safe["mean_masked_feasible_actions"]

    fig = plt.figure(figsize=(7.35, 2.80))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.34, 1.02, 0.98], wspace=0.36)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    ax0.axis("off")
    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.set_title("(a) One-dispatch action filtering", loc="left")
    road_y, road_h = 0.45, 0.36
    ax0.add_patch(Rectangle((0.035, road_y), 0.91, road_h, facecolor="#d6d9da", edgecolor="none", transform=ax0.transAxes, zorder=0))
    ax0.plot([0.055, 0.925], [road_y + road_h / 2, road_y + road_h / 2], transform=ax0.transAxes, color=PAPER, linewidth=1.5, linestyle=(0, (5.5, 4.5)), zorder=1)
    ax0.plot([0.055, 0.925], [road_y + 0.055, road_y + 0.055], transform=ax0.transAxes, color=PAPER, linewidth=0.6, alpha=0.6, zorder=1)
    ax0.plot([0.055, 0.925], [road_y + road_h - 0.055, road_y + road_h - 0.055], transform=ax0.transAxes, color=PAPER, linewidth=0.6, alpha=0.6, zorder=1)

    for x, yv, w, h, color in [
        (0.075, 0.710, 0.11, 0.050, RED),
        (0.085, 0.505, 0.10, 0.048, BLUE),
        (0.195, 0.515, 0.10, 0.048, STEEL),
        (0.120, 0.585, 0.09, 0.044, STEEL),
    ]:
        _draw_topdown_car(ax0, x, yv, w, h, color, alpha=0.46, zorder=3)

    _draw_topdown_truck(ax0, 0.305, 0.655, 0.235, 0.078, GREEN, zorder=10)
    ax0.text(0.270, 0.835, r"truck state $z_t$", transform=ax0.transAxes, fontsize=6.2, color=GREEN, fontweight="semibold")
    ax0.annotate("", xy=(0.425, 0.735), xytext=(0.410, 0.785), xycoords=ax0.transAxes, textcoords=ax0.transAxes, arrowprops={"arrowstyle": "-|>", "color": GREEN, "linewidth": 0.7})

    charger_specs = [
        (0.865, 0.758, r"$c_1$", GREEN, "kept"),
        (0.910, 0.628, r"$c_2$", RED, "masked"),
        (0.830, 0.492, r"$c_3$", ORANGE, "candidate"),
    ]
    for cx, cy, label, color, _ in charger_specs:
        ax0.add_patch(Rectangle((cx - 0.044, cy - 0.033), 0.088, 0.066, facecolor=PAPER, edgecolor=color, linewidth=0.55, alpha=0.92, transform=ax0.transAxes, zorder=12))
        ax0.scatter([cx], [cy], marker="^", s=76, color=color, edgecolor=PAPER, linewidth=0.55, transform=ax0.transAxes, zorder=13)
        ax0.text(cx + 0.046, cy + 0.026, label, transform=ax0.transAxes, ha="left", va="center", fontsize=6.3, color=color, fontweight="semibold", zorder=14)

    route_styles = [
        ((0.545, 0.697), (0.822, 0.758), GREEN, "-", 1.25, 0.24),
        ((0.545, 0.690), (0.868, 0.628), RED, (0, (3, 2)), 1.00, -0.10),
        ((0.535, 0.674), (0.788, 0.492), ORANGE, "-", 1.00, -0.22),
    ]
    for start, end, color, style, lw, rad in route_styles:
        ax0.annotate(
            "",
            xy=end,
            xytext=start,
            xycoords=ax0.transAxes,
            textcoords=ax0.transAxes,
            arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": lw, "linestyle": style, "connectionstyle": f"arc3,rad={rad}", "mutation_scale": 9.0},
            zorder=15,
        )
    ax0.text(0.612, 0.815, r"$a=(r,c)$", transform=ax0.transAxes, fontsize=5.8, color=INK)
    ax0.text(0.640, 0.602, r"$m(a)=-\infty$", transform=ax0.transAxes, fontsize=5.5, color=RED)

    flow_specs = [
        (0.050, r"$z_t$", "state", GREEN),
        (0.278, r"$\mathcal{A}_z$", "cand.", BLUE),
        (0.506, r"$m(a)$", "mask", RED),
        (0.734, r"$a_t^*$", "select", PURPLE),
    ]
    for x0, symbol, label, color in flow_specs:
        ax0.add_patch(
            FancyBboxPatch(
                (x0, 0.095),
                0.170,
                0.152,
                boxstyle="round,pad=0.010,rounding_size=0.014",
                facecolor=PAPER,
                edgecolor=color,
                linewidth=0.82,
                transform=ax0.transAxes,
            )
        )
        ax0.text(x0 + 0.085, 0.188, symbol, transform=ax0.transAxes, ha="center", va="center", fontsize=7.0, color=color, fontweight="semibold")
        ax0.text(x0 + 0.085, 0.132, label, transform=ax0.transAxes, ha="center", va="center", fontsize=5.35, color=MUTED)
    for start_x, end_x in [(0.228, 0.270), (0.456, 0.498), (0.684, 0.726)]:
        ax0.annotate(
            "",
            xy=(end_x, 0.171),
            xytext=(start_x, 0.171),
            xycoords=ax0.transAxes,
            textcoords=ax0.transAxes,
            annotation_clip=False,
            arrowprops={"arrowstyle": "-|>", "color": "#65747b", "linewidth": 1.15, "mutation_scale": 10.5},
            zorder=80,
        )

    ax1.set_title("(b) Feasible actions retained", loc="left")
    y = np.arange(len(safe))
    kept_bars = ax1.barh(y, safe["kept"], color=GREEN, alpha=0.86, label="Retained", edgecolor=INK, linewidth=0.45, zorder=3)
    masked_bars = ax1.barh(y, safe["masked_out"], left=safe["kept"], color=RED, alpha=0.64, label="Masked", edgecolor=INK, linewidth=0.45, zorder=3)
    for bar in kept_bars:
        bar.set_hatch("////")
    for bar in masked_bars:
        bar.set_hatch("...")
    ax1.set_yticks(y, safe["scenario_label"])
    ax1.set_xlabel("Mean actions per origin")
    ax1.set_xlim(0, 16.0)
    if len(y):
        ax1.text(4.2, y[-1] + 0.24, "retained", color=PAPER, fontsize=5.4, fontweight="semibold", ha="center", va="center")
        ax1.text(12.6, y[-1] + 0.24, "masked", color=PAPER, fontsize=5.4, fontweight="semibold", ha="center", va="center")
    _despine(ax1, grid_axis="x")

    ax2.axis("off")
    ax2.set_title("(c) Implemented decision rule", loc="left")
    equations = [
        r"$\mathcal{A}_z^\omega=\{(r,c):$",
        r"$b_z B-E_{zrc}^\omega\geq b_{\min}B,$",
        r"$\alpha_c^\omega=1,\ W_c^\omega\leq \overline{W}\}$",
        "",
        r"$m(a)=0$ if feasible; $-\infty$ otherwise",
        "",
        r"$J(a)=T(a)+W(a)+4E(a)+120R(a)$",
        r"$a_z^*=\arg\min_{a\in\mathcal{A}_z^\omega}J(a)$",
    ]
    ax2.text(0.04, 0.86, "\n".join(equations), fontsize=7.2, va="top", linespacing=1.45)
    ax2.add_patch(FancyBboxPatch((0.04, 0.055), 0.90, 0.145, boxstyle="round,pad=0.012,rounding_size=0.012", facecolor="#eef6f2", edgecolor=GREEN, linewidth=0.8))
    ax2.text(0.49, 0.130, "Rank feasible actions only.", ha="center", va="center", fontsize=6.0, color=GREEN, fontweight="semibold")

    fig.tight_layout()
    _save(fig, output)


def _figure_results_robustness(bundle: dict[str, object], output: Path) -> None:
    decision = bundle["decision_summary"].copy()
    mc = bundle["monte_carlo_summary"].copy()
    deterministic = decision.loc[
        decision["policy"].isin(["fastest_unmasked", "fastest_feasible", "safe_graph_decision"])
    ].copy()
    deterministic["scenario_label"] = deterministic["scenario"].map(SCENARIO_LABELS)
    deterministic["policy_label"] = deterministic["policy"].map(POLICY_LABELS)
    mc["policy_label"] = mc["policy"].map(POLICY_LABELS)
    mc["invalid_rate_pct"] = 100.0 * (1.0 - mc["valid_rate"])

    fig, axes = plt.subplots(2, 2, figsize=(7.35, 4.25))
    ax0, ax1, ax2, ax3 = axes.ravel()

    pivot = deterministic.pivot(index="scenario_label", columns="policy_label", values="valid_decisions")
    scenario_order = [SCENARIO_LABELS[k] for k in ["nominal", "low_soc", "charger_outage", "charging_delay", "compound_stress"]]
    pivot = pivot.reindex(scenario_order)
    x = np.arange(len(pivot))
    width = 0.24
    ax0.set_title("(a) Executable decisions under deterministic stress", loc="left")
    fastest_bars = ax0.bar(x - width, pivot["Fastest\nunmasked"], width=width, color=STEEL, alpha=0.86, label="Fastest unmasked", edgecolor=INK, linewidth=0.45, zorder=3)
    feasible_bars = ax0.bar(x, pivot["Fastest\nfeasible"], width=width, color=BLUE, alpha=0.86, label="Fastest feasible", edgecolor=INK, linewidth=0.45, zorder=3)
    safe_bars = ax0.bar(x + width, pivot["Safe graph\ndecision"], width=width, color=GREEN, alpha=0.88, label="Safe graph decision", edgecolor=INK, linewidth=0.45, zorder=3)
    for bar in fastest_bars:
        bar.set_hatch("\\\\\\\\")
    for bar in feasible_bars:
        bar.set_hatch("xx")
    for bar in safe_bars:
        bar.set_hatch("////")
    ax0.set_xticks(x, pivot.index)
    ax0.set_ylim(0, 30)
    ax0.set_ylabel("Valid decisions / 24")
    ax0.legend(loc="upper left", fontsize=5.8, frameon=True, facecolor=PAPER, edgecolor="none", framealpha=0.88, borderpad=0.28, handlelength=1.4)
    _despine(ax0)

    safe = decision.loc[decision["policy"].eq("safe_graph_decision")].copy().set_index("scenario")
    fastest = decision.loc[decision["policy"].eq("fastest_unmasked")].copy().set_index("scenario")
    feasible = decision.loc[decision["policy"].eq("fastest_feasible")].copy().set_index("scenario")
    idx = ["nominal", "low_soc", "charger_outage", "charging_delay", "compound_stress"]
    ax1.set_title("(b) Invalid-decision reduction", loc="left")
    y = np.arange(len(idx))
    ax1.hlines(y, safe.loc[idx, "invalid_decisions"], fastest.loc[idx, "invalid_decisions"], color=RED, linewidth=1.5, alpha=0.42)
    ax1.scatter(fastest.loc[idx, "invalid_decisions"], y, color=STEEL, s=42, label="Fastest unmasked", zorder=3)
    ax1.scatter(feasible.loc[idx, "invalid_decisions"], y, color=BLUE, s=44, label="Fastest feasible", zorder=4)
    ax1.scatter(safe.loc[idx, "invalid_decisions"], y, color=GREEN, s=48, label="Safe graph decision", zorder=4)
    ax1.set_yticks(y, [SCENARIO_LABELS[i] for i in idx])
    ax1.set_xlabel("Invalid decisions / 24")
    ax1.set_xlim(-0.5, max(fastest["invalid_decisions"].max(), safe["invalid_decisions"].max()) + 1.6)
    ax1.legend(loc="lower right", fontsize=5.9)
    _despine(ax1, grid_axis="x")

    ax2.set_title("(c) Monte Carlo invalid decisions per state", loc="left")
    mc_order = [
        "fastest_unmasked",
        "battery_mask_only",
        "availability_mask_only",
        "fastest_feasible",
        "energy_feasible",
        "safe_graph_decision",
    ]
    mc_plot = mc.set_index("policy").loc[mc_order].reset_index()
    colors = [STEEL, YELLOW, BLUE, ORANGE, PURPLE, GREEN]
    mc_bars = ax2.bar(np.arange(len(mc_plot)), mc_plot["invalid_decisions_per_state"], color=colors, alpha=0.88, edgecolor=INK, linewidth=0.45, zorder=3)
    for bar, hatch in zip(mc_bars, ["\\\\\\\\", "////", "...", "xx", "++", "--"]):
        bar.set_hatch(hatch)
    ax2.set_xticks(np.arange(len(mc_plot)), mc_plot["policy_label"])
    ax2.set_ylabel("Invalid decisions / state")
    for i, value in enumerate(mc_plot["invalid_decisions_per_state"]):
        ax2.text(i, value + 0.09, f"{value:.2f}", ha="center", fontsize=6.0)
    _despine(ax2)

    ax3.set_title("(d) Robustness-time trade-off", loc="left")
    jitter = {
        "fastest_unmasked": (-0.08, 0.00),
        "battery_mask_only": (0.08, 0.00),
        "availability_mask_only": (-0.10, 0.05),
        "fastest_feasible": (0.10, 0.05),
        "energy_feasible": (-0.06, -0.05),
        "safe_no_wait": (0.10, -0.05),
        "safe_graph_decision": (0.00, 0.00),
    }
    mc_plot["plot_x"] = mc_plot.apply(lambda row: row["invalid_decisions_per_state"] + jitter[row["policy"]][0], axis=1)
    mc_plot["plot_y"] = mc_plot.apply(lambda row: row["mean_operational_time_min"] + jitter[row["policy"]][1], axis=1)
    ax3.scatter(mc_plot["plot_x"], mc_plot["plot_y"], s=70, color=colors, edgecolor=PAPER, linewidth=0.65)
    initials = {
        "fastest_unmasked": "F",
        "battery_mask_only": "B",
        "availability_mask_only": "A",
        "fastest_feasible": "T",
        "energy_feasible": "E",
        "safe_no_wait": "W",
        "safe_graph_decision": "S",
    }
    for _, row in mc_plot.iterrows():
        ax3.text(
            row["plot_x"],
            row["plot_y"],
            initials[row["policy"]],
            ha="center",
            va="center",
            fontsize=6.0,
            color=PAPER,
            fontweight="bold",
        )
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=color,
            markeredgecolor=PAPER,
            markersize=6.2,
            label=f"{initials[policy]}: {POLICY_LABELS[policy].replace(chr(10), ' ')}",
        )
        for policy, color in zip(mc_order, colors)
    ]
    ax3.legend(handles=legend_handles, loc="lower right", fontsize=5.3, frameon=False)
    ax3.set_xlabel("Invalid decisions / state")
    ax3.set_ylabel("Mean operational time (min)")
    _despine(ax3)

    fig.tight_layout(h_pad=1.05, w_pad=0.65)
    _save(fig, output)


def _figure_environment_economics(bundle: dict[str, object], output: Path) -> None:
    screening: pd.DataFrame = bundle["economic_screening"]
    row = screening.iloc[0]
    context = pd.read_csv(ROOT / "outputs" / "tables" / "table_bogota_air_quality_freight_context.csv")
    mean_pm = float(context.loc[context["metric"].eq("priority_origin_pm25_mean"), "value"].iloc[0])
    min_pm = float(context.loc[context["metric"].eq("priority_origin_pm25_min"), "value"].iloc[0])
    max_pm = float(context.loc[context["metric"].eq("priority_origin_pm25_max"), "value"].iloc[0])

    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.62), gridspec_kw={"width_ratios": [1.02, 1.00, 1.00]})
    ax0, ax1, ax2 = axes

    ax0.set_title("(a) Air-quality motivation", loc="left")
    labels = ["Road\ndust", "On-road\nmobile", "Freight\nwithin mobile"]
    values = [40.0, 28.0, 33.0]
    colors = [STEEL, BLUE, GREEN]
    hatches = ["////", "\\\\\\\\", "xx"]
    bars0 = ax0.bar(
        np.arange(3),
        values,
        color=colors,
        alpha=0.88,
        edgecolor=INK,
        linewidth=0.55,
        zorder=3,
    )
    for bar, hatch in zip(bars0, hatches):
        bar.set_hatch(hatch)
    ax0.set_xticks(np.arange(3), labels)
    ax0.set_ylabel("Reported share (%)")
    for idx, value in enumerate(values):
        ax0.text(idx, value + 1.2, f"{value:.0f}%", ha="center", fontsize=6.1)
    ax0.text(
        0.03,
        0.88,
        f"Priority origins: {mean_pm:.1f} ug/m3\nrange {min_pm:.1f}-{max_pm:.1f}",
        transform=ax0.transAxes,
        va="top",
        fontsize=5.9,
        color=INK,
        bbox={"facecolor": PAPER, "edgecolor": "none", "alpha": 0.82, "pad": 2.0},
    )
    _despine(ax0)

    ax1.set_title("(b) CO2e screening", loc="left")
    co2_values = [row["diesel_co2e_kg"], row["electric_co2e_kg"]]
    bars1 = ax1.bar(
        [0, 1],
        co2_values,
        color=[RED, BLUE],
        alpha=0.88,
        edgecolor=INK,
        linewidth=0.55,
        zorder=3,
    )
    for bar, hatch in zip(bars1, ["////", "..."]):
        bar.set_hatch(hatch)
    ax1.set_xticks([0, 1], ["Diesel\nreference", "Electric\nsafe policy"])
    ax1.set_ylabel("kg CO2e")
    for idx, value in enumerate(co2_values):
        ax1.text(idx, value + max(co2_values) * 0.025, f"{value:.1f}", ha="center", fontsize=6.1)
    ax1.text(0.54, 0.84, f"{row['co2e_reduction_pct']:.1f}%\nreduction", transform=ax1.transAxes, ha="center", va="top", fontsize=7.0, color=BLUE, fontweight="semibold")
    _despine(ax1)

    ax2.set_title("(c) Operating-energy cost", loc="left")
    cost_values = [row["diesel_cost_cop"] / 1000.0, row["electric_cost_cop"] / 1000.0]
    bars2 = ax2.bar(
        [0, 1],
        cost_values,
        color=[RED, BLUE],
        alpha=0.88,
        edgecolor=INK,
        linewidth=0.55,
        zorder=3,
    )
    for bar, hatch in zip(bars2, ["////", "..."]):
        bar.set_hatch(hatch)
    ax2.set_xticks([0, 1], ["Diesel\nreference", "Electric\nsafe policy"])
    ax2.set_ylabel("Thousand COP")
    for idx, value in enumerate(cost_values):
        ax2.text(idx, value + max(cost_values) * 0.030, f"{value:.1f}", ha="center", fontsize=6.1)
    ax2.text(0.54, 0.84, f"{row['cost_reduction_pct']:.1f}%\nreduction", transform=ax2.transAxes, ha="center", va="top", fontsize=7.0, color=BLUE, fontweight="semibold")
    ax2.text(
        0.08,
        0.070,
        "24 safe truck routes",
        transform=ax2.transAxes,
        fontsize=5.8,
        va="center",
        color=INK,
        bbox={"facecolor": PAPER, "edgecolor": "none", "alpha": 0.82, "pad": 2.0},
    )
    _draw_truck(ax2, 0.015, 0.050, 0.026, GREEN)
    _despine(ax2)

    fig.tight_layout(w_pad=0.62)
    _save(fig, output)


def _figure_layered_workflow_clean(bundle: dict[str, object], output: Path) -> None:
    graph = bundle["graph_metrics"]
    mvi_summary = bundle["mvi_summary"]
    candidates: pd.DataFrame = bundle["candidate_actions"]
    nodes = int(_metric(graph, "nodes"))
    edges = int(_metric(graph, "directed_edges"))
    mvi_segments = int(_metric(mvi_summary, "segments"))
    action_count = len(candidates) if not candidates.empty else 360

    fig = plt.figure(figsize=(7.35, 3.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.00], wspace=0.18)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    for ax in (ax0, ax1):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    ax0.text(0.02, 0.96, "(a) Decision layers", fontsize=8.2, fontweight="semibold", va="top")
    ax0.text(0.02, 0.905, "A clean abstraction of the city-to-action pipeline", fontsize=5.9, color=MUTED, va="top")

    base_x, base_y = 0.10, 0.13
    width, height = 0.66, 0.19
    dx, dy = 0.055, 0.105
    layer_specs = [
        ("Road graph", STEEL, "#edf2f4"),
        ("Freight origins", GREEN, "#ecf6f1"),
        ("Public chargers", ORANGE, "#fff3e4"),
        ("Route-charger candidates", BLUE, "#eef4fa"),
        ("Executable actions", RED, "#faeeee"),
    ]

    def layer_poly(i: int):
        x = base_x + dx * i
        y = base_y + dy * i
        return [(x, y), (x + width, y), (x + width + 0.09, y + height), (x + 0.09, y + height)]

    for i, (label, color, face) in enumerate(layer_specs):
        ax0.add_patch(Polygon(layer_poly(i), closed=True, facecolor=face, edgecolor=color, linewidth=0.8, alpha=0.95, zorder=2 + i))
        ax0.text(base_x + width + 0.16, base_y + dy * i + height * 0.48, label, fontsize=5.9, color=color, fontweight="semibold", va="center")

    # Stylized, deliberately sparse content so the figure reads at journal size.
    road_lines = [
        np.array([[0.16, 0.18], [0.28, 0.21], [0.39, 0.18], [0.55, 0.23], [0.67, 0.20]]),
        np.array([[0.22, 0.15], [0.30, 0.26], [0.43, 0.31], [0.57, 0.34]]),
        np.array([[0.30, 0.14], [0.38, 0.22], [0.50, 0.18], [0.62, 0.29]]),
    ]
    for line in road_lines:
        ax0.plot(line[:, 0], line[:, 1], color=ROAD, linewidth=0.9, alpha=0.85, zorder=5)
    origin_xy = np.array([[0.27, 0.33], [0.36, 0.38], [0.49, 0.35], [0.60, 0.40]])
    ax0.scatter(origin_xy[:, 0] + dx, origin_xy[:, 1] + dy, s=42, marker=TRUCK_MARKER, color=GREEN, edgecolor=PAPER, linewidth=0.45, zorder=10)
    charger_xy = np.array([[0.31, 0.49], [0.48, 0.50], [0.61, 0.54]])
    ax0.scatter(charger_xy[:, 0] + 2 * dx, charger_xy[:, 1] + 2 * dy, s=56, marker="^", color=ORANGE, edgecolor=PAPER, linewidth=0.55, zorder=13)
    for start, end, color in [
        ((0.30, 0.58), (0.56, 0.60), BLUE),
        ((0.39, 0.60), (0.67, 0.64), BLUE),
        ((0.50, 0.57), (0.45, 0.63), BLUE),
        ((0.42, 0.72), (0.68, 0.77), RED),
    ]:
        ax0.plot([start[0] + 3 * dx, end[0] + 3 * dx], [start[1] + 3 * dy, end[1] + 3 * dy], color=color, linewidth=1.1, alpha=0.72, zorder=16)

    _draw_truck(ax0, 0.12, 0.035, 0.018, GREEN)
    ax0.text(0.17, 0.042, "truck origin", fontsize=5.4, va="center")
    ax0.scatter([0.35], [0.044], marker="^", s=38, color=ORANGE, edgecolor=INK, linewidth=0.35)
    ax0.text(0.39, 0.042, "public charger", fontsize=5.4, va="center")

    ax1.text(0.02, 0.96, "(b) Experimental chain", fontsize=8.2, fontweight="semibold", va="top")
    ax1.text(0.02, 0.905, "Each step adds one auditable transportation decision object.", fontsize=5.9, color=MUTED, va="top")

    flow = [
        ("Road substrate", f"{nodes:,} nodes; {edges:,} directed edges\n{mvi_segments:,} official road segments", STEEL),
        ("Freight/charging nodes", "24 freight-priority origins\n5 public fast-charging sites", GREEN),
        ("Route-charger actions", f"{action_count} actions: route mode x charger\ncommon action set across scenarios", BLUE),
        ("Feasibility mask", "battery, availability, waiting,\nand return-path checks before scoring", RED),
        ("Operations tests", "nominal, stress states,\nand 300-state Monte Carlo", PURPLE),
    ]
    y0 = 0.78
    for i, (title, body, color) in enumerate(flow):
        y = y0 - i * 0.145
        ax1.add_patch(FancyBboxPatch((0.05, y), 0.83, 0.102, boxstyle="round,pad=0.008,rounding_size=0.012", facecolor=PAPER, edgecolor="#cbd4d9", linewidth=0.75))
        ax1.plot([0.075, 0.075], [y + 0.018, y + 0.084], color=color, linewidth=2.1, solid_capstyle="round")
        ax1.text(0.105, y + 0.074, title, fontsize=6.7, color=color, fontweight="semibold", va="top")
        ax1.text(0.105, y + 0.040, body, fontsize=5.55, color=INK, va="top", linespacing=1.08)
        if i < len(flow) - 1:
            ax1.annotate("", xy=(0.465, y - 0.026), xytext=(0.465, y - 0.004), arrowprops={"arrowstyle": "-|>", "color": "#9aa4aa", "linewidth": 0.75, "mutation_scale": 7})

    ax1.add_patch(FancyBboxPatch((0.05, 0.035), 0.83, 0.070, boxstyle="round,pad=0.008,rounding_size=0.010", facecolor="#f7f8f8", edgecolor="#9aa4aa", linewidth=0.65, linestyle=(0, (3, 2))))
    ax1.text(0.075, 0.070, "Claim boundary: implemented charger-access decision layer; multi-depot and waste collection are extensions.", fontsize=5.35, color=MUTED, va="center")

    _save(fig, output)


def _figure_case_map_clean(bundle: dict[str, object], output: Path) -> None:
    zones: gpd.GeoDataFrame = bundle["zones"]
    origins: gpd.GeoDataFrame = bundle["origins"]
    chargers: gpd.GeoDataFrame = bundle["chargers"]
    routes: gpd.GeoDataFrame = bundle["routes"]
    mvi: gpd.GeoDataFrame = bundle["mvi"]
    dependency: pd.DataFrame = bundle["charger_dependency"]

    safe_routes = routes.loc[routes["strategy"].eq("safe_masked_policy")].copy()
    if safe_routes.empty:
        safe_routes = routes.loc[routes["strategy"].eq("energy_aware")].copy()
    xmin, ymin, xmax, ymax = EA._pad_bounds(tuple(safe_routes.total_bounds), 0.18)
    bounds = (xmin, ymin, xmax, ymax)
    zones_view = zones.cx[xmin:xmax, ymin:ymax]
    origins_view = origins.cx[xmin:xmax, ymin:ymax]
    chargers_view = chargers.cx[xmin:xmax, ymin:ymax].copy()

    dep = dependency.loc[dependency["strategy"].eq("safe_masked_policy"), ["charger_name", "routes"]].copy()
    dep["charger_name"] = dep["charger_name"].map(_charger_alias)
    all_chargers = pd.DataFrame({"charger_name": sorted({_charger_alias(n) for n in chargers["site_name"]})})
    dep = all_chargers.merge(dep, on="charger_name", how="left").fillna({"routes": 0}).sort_values("routes", ascending=True)

    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.52), gridspec_kw={"width_ratios": [1.02, 1.22, 0.84]})
    titles = ["(a) Origins and chargers", "(b) Safe-policy routes", "(c) Charger assignments"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", pad=3, fontsize=7.7, fontweight="semibold")
    for ax in axes[:2]:
        ax.set_aspect("equal")

    EA._draw_bogota_basemap(axes[0], mvi, zones_view, bounds, road_color=ROAD, road_alpha=0.20, road_lw=0.055)
    zones_view.boundary.plot(ax=axes[0], color="#d6dde0", linewidth=0.18, alpha=0.95, zorder=2)
    axes[0].scatter(origins_view.geometry.x, origins_view.geometry.y, s=13, color=GREEN, edgecolor=PAPER, linewidth=0.25, alpha=0.92, zorder=4)
    chargers_view["alias"] = chargers_view["site_name"].map(_charger_alias)
    chargers_view["color"] = chargers_view["site_name"].map(_charger_color)
    chargers_view.plot(ax=axes[0], color=chargers_view["color"], marker="^", markersize=54, edgecolor=PAPER, linewidth=0.55, zorder=5)
    for _, row in chargers_view.iterrows():
        axes[0].annotate(row["alias"], (row.geometry.x, row.geometry.y), xytext=(3, 3), textcoords="offset points", fontsize=5.8, color=INK)
    axes[0].set_xlim(xmin, xmax)
    axes[0].set_ylim(ymin, ymax)
    _clean_map(axes[0])
    axes[0].text(0.02, 0.035, "24 freight-priority origins\n5 public fast chargers", transform=axes[0].transAxes, fontsize=5.6, color=INK, bbox={"facecolor": PAPER, "edgecolor": "none", "alpha": 0.86, "pad": 2.0})

    EA._draw_bogota_basemap(axes[1], mvi, zones_view, bounds, road_color=ROAD, road_alpha=0.18, road_lw=0.055)
    zones_view.boundary.plot(ax=axes[1], color="#d6dde0", linewidth=0.14, alpha=0.9, zorder=2)
    for charger_name, subset in safe_routes.groupby("charger_name"):
        subset.plot(ax=axes[1], color=_charger_color(charger_name), linewidth=1.05, alpha=0.72, label=_charger_alias(charger_name), zorder=4)
    chargers_view.plot(ax=axes[1], color=chargers_view["color"], marker="^", markersize=62, edgecolor=PAPER, linewidth=0.58, zorder=6)
    for _, row in chargers_view.iterrows():
        axes[1].annotate(row["alias"], (row.geometry.x, row.geometry.y), xytext=(3, 3), textcoords="offset points", fontsize=5.8, color=INK)
    axes[1].set_xlim(xmin, xmax)
    axes[1].set_ylim(ymin, ymax)
    _clean_map(axes[1])
    axes[1].legend(loc="lower left", title="Selected charger", title_fontsize=5.8, frameon=False, fontsize=5.6, handlelength=1.4)

    colors = [_charger_color(c) for c in dep["charger_name"]]
    y = np.arange(len(dep))
    axes[2].hlines(y, 0, dep["routes"], color=colors, linewidth=2.0, alpha=0.72)
    axes[2].scatter(dep["routes"], y, s=72, color=colors, edgecolor=PAPER, linewidth=0.60, zorder=3)
    axes[2].set_yticks(y, dep["charger_name"])
    axes[2].set_xlabel("Origins")
    axes[2].set_xlim(0, max(12, dep["routes"].max() * 1.20))
    for idx, value in enumerate(dep["routes"]):
        axes[2].text(value + 0.18, idx, f"{int(value)}", va="center", fontsize=6.0)
    _despine(axes[2], grid_axis="x")

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=GREEN, markeredgecolor=PAPER, markersize=4.8, label="Freight origin"),
        Line2D([0], [0], marker=TRUCK_MARKER, color="none", markerfacecolor=GREEN, markeredgecolor=INK, markersize=7.0, label="Electric truck"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=ORANGE, markeredgecolor=INK, markersize=6.5, label="Fast charger"),
    ]
    axes[0].legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.02), fontsize=5.4, frameon=False, handletextpad=0.6)
    fig.tight_layout(w_pad=0.50)
    _save(fig, output)


def _figure_layered_workflow_clean_v2(bundle: dict[str, object], output: Path) -> None:
    graph = bundle["graph_metrics"]
    mvi_summary = bundle["mvi_summary"]
    candidates: pd.DataFrame = bundle["candidate_actions"]
    zones: gpd.GeoDataFrame = bundle["zones"]
    origins: gpd.GeoDataFrame = bundle["origins"]
    chargers: gpd.GeoDataFrame = bundle["chargers"]
    routes: gpd.GeoDataFrame = bundle["routes"]
    mvi: gpd.GeoDataFrame = bundle["mvi"]
    nodes = int(_metric(graph, "nodes"))
    edges = int(_metric(graph, "directed_edges"))
    mvi_segments = int(_metric(mvi_summary, "segments"))
    action_count = len(candidates) if not candidates.empty else 360
    origin_count = len(origins)
    charger_count = len(chargers)

    safe_routes = routes.loc[routes["strategy"].eq("safe_masked_policy")].copy()
    if safe_routes.empty:
        safe_routes = routes.loc[routes["strategy"].eq("energy_aware")].copy()
    bounds = EA._pad_bounds(tuple(safe_routes.total_bounds), 0.24)
    xmin, ymin, xmax, ymax = bounds
    zones_view = zones.cx[xmin:xmax, ymin:ymax]
    origins_view = origins.cx[xmin:xmax, ymin:ymax]
    chargers_view = chargers.cx[xmin:xmax, ymin:ymax].copy()
    mvi_view = mvi.cx[xmin:xmax, ymin:ymax]
    if len(mvi_view) > 1300:
        mvi_view = mvi_view.sample(1300, random_state=19)
    convert, width_norm, height_norm = EA._normalizer(bounds)
    clip_box = box(xmin, ymin, xmax, ymax)

    fig, axes = plt.subplots(1, 2, figsize=(7.35, 2.72), gridspec_kw={"width_ratios": [1.03, 1.00]})
    ax0, ax1 = axes
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    ax0.text(0.00, 0.985, "(a) City data converted into decisions", fontsize=8.0, fontweight="semibold", va="top")
    ax1.text(0.00, 0.985, "(b) Feasibility-first action selection", fontsize=8.0, fontweight="semibold", va="top")

    ax0.text(0.03, 0.920, "Real map layers: roads -> origins -> chargers -> feasible actions", fontsize=5.70, color=MUTED, va="top")
    base_x, base_y = 0.045, 0.120
    map_w, map_h = 0.455, 0.365
    skew, lift = 0.108, 0.079

    def project_values(x_values, y_values, layer: int) -> tuple[np.ndarray, np.ndarray]:
        x_arr = np.asarray(x_values, dtype=float)
        y_arr = np.asarray(y_values, dtype=float)
        return base_x + x_arr * map_w + y_arr * skew + layer * 0.014, base_y + y_arr * map_h + layer * lift

    def project(x: float, y: float, layer: int) -> tuple[float, float]:
        px, py = project_values([x], [y], layer)
        return float(px[0]), float(py[0])

    layer_specs = [
        ("Road graph", f"{nodes:,} nodes; {edges:,} directed edges", STEEL, "#eef2f4"),
        ("Official roads", f"{mvi_segments:,} Malla Vial Integral segments", ROAD, "#f5f7f8"),
        ("Truck origins", f"{origin_count} freight-priority UTAM nodes", GREEN, "#eef7f2"),
        ("Public chargers", f"{charger_count} fast-charging sites", ORANGE, "#fff3e5"),
        ("Safe actions", f"{action_count} route-charger candidates filtered", RED, "#faeeee"),
    ]

    def draw_plane(layer: int, label: str, body: str, edge: str, face: str) -> None:
        corners = [project(0, 0, layer), project(width_norm, 0, layer), project(width_norm, height_norm, layer), project(0, height_norm, layer)]
        ax0.add_patch(Polygon(corners, closed=True, facecolor=face, edgecolor=edge, linewidth=0.76, alpha=0.82, zorder=2 + layer * 8))
        lx, ly = project(width_norm + 0.045, height_norm * 0.48, layer)
        ax0.plot([corners[1][0], lx - 0.010], [corners[1][1], ly], color=edge, linewidth=0.46, alpha=0.70, zorder=40)
        ax0.text(lx, ly + 0.017, label, fontsize=5.65, color=edge, fontweight="semibold", va="center", zorder=42)
        ax0.text(lx, ly - 0.018, body, fontsize=4.68, color=MUTED, va="center", zorder=42)

    def plot_projected_lines(geoms, layer: int, color: str, lw: float, alpha: float, zorder: int, max_lines: int | None = None) -> None:
        drawn = 0
        for geom in geoms:
            clipped = geom.intersection(clip_box) if geom is not None and not geom.is_empty else geom
            for line in EA._line_geometries(clipped):
                coords = np.asarray(line.coords)
                if len(coords) < 2:
                    continue
                x_norm, y_norm = convert(coords[:, 0], coords[:, 1])
                px, py = project_values(x_norm, y_norm, layer)
                ax0.plot(px, py, color=color, linewidth=lw, alpha=alpha, zorder=zorder, solid_capstyle="round", solid_joinstyle="round")
                drawn += 1
                if max_lines and drawn >= max_lines:
                    return

    def scatter_projected_points(gdf: gpd.GeoDataFrame, layer: int, *, color, marker, s: float, zorder: int, alpha: float = 1.0) -> None:
        if gdf.empty:
            return
        points = gdf.geometry.representative_point()
        x_norm, y_norm = convert(points.x.to_numpy(), points.y.to_numpy())
        px, py = project_values(x_norm, y_norm, layer)
        ax0.scatter(px, py, s=s, marker=marker, color=color, edgecolor=PAPER, linewidth=0.42, alpha=alpha, zorder=zorder)

    for layer, (label, body, color, face) in enumerate(layer_specs):
        draw_plane(layer, label, body, color, face)

    for layer in range(len(layer_specs)):
        plot_projected_lines(zones_view.boundary.geometry, layer, "#c7d0d5", 0.135, 0.50, 5 + layer * 8, max_lines=320)
    plot_projected_lines(mvi_view.geometry, 0, ROAD, 0.145, 0.44, 8, max_lines=1100)
    plot_projected_lines(mvi_view.geometry, 1, "#7c8990", 0.155, 0.50, 16, max_lines=900)
    scatter_projected_points(origins_view, 2, color=GREEN, marker=TRUCK_MARKER, s=34, zorder=24, alpha=0.94)
    if not chargers_view.empty:
        chargers_view["alias"] = chargers_view["site_name"].map(_charger_alias)
        chargers_view["color"] = chargers_view["site_name"].map(_charger_color)
        points = chargers_view.geometry.representative_point()
        x_norm, y_norm = convert(points.x.to_numpy(), points.y.to_numpy())
        px, py = project_values(x_norm, y_norm, 3)
        ax0.scatter(px, py, s=52, marker="^", color=chargers_view["color"], edgecolor=PAPER, linewidth=0.50, zorder=32)
    for charger_name, subset in safe_routes.groupby("charger_name"):
        plot_projected_lines(subset.geometry, 4, _charger_color(charger_name), 0.62, 0.72, 40, max_lines=70)
    scatter_projected_points(origins_view, 4, color=PAPER, marker=TRUCK_MARKER, s=22, zorder=43, alpha=0.85)
    if not chargers_view.empty:
        points = chargers_view.geometry.representative_point()
        x_norm, y_norm = convert(points.x.to_numpy(), points.y.to_numpy())
        px, py = project_values(x_norm, y_norm, 4)
        ax0.scatter(px, py, s=40, marker="^", color=chargers_view["color"], edgecolor=PAPER, linewidth=0.42, zorder=44)

    for corner_x, corner_y in [(0, 0), (width_norm, 0), (width_norm, height_norm), (0, height_norm)]:
        xs, ys = [], []
        for layer in range(len(layer_specs)):
            px, py = project(corner_x, corner_y, layer)
            xs.append(px)
            ys.append(py)
        ax0.plot(xs, ys, color="#b8c2c8", linewidth=0.38, alpha=0.52, linestyle=(0, (2, 2)), zorder=1)
    _draw_truck(ax0, 0.070, 0.045, 0.018, GREEN)
    ax0.text(0.124, 0.052, "real GIS layers used by the decision layer", fontsize=5.30, va="center", color=MUTED)

    # A compact methodological graph that explains the sequence without map clutter.
    left_nodes = [
        ("candidate\nroutes", 0.11, 0.74, BLUE),
        ("charger\nstate", 0.11, 0.55, ORANGE),
        ("truck\nstate", 0.11, 0.36, GREEN),
    ]
    for text, x, y, color in left_nodes:
        ax1.add_patch(FancyBboxPatch((x - 0.080, y - 0.048), 0.160, 0.096, boxstyle="round,pad=0.006,rounding_size=0.010", facecolor=PAPER, edgecolor=color, linewidth=0.85))
        if "truck" in text:
            _draw_truck(ax1, x - 0.056, y - 0.016, 0.011, color, zorder=25)
            ax1.text(x + 0.020, y, text, ha="center", va="center", fontsize=5.45, color=color, fontweight="semibold", linespacing=0.95)
        elif "charger" in text:
            ax1.scatter([x - 0.047], [y], s=40, marker="^", color=color, edgecolor=PAPER, linewidth=0.42, zorder=25)
            ax1.text(x + 0.018, y, text, ha="center", va="center", fontsize=5.45, color=color, fontweight="semibold", linespacing=0.95)
        else:
            ax1.text(x, y, text, ha="center", va="center", fontsize=5.45, color=color, fontweight="semibold", linespacing=0.95)

    stage_specs = [
        ("combine", r"$\mathcal{A}_z=\{(r,c)\}$", STEEL, 0.34),
        ("filter", "hard feasibility\nmask", RED, 0.58),
        ("rank", r"$\arg\min J(a)$", PURPLE, 0.82),
    ]
    for label, body, color, x in stage_specs:
        ax1.add_patch(FancyBboxPatch((x - 0.095, 0.495), 0.190, 0.125, boxstyle="round,pad=0.007,rounding_size=0.012", facecolor=PAPER, edgecolor=color, linewidth=0.88))
        ax1.text(x, 0.575, label, ha="center", va="center", fontsize=5.35, color=MUTED)
        ax1.text(x, 0.530, body, ha="center", va="center", fontsize=5.85, color=color, fontweight="semibold", linespacing=0.95)
    for y in (0.74, 0.55, 0.36):
        ax1.annotate("", xy=(0.245, 0.555), xytext=(0.192, y), arrowprops={"arrowstyle": "-|>", "color": "#8e9aa1", "linewidth": 0.70, "mutation_scale": 6.2})
    for start_x, end_x in [(0.435, 0.485), (0.675, 0.725)]:
        ax1.annotate("", xy=(end_x, 0.557), xytext=(start_x, 0.557), arrowprops={"arrowstyle": "-|>", "color": "#8e9aa1", "linewidth": 0.78, "mutation_scale": 7.0})

    checks = [
        ("battery", "SoC and return path"),
        ("charger", "availability"),
        ("queue", "waiting-time bound"),
        ("score", "time-energy risk"),
    ]
    for i, (tag, desc) in enumerate(checks):
        y = 0.350 - i * 0.058
        color = [GREEN, ORANGE, BLUE, PURPLE][i]
        ax1.plot([0.285, 0.315], [y, y], color=color, linewidth=2.1, solid_capstyle="round")
        ax1.text(0.330, y, tag, fontsize=5.55, color=color, fontweight="semibold", va="center")
        ax1.text(0.458, y, desc, fontsize=5.45, color=INK, va="center")
    ax1.add_patch(FancyBboxPatch((0.055, 0.035), 0.870, 0.078, boxstyle="round,pad=0.008,rounding_size=0.010", facecolor="#f7f8f8", edgecolor="#9aa4aa", linewidth=0.65, linestyle=(0, (3, 2))))
    ax1.text(0.490, 0.074, "Deterministic masked scoring; future decoders still need this feasibility screen.", ha="center", va="center", fontsize=5.30, color=MUTED)

    fig.tight_layout(w_pad=0.55)
    _save(fig, output)


def _figure_case_map_clean_v2(bundle: dict[str, object], output: Path) -> None:
    zones: gpd.GeoDataFrame = bundle["zones"]
    origins: gpd.GeoDataFrame = bundle["origins"]
    chargers: gpd.GeoDataFrame = bundle["chargers"]
    routes: gpd.GeoDataFrame = bundle["routes"]
    mvi: gpd.GeoDataFrame = bundle["mvi"]
    dependency: pd.DataFrame = bundle["charger_dependency"]

    safe_routes = routes.loc[routes["strategy"].eq("safe_masked_policy")].copy()
    if safe_routes.empty:
        safe_routes = routes.loc[routes["strategy"].eq("energy_aware")].copy()
    xmin, ymin, xmax, ymax = EA._pad_bounds(tuple(safe_routes.total_bounds), 0.18)
    bounds = (xmin, ymin, xmax, ymax)
    zones_view = zones.cx[xmin:xmax, ymin:ymax]
    origins_view = origins.cx[xmin:xmax, ymin:ymax]
    chargers_view = chargers.cx[xmin:xmax, ymin:ymax].copy()

    dep = dependency.loc[dependency["strategy"].eq("safe_masked_policy"), ["charger_name", "routes"]].copy()
    dep["charger_name"] = dep["charger_name"].map(_charger_alias)
    all_chargers = pd.DataFrame({"charger_name": sorted({_charger_alias(n) for n in chargers["site_name"]})})
    dep = all_chargers.merge(dep, on="charger_name", how="left").fillna({"routes": 0}).sort_values("routes", ascending=True)

    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.50), gridspec_kw={"width_ratios": [1.05, 1.20, 0.82]})
    fig.text(0.030, 0.965, "(a) Origins and chargers", fontsize=7.8, fontweight="semibold", va="top")
    fig.text(0.365, 0.965, "(b) Safe-policy routes", fontsize=7.8, fontweight="semibold", va="top")
    fig.text(0.750, 0.965, "(c) Charger assignments", fontsize=7.8, fontweight="semibold", va="top")
    for ax in axes[:2]:
        ax.set_aspect("equal")

    EA._draw_bogota_basemap(axes[0], mvi, zones_view, bounds, road_color=ROAD, road_alpha=0.19, road_lw=0.052)
    zones_view.boundary.plot(ax=axes[0], color="#d6dde0", linewidth=0.16, alpha=0.92, zorder=2)
    axes[0].scatter(origins_view.geometry.x, origins_view.geometry.y, s=13, color=GREEN, edgecolor=PAPER, linewidth=0.25, alpha=0.92, zorder=4)
    chargers_view["alias"] = chargers_view["site_name"].map(_charger_alias)
    chargers_view["color"] = chargers_view["site_name"].map(_charger_color)
    label_offsets = {
        "C1": (13, -10),
        "C2": (13, 11),
        "C3": (12, 9),
        "C4": (9, -14),
        "C5": (12, -8),
    }
    chargers_view.plot(ax=axes[0], color=chargers_view["color"], marker="^", markersize=54, edgecolor=PAPER, linewidth=0.55, zorder=5)
    for _, row in chargers_view.iterrows():
        axes[0].annotate(
            row["alias"],
            (row.geometry.x, row.geometry.y),
            xytext=label_offsets.get(row["alias"], (7, 7)),
            textcoords="offset points",
            fontsize=5.8,
            color=INK,
            arrowprops={"arrowstyle": "-", "color": "#7d878d", "linewidth": 0.35, "shrinkA": 0, "shrinkB": 4},
            bbox={"facecolor": PAPER, "edgecolor": "none", "alpha": 0.72, "pad": 0.45},
            zorder=8,
        )
    axes[0].set_xlim(xmin, xmax)
    axes[0].set_ylim(ymin, ymax)
    _clean_map(axes[0])
    axes[0].text(0.020, 0.055, "Origins: 24\nChargers: 5", transform=axes[0].transAxes, fontsize=5.45, color=INK, bbox={"facecolor": PAPER, "edgecolor": "none", "alpha": 0.86, "pad": 2.0})

    EA._draw_bogota_basemap(axes[1], mvi, zones_view, bounds, road_color=ROAD, road_alpha=0.17, road_lw=0.052)
    zones_view.boundary.plot(ax=axes[1], color="#d6dde0", linewidth=0.14, alpha=0.9, zorder=2)
    for charger_name, subset in safe_routes.groupby("charger_name"):
        subset.plot(ax=axes[1], color=_charger_color(charger_name), linewidth=1.05, alpha=0.72, label=_charger_alias(charger_name), zorder=4)
    truck_starts: list[tuple[float, float, str]] = []
    for charger_name, subset in safe_routes.groupby("charger_name"):
        subset = subset.loc[~subset.geometry.is_empty].copy()
        if subset.empty:
            continue
        longest = subset.iloc[int(np.argmax(subset.geometry.length.to_numpy()))]
        lines = list(EA._line_geometries(longest.geometry))
        if not lines:
            continue
        line = max(lines, key=lambda geom: geom.length)
        if len(line.coords) == 0:
            continue
        x0, y0 = line.coords[0]
        truck_starts.append((x0, y0, _charger_color(charger_name)))
    if truck_starts:
        axes[1].scatter(
            [pt[0] for pt in truck_starts],
            [pt[1] for pt in truck_starts],
            s=48,
            marker=TRUCK_MARKER,
            color=[pt[2] for pt in truck_starts],
            edgecolor=PAPER,
            linewidth=0.50,
            zorder=7,
        )
    chargers_view.plot(ax=axes[1], color=chargers_view["color"], marker="^", markersize=62, edgecolor=PAPER, linewidth=0.58, zorder=6)
    for _, row in chargers_view.iterrows():
        axes[1].annotate(
            row["alias"],
            (row.geometry.x, row.geometry.y),
            xytext=label_offsets.get(row["alias"], (7, 7)),
            textcoords="offset points",
            fontsize=5.8,
            color=INK,
            arrowprops={"arrowstyle": "-", "color": "#7d878d", "linewidth": 0.35, "shrinkA": 0, "shrinkB": 4},
            bbox={"facecolor": PAPER, "edgecolor": "none", "alpha": 0.72, "pad": 0.45},
            zorder=8,
        )
    axes[1].set_xlim(xmin, xmax)
    axes[1].set_ylim(ymin, ymax)
    _clean_map(axes[1])

    colors = [_charger_color(c) for c in dep["charger_name"]]
    y = np.arange(len(dep))
    axes[2].hlines(y, 0, dep["routes"], color=colors, linewidth=2.0, alpha=0.72)
    axes[2].scatter(dep["routes"], y, s=72, color=colors, edgecolor=PAPER, linewidth=0.60, zorder=3)
    axes[2].set_yticks(y, dep["charger_name"])
    axes[2].set_xlabel("Origins")
    axes[2].set_xlim(0, max(12, dep["routes"].max() * 1.20))
    for idx, value in enumerate(dep["routes"]):
        axes[2].text(value + 0.18, idx, f"{int(value)}", va="center", fontsize=6.0)
    _despine(axes[2], grid_axis="x")

    fig.subplots_adjust(left=0.030, right=0.995, bottom=0.145, top=0.855, wspace=0.280)
    _save(fig, output)


def main() -> int:
    _set_style()
    bundle = _load_bundle()
    out = ROOT / "outputs" / "figures"
    _figure_layered_workflow_clean_v2(bundle, out / "fig_trr_01_layered_truck_workflow")
    _figure_case_map_clean_v2(bundle, out / "fig_trr_02_bogota_truck_charger_case")
    _figure_decision_math(bundle, out / "fig_trr_03_masked_action_model")
    _figure_results_robustness(bundle, out / "fig_trr_04_stress_robustness")
    _figure_environment_economics(bundle, out / "fig_trr_05_environment_economics")
    for name in [
        "fig_trr_01_layered_truck_workflow",
        "fig_trr_02_bogota_truck_charger_case",
        "fig_trr_03_masked_action_model",
        "fig_trr_04_stress_robustness",
        "fig_trr_05_environment_economics",
    ]:
        print(f"Saved {out / (name + '.pdf')} and .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
