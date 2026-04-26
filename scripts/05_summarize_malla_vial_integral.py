from __future__ import annotations

from pathlib import Path
import sys

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from shapely import affinity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402


SENTIDO_LABELS = {
    "B": "Bidirectional",
    "FT": "Forward",
    "TF": "Reverse",
    "SD": "No data",
    "N": "Not vehicular",
}

ESTADO_LABELS = {
    "B": "Good",
    "M": "Poor",
    "R": "Regular",
    "SD": "No data",
}


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "figure.facecolor": "#fbfaf7",
            "axes.facecolor": "#fbfaf7",
            "savefig.facecolor": "#fbfaf7",
            "axes.edgecolor": "#25323b",
            "axes.labelcolor": "#25323b",
            "text.color": "#25323b",
            "xtick.color": "#25323b",
            "ytick.color": "#25323b",
        }
    )


def _rotate(gdf: gpd.GeoDataFrame, degrees: float, origin=None) -> gpd.GeoDataFrame:
    if abs(degrees) < 1e-9:
        return gdf
    rotated = gdf.copy()
    base_origin = origin if origin is not None else rotated.geometry.union_all().centroid
    rotated["geometry"] = rotated.geometry.apply(lambda geom: affinity.rotate(geom, degrees, origin=base_origin))
    return rotated


def _summary_by_column(mvi: gpd.GeoDataFrame, column: str, label_map: dict[str, str] | None = None) -> pd.DataFrame:
    rows = []
    for value, count in mvi[column].fillna("NA").astype(str).value_counts().items():
        subset = mvi.loc[mvi[column].fillna("NA").astype(str).eq(value)]
        rows.append(
            {
                "attribute": column,
                "value": value,
                "label": label_map.get(value, value) if label_map else value,
                "segments": int(count),
                "length_km": float(subset.geometry.length.sum() / 1000.0),
            }
        )
    return pd.DataFrame(rows)


def _plot_mvi(mvi: gpd.GeoDataFrame, output_path: Path) -> None:
    _set_style()
    work = mvi.loc[mvi.geometry.notna()].copy()
    work["speed_class"] = work["MVI_VELREG"].fillna(0).astype(float).map(
        {0.0: "No speed", 30.0: "30 km/h", 60.0: "60 km/h"}
    ).fillna("Other")
    colors = {
        "No speed": "#c9c0ad",
        "30 km/h": "#58707a",
        "60 km/h": "#9c3d3c",
        "Other": "#db8a65",
    }
    origin = work.geometry.union_all().centroid
    work = _rotate(work, -28.0, origin)

    fig, ax = plt.subplots(figsize=(13.8, 7.2))
    for label, color in colors.items():
        subset = work.loc[work["speed_class"].eq(label)]
        if subset.empty:
            continue
        subset.plot(ax=ax, color=color, linewidth=0.16 if label != "60 km/h" else 0.32, alpha=0.70)
    ax.set_axis_off()
    ax.set_title("Official Malla Vial Integral by regulated speed attribute", fontsize=14, pad=10)
    handles = [Line2D([0], [0], color=color, linewidth=2, label=label) for label, color in colors.items()]
    ax.legend(handles=handles, frameon=False, loc="lower left", ncol=2, fontsize=9)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    raw_dir = ROOT / cfg["paths"]["raw_dir"]
    tables_dir = ROOT / cfg["paths"]["tables_dir"]
    figures_dir = ROOT / cfg["paths"]["figures_dir"]
    docs_dir = ROOT / "docs"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    mvi = gpd.read_file(raw_dir / "malla_vial_integral_sdm.geojson").to_crs(epsg=int(cfg["project"]["map_epsg"]))
    mvi["segment_length_m"] = mvi.geometry.length

    summary = pd.DataFrame(
        [
            {"metric": "segments", "value": len(mvi)},
            {"metric": "total_length_km", "value": mvi["segment_length_m"].sum() / 1000.0},
            {"metric": "segments_with_regulated_speed", "value": int(mvi["MVI_VELREG"].notna().sum())},
            {"metric": "segments_with_lane_count", "value": int(mvi["MVINUMC"].notna().sum())},
            {"metric": "segments_with_direction", "value": int(mvi["MVISVIA"].notna().sum())},
        ]
    )
    summary.to_csv(tables_dir / "table_malla_vial_integral_summary.csv", index=False)

    detail = pd.concat(
        [
            _summary_by_column(mvi, "MVISVIA", SENTIDO_LABELS),
            _summary_by_column(mvi, "MVIEVIA", ESTADO_LABELS),
            _summary_by_column(mvi, "MVI_VELREG"),
            _summary_by_column(mvi, "MVINUMC"),
            _summary_by_column(mvi, "MVITIPO"),
        ],
        ignore_index=True,
    )
    detail.to_csv(tables_dir / "table_malla_vial_integral_attributes.csv", index=False)
    _plot_mvi(mvi, figures_dir / "fig_malla_vial_integral_official.png")

    docs_dir.joinpath("malla_vial_integral_download.md").write_text(
        "\n".join(
            [
                "# Malla Vial Integral Download",
                "",
                "The official `Malla Vial Integral Bogota D.C` ArcGIS REST layer was downloaded from:",
                "",
                "`https://services2.arcgis.com/NEwhEo9GGSHXcRXV/arcgis/rest/services/Malla_Vial_Integral_Bogota_D_C/FeatureServer/0`",
                "",
                "## Local Files",
                "",
                "- `data/raw/bogota/malla_vial_integral_sdm.geojson`",
                "- `outputs/tables/table_malla_vial_integral_summary.csv`",
                "- `outputs/tables/table_malla_vial_integral_attributes.csv`",
                "- `outputs/figures/fig_malla_vial_integral_official.png`",
                "",
                "## Key Counts",
                "",
                "```text",
                summary.to_string(index=False),
                "```",
                "",
                "This layer should be used as the official road-attribute reference. The operational routing graph remains OSM-derived because it is already routable; the official layer provides direction, lane, speed, road-state and cargo-restriction attributes for enrichment and validation.",
            ]
        ),
        encoding="utf-8",
    )

    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
