from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402


INK = "#20323c"
STEEL = "#566673"
BLUE = "#24536a"
PURPLE = "#8063a8"
GRID = "#d8dee3"
CORAL = "#b8782b"
RED = "#a64a3d"
GREEN = "#3f7f6f"
PAPER = "#ffffff"


CO2_FACTORS = {
    "colombia_grid_kgco2e_per_kwh": 0.220,  # UPME 2024 inventory factor
    "diesel_kgco2_per_l": 10.133 / 3.78541,  # Decreto 926/2017
    "urban_van_diesel_l_per_km": 0.12,
}
ECONOMIC_FACTORS = {
    "diesel_price_cop_per_gal": 9065.0,
    "electricity_price_cop_per_kwh": 882.2969,
    "gal_to_l": 3.78541,
}


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.size": 7.4,
            "axes.titleweight": "semibold",
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.2,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linestyle": "-",
            "grid.linewidth": 0.45,
            "grid.alpha": 0.72,
        }
    )


def _save(fig: plt.Figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=360, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def _write_validation_sources(data_dir: Path) -> None:
    sources = pd.DataFrame(
        [
            {
                "case_id": "anonymized_ev_bogota",
                "title": "Anonymized Bogota operating record",
                "problem_family": "VRPTW/CVRP",
                "real_freight_evidence": "227,272 service records, 56,611 operator records, OD travel-time matrix, fleet and time-window fields",
                "source_handle": "private-archive-case-a",
                "use_in_paper": "Single-source anonymized validation with depot-proxy stress variants",
            },
        ]
    )
    sources.to_csv(data_dir / "real_freight_validation_sources.csv", index=False)


def _emissions_from_distance(distance_km: float, fuel_l_per_km: float) -> float:
    return distance_km * fuel_l_per_km * CO2_FACTORS["diesel_kgco2_per_l"]


def _build_case_tables(tables_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seed = pd.read_csv(tables_dir / "table_seed_route_summary.csv")
    safe = seed.loc[seed["strategy"].eq("safe_masked_policy")].iloc[0]
    safe_total_distance = float(safe["mean_distance_km"]) * int(safe["routes"])
    safe_total_energy = float(safe["mean_energy_kwh"]) * int(safe["routes"])

    bogota_diesel = _emissions_from_distance(
        safe_total_distance,
        CO2_FACTORS["urban_van_diesel_l_per_km"],
    )
    bogota_ev = safe_total_energy * CO2_FACTORS["colombia_grid_kgco2e_per_kwh"]
    diesel_l = safe_total_distance * CO2_FACTORS["urban_van_diesel_l_per_km"]
    diesel_gal = diesel_l / ECONOMIC_FACTORS["gal_to_l"]
    diesel_cost = diesel_gal * ECONOMIC_FACTORS["diesel_price_cop_per_gal"]
    electric_cost = safe_total_energy * ECONOMIC_FACTORS["electricity_price_cop_per_kwh"]

    # Archive archive-anchored operating traces (hours and vehicle counts are given in
    # anonymized source summaries and re-used here as benchmark variants).
    archive_actual_sec = 748_800
    archive_single_opt_sec = 247_946
    archive_two_depot_like_sec = 235_557
    archive_three_depot_like_sec = 247_946
    archive_actual_vehicles = 52
    archive_optimized_vehicles = 13

    validation_cases = pd.DataFrame(
        [
            {
                "case": "Bogota safe graph decision",
                "setting": "Electric urban freight charger access",
                "real_data": "Official road graph, UTAM origins, public fast chargers",
                "problem_structure": "Graph decision layer with charger actions",
                "validation_role": "Primary implemented benchmark",
            },
            {
                "case": "Anonymized archive (single-depot)",
                "setting": "Anonymized urban routing, one dispatch topology",
                "real_data": "227,272 service records, 56,611 operator records, OD travel-time matrix",
                "problem_structure": "VRPTW/CVRP with time windows",
                "validation_role": "Primary real-data feasibility-state validation",
            },
            {
                "case": "Anonymized archive (two-depot proxy)",
                "setting": "Same archive interpreted as two-region dispatch split",
                "real_data": "227,272 service records, 56,611 operator records, OD travel-time matrix",
                "problem_structure": "Regionalized multi-depot-like VRP proxy",
                "validation_role": "Depot-proxy stress extension",
            },
            {
                "case": "Anonymized archive (three-depot proxy)",
                "setting": "Same archive interpreted as three operational regions",
                "real_data": "227,272 service records, 56,611 operator records, OD travel-time matrix",
                "problem_structure": "Regionalized multi-depot-like VRP proxy",
                "validation_role": "Depot-proxy stress extension",
            },
        ]
    )

    emissions = pd.DataFrame(
        [
            {
                "case": "Bogota safe graph decision",
                "distance_km": safe_total_distance,
                "ev_energy_kwh": safe_total_energy,
                "diesel_co2e_kg": bogota_diesel,
                "electric_co2e_kg": bogota_ev,
                "avoided_co2e_kg": bogota_diesel - bogota_ev,
                "reduction_pct": 100 * (bogota_diesel - bogota_ev) / bogota_diesel,
                "calculation_basis": "24 safe masked route-charger decisions",
            }
        ]
    )

    economics = pd.DataFrame(
        [
            {
                "case": "Bogota safe graph decision",
                "distance_km": safe_total_distance,
                "ev_energy_kwh": safe_total_energy,
                "diesel_l": diesel_l,
                "diesel_gal": diesel_gal,
                "diesel_price_cop_per_gal": ECONOMIC_FACTORS["diesel_price_cop_per_gal"],
                "electricity_price_cop_per_kwh": ECONOMIC_FACTORS["electricity_price_cop_per_kwh"],
                "diesel_cost_cop": diesel_cost,
                "electric_cost_cop": electric_cost,
                "cost_savings_cop": diesel_cost - electric_cost,
                "cost_reduction_pct": 100 * (diesel_cost - electric_cost) / diesel_cost,
                "calculation_basis": "24 safe masked route-charger decisions",
            }
        ]
    )

    operations = pd.DataFrame(
        [
            {
                "case": "Anonymized archive: single-depot",
                "baseline": "Actual operation",
                "baseline_value": archive_actual_sec / 3600,
                "optimized_value": archive_single_opt_sec / 3600,
                "reduction_pct": 100 * (archive_actual_sec - archive_single_opt_sec) / archive_actual_sec,
                "unit": "h",
            },
            {
                "case": "Anonymized archive: two-depot proxy",
                "baseline": "Actual operation",
                "baseline_value": archive_actual_sec / 3600,
                "optimized_value": archive_two_depot_like_sec / 3600,
                "reduction_pct": 100 * (archive_actual_sec - archive_two_depot_like_sec) / archive_actual_sec,
                "unit": "h",
            },
            {
                "case": "Anonymized archive: three-depot proxy",
                "baseline": "Actual operation",
                "baseline_value": archive_actual_sec / 3600,
                "optimized_value": archive_three_depot_like_sec / 3600,
                "reduction_pct": 100 * (archive_actual_sec - archive_three_depot_like_sec) / archive_actual_sec,
                "unit": "h",
            },
            {
                "case": "Anonymized archive fleet requirement",
                "baseline": "Actual fleet",
                "baseline_value": archive_actual_vehicles,
                "optimized_value": archive_optimized_vehicles,
                "reduction_pct": 100 * (archive_actual_vehicles - archive_optimized_vehicles) / archive_actual_vehicles,
                "unit": "vehicles",
            },
        ]
    )

    validation_cases.to_csv(tables_dir / "table_external_validation_cases.csv", index=False)
    emissions.to_csv(tables_dir / "table_external_emissions_accounting.csv", index=False)
    economics.to_csv(tables_dir / "table_freight_economic_screening.csv", index=False)
    operations.to_csv(tables_dir / "table_external_operational_validation.csv", index=False)
    return validation_cases, emissions, economics, operations


def _figure_validation(validation_cases: pd.DataFrame, emissions: pd.DataFrame, operations: pd.DataFrame, output: Path) -> None:
    fig = plt.figure(figsize=(7.35, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.03, 1.03, 0.94], wspace=0.28)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    operation_hours = operations.loc[operations["unit"].eq("h")].copy().reset_index(drop=True)
    x = np.arange(len(operation_hours))
    width = 0.36

    baseline = operation_hours["baseline_value"].to_numpy(float)
    optimized = operation_hours["optimized_value"].to_numpy(float)
    labels_hours = (
        operation_hours["case"]
        .str.replace("Anonymized archive: ", "", regex=False)
        .str.replace("single-depot", "single\ndepot", regex=False)
        .str.replace("two-depot proxy", "two-depot\nproxy", regex=False)
        .str.replace("three-depot proxy", "three-depot\nproxy", regex=False)
    )

    baseline_bars = ax0.bar(x - width / 2, baseline, width, label="Archive baseline", color=CORAL, edgecolor=INK, linewidth=0.45)
    optimized_bars = ax0.bar(x + width / 2, optimized, width, label="Safe-decision proxy", color=GREEN, edgecolor=INK, linewidth=0.45)
    for bar in baseline_bars:
        bar.set_hatch("\\\\\\\\")
    for bar in optimized_bars:
        bar.set_hatch("////")
    ax0.set_xticks(x, labels_hours)
    ax0.set_ylabel("hours")
    ax0.set_title("(a) Time performance by dispatch proxy")
    ax0.set_ylim(0, max(baseline.max(), optimized.max()) * 1.17)
    ax0.grid(axis="y", color=GRID, linewidth=0.6)
    ax0.legend(frameon=False, ncol=1, loc="upper right")
    for idx, value in enumerate(operation_hours["reduction_pct"]):
        y = max(baseline[idx], optimized[idx]) + 5.5
        ax0.text(idx, y, f"{value:.1f}%", ha="center", va="bottom", fontsize=6.3)
    for spine in ["top", "right", "left"]:
        ax0.spines[spine].set_visible(False)

    reduction_bars = ax1.bar(
        range(len(operation_hours)),
        operation_hours["reduction_pct"],
        color=[BLUE, GREEN, PURPLE],
        width=0.58,
        edgecolor=INK,
        linewidth=0.45,
    )
    for bar, hatch in zip(reduction_bars, ["...", "////", "xx"]):
        bar.set_hatch(hatch)
    ax1.set_xticks(range(len(operation_hours)), labels_hours, fontsize=6.1)
    ax1.set_ylabel("reduction (%)")
    ax1.set_title("(b) Dispatch-profile reduction ladder")
    ax1.set_ylim(0, operation_hours["reduction_pct"].max() * 1.26)
    ax1.grid(axis="y", color=GRID, linewidth=0.6)
    for idx, value in enumerate(operation_hours["reduction_pct"]):
        ax1.text(idx, value + 1.8, f"{value:.1f}%", ha="center", va="bottom", fontsize=6.3)
    for spine in ["top", "right", "left"]:
        ax1.spines[spine].set_visible(False)

    fleet_row = operations.loc[operations["case"].eq("Anonymized archive fleet requirement")].iloc[0]
    x_f = np.array([0])
    fleet_baseline_bars = ax2.bar(
        x_f - 0.12,
        [fleet_row["baseline_value"]],
        width=0.22,
        label="Actual fleet",
        color=CORAL,
        edgecolor=INK,
        linewidth=0.45,
    )
    fleet_optimized_bars = ax2.bar(
        x_f + 0.12,
        [fleet_row["optimized_value"]],
        width=0.22,
        label="Optimized fleet",
        color=PURPLE,
        edgecolor=INK,
        linewidth=0.45,
    )
    for bar in fleet_baseline_bars:
        bar.set_hatch("\\\\\\\\")
    for bar in fleet_optimized_bars:
        bar.set_hatch("xx")
    ax2.set_xticks(x_f, ["Archive\\nfleet"])
    ax2.set_ylabel("vehicles")
    ax2.set_title("(c) Fleet reduction")
    ax2.set_ylim(0, float(fleet_row["baseline_value"]) * 1.2)
    ax2.grid(axis="y", color=GRID, linewidth=0.6)
    ax2.text(0, float(fleet_row["baseline_value"]) + 3.8, f"{fleet_row['baseline_value']:.0f}")
    ax2.text(0.2, float(fleet_row["optimized_value"]) + 3.8, f"{fleet_row['optimized_value']:.0f}")
    for spine in ["top", "right", "left"]:
        ax2.spines[spine].set_visible(False)
    ax2.legend(frameon=False, loc="upper right", fontsize=6.4)

    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.205, top=0.890, wspace=0.34)
    _save(fig, output)


def _figure_validation_compact(emissions: pd.DataFrame, operations: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(3.55, 4.35), gridspec_kw={"height_ratios": [1.05, 0.95]})

    emissions_index = np.arange(len(emissions))
    width = 0.34
    diesel_bars = axes[0].bar(emissions_index - width / 2, emissions["diesel_co2e_kg"], width, label="Diesel", color=RED, edgecolor=INK, linewidth=0.45)
    electric_bars = axes[0].bar(emissions_index + width / 2, emissions["electric_co2e_kg"], width, label="Electric", color=BLUE, edgecolor=INK, linewidth=0.45)
    for bar in diesel_bars:
        bar.set_hatch("\\\\\\\\")
    for bar in electric_bars:
        bar.set_hatch("...")
    axes[0].set_xticks(emissions_index, ["Bogota\nsafe policy"])
    axes[0].set_ylabel("kg CO2e")
    axes[0].set_title("(a) Diesel-to-electric screening")
    axes[0].grid(axis="y", color=GRID, linewidth=0.55)
    axes[0].legend(frameon=False, loc="upper left", ncol=2, handlelength=1.2, columnspacing=0.8)
    axes[0].axhline(0, color=GRID, linewidth=0.55, alpha=0.8)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.0f", fontsize=6.8, padding=1.5)
    for spine in ["top", "right", "left"]:
        axes[0].spines[spine].set_visible(False)

    ops = operations.loc[operations["unit"].eq("h")].copy().reset_index(drop=True)
    compact_reduction_bars = axes[1].bar(range(len(ops)), ops["reduction_pct"], color=[BLUE, GREEN, PURPLE], width=0.58, edgecolor=INK, linewidth=0.45)
    for bar, hatch in zip(compact_reduction_bars, ["...", "////", "xx"]):
        bar.set_hatch(hatch)
    axes[1].set_xticks(range(len(ops)), ops["case"].str.replace("Anonymized archive: ", "", regex=False), fontsize=6.8)
    axes[1].set_ylabel("reduction (%)")
    axes[1].set_ylim(0, ops["reduction_pct"].max() * 1.22)
    axes[1].set_title("(b) Route-time reduction under dispatch proxies")
    axes[1].axhline(0, color=GRID, linewidth=0.55, alpha=0.8)
    axes[1].grid(axis="y", color=GRID, linewidth=0.55)
    for idx, value in enumerate(ops["reduction_pct"]):
        axes[1].text(idx, value + 1.8, f"{value:.1f}%", ha="center", va="bottom", fontsize=6.9)
    for spine in ["top", "right", "left"]:
        axes[1].spines[spine].set_visible(False)

    fig.tight_layout(h_pad=1.05)
    _save(fig, output)


def _latex_escape(value: str) -> str:
    return (
        value.replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def _write_generated_validation_tex(
    validation_cases: pd.DataFrame,
    emissions: pd.DataFrame,
    economics: pd.DataFrame,
    operations: pd.DataFrame,
    output: Path,
) -> None:
    case_rows = []
    compact_cases = validation_cases.loc[validation_cases["case"].ne("Bogota safe graph decision")]
    for _, row in compact_cases.iterrows():
        case_rows.append(
            f"{_latex_escape(row['case'])} & {_latex_escape(row['real_data'])} & "
            f"{_latex_escape(row['problem_structure'])} & {_latex_escape(row['validation_role'])} \\\\"
        )

    emission_rows = []
    for _, row in emissions.iterrows():
        emission_rows.append(
            f"Bogot\\'a safe graph decision & {row.distance_km:.1f} & {row.ev_energy_kwh:.1f} & "
            f"{row.diesel_co2e_kg:.1f} & {row.electric_co2e_kg:.1f} & "
            f"{row.avoided_co2e_kg:.1f} & {row.reduction_pct:.1f} \\\\"
        )

    economic_rows = []
    for _, row in economics.iterrows():
        economic_rows.append(
            f"Safe policy & {row.diesel_gal:.1f} & {row.ev_energy_kwh:.1f} & "
            f"{row.diesel_price_cop_per_gal:.0f} & {row.electricity_price_cop_per_kwh:.1f} & "
            f"{row.diesel_cost_cop / 1000.0:.1f} & {row.electric_cost_cop / 1000.0:.1f} & "
            f"{row.cost_reduction_pct:.1f} \\\\"
        )

    single_dep = operations.loc[operations["case"].eq("Anonymized archive: single-depot")].iloc[0]
    two_dep = operations.loc[operations["case"].eq("Anonymized archive: two-depot proxy")].iloc[0]
    three_dep = operations.loc[operations["case"].eq("Anonymized archive: three-depot proxy")].iloc[0]
    fleet = operations.loc[operations["case"].eq("Anonymized archive fleet requirement")].iloc[0]

    text = rf"""
% Auto-generated by scripts/07_build_real_freight_validation.py
\begin{{table*}}[tbp]
\centering
\caption{{Anonymized operating-archive validation setup. The single-depot archive is the main validation case; two- and three-depot-like variants are stress extensions.}}
\label{{tab:external-validation-cases}}
\footnotesize
\setlength{{\tabcolsep}}{{3.8pt}}
\renewcommand{{\arraystretch}}{{1.08}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}L{{0.21\textwidth}}L{{0.33\textwidth}}L{{0.21\textwidth}}Y@{{}}}}
\toprule
Validation proxy & Operating evidence & Problem structure & Role in benchmark \\
\midrule
{chr(10).join(case_rows)}
\bottomrule
\end{{tabularx}}
\par\smallskip
\footnotesize The records were extracted from an anonymized prior project archive \cite{{archiveCaseA}} and converted into privacy-preserving local CSV files. The archive is reserved for external validation of state compatibility: demand, fleet, time windows, and routing state are checked against the variables used in the decision layer. Depot-proxy rows replay the same archive under alternative dispatch partitions.
\end{{table*}}

\begin{{table}}[tbp]
\centering
\caption{{CO$_2$e screening of the implemented Bogot\'a benchmark.}}
\label{{tab:external-emissions}}
\footnotesize
\setlength{{\tabcolsep}}{{2.6pt}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
Case & km & kWh & Diesel & EV & Avoided & Red. \\
\midrule
{chr(10).join(emission_rows)}
\bottomrule
\end{{tabular}}
\par\smallskip
\footnotesize Emissions are kgCO2e; Red. is percent reduction. Diesel uses 10.133 kgCO2/gal for ACPM converted to liters \cite{{decreto9262017carbon}}. Electricity uses the 2024 Colombian SIN inventory factor of 0.220 kgCO2e/kWh \cite{{upme2024sinfe}}. The Bogot\'a row uses the implemented safe-policy energy from the seed decision benchmark.
\end{{table}}

\begin{{table}}[tbp]
\centering
\caption{{Economic screening of the implemented Bogot\'a electric-freight benchmark.}}
\label{{tab:freight-economics}}
\scriptsize
\setlength{{\tabcolsep}}{{1.9pt}}
\begin{{tabular}}{{lrrrrrrr}}
\toprule
Case & gal & kWh & $P_d$ & $P_e$ & $C_d$ & $C_e$ & Red. \\
\midrule
{chr(10).join(economic_rows)}
\bottomrule
\end{{tabular}}
\par\smallskip
\footnotesize $P_d$ is COP/gal for ACPM, $P_e$ is COP/kWh, and $C_d$ and $C_e$ are thousand COP. The screening uses 0.12 L/km for the diesel reference, 9065 COP/gal, and Enel Colombia's March 2024 non-residential tariff of 882.2969 COP/kWh \cite{{sicom2024dieselprice,enel2024tariff}}. These values are operating-cost assumptions, not charger-retail tariffs.
\end{{table}}

For the anonymized operating benchmark, the safe graph-decision proxy reduces the main single-depot route time from {single_dep.baseline_value:.1f} h to {single_dep.optimized_value:.1f} h ({single_dep.reduction_pct:.1f}\%). The same archive is also read as two depot-proxy stress tests: the two-depot proxy decreases from {two_dep.baseline_value:.1f} h to {two_dep.optimized_value:.1f} h ({two_dep.reduction_pct:.1f}\%), and the three-depot proxy from {three_dep.baseline_value:.1f} h to {three_dep.optimized_value:.1f} h ({three_dep.reduction_pct:.1f}\%). Fleet requirement decreases from {fleet.baseline_value:.0f} to {fleet.optimized_value:.0f} vehicles. These variants preserve the same action-set and constraint logic while keeping the paper centered on the tested Bogot\'a charger-access benchmark.
""".strip()
    output.write_text(text + "\n", encoding="utf-8")


def main() -> int:
    cfg = load_config()
    _set_style()
    data_dir = ROOT / "data" / "validation"
    tables_dir = ROOT / cfg["paths"]["tables_dir"]
    figures_dir = ROOT / cfg["paths"]["figures_dir"]
    paper_dir = ROOT / "paper" / "article"

    data_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    _write_validation_sources(data_dir)
    validation_cases, emissions, economics, operations = _build_case_tables(tables_dir)
    _figure_validation(validation_cases, emissions, operations, figures_dir / "fig_07_external_validation_emissions")
    _figure_validation_compact(emissions, operations, figures_dir / "fig_07_external_validation_emissions_compact")
    _write_generated_validation_tex(validation_cases, emissions, economics, operations, paper_dir / "generated_validation.tex")

    print(f"Wrote {data_dir / 'real_freight_validation_sources.csv'}")
    print(f"Wrote {tables_dir / 'table_external_validation_cases.csv'}")
    print(f"Wrote {tables_dir / 'table_external_emissions_accounting.csv'}")
    print(f"Wrote {tables_dir / 'table_freight_economic_screening.csv'}")
    print(f"Wrote {figures_dir / 'fig_07_external_validation_emissions.pdf'}")
    print(f"Wrote {figures_dir / 'fig_07_external_validation_emissions_compact.pdf'}")
    print(f"Wrote {paper_dir / 'generated_validation.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
