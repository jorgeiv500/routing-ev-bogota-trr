# Reproducibility Notes

This package supports independent checks of the Bogotá electric-freight charger-access experiment.

## Claim Boundary

The package reproduces public graph construction, route-charger candidate generation, deterministic stress tests, Monte Carlo state evaluation, hard-mask versus soft-penalty comparisons, sensitivity tables, final figure assets, and aggregate archive-compatibility outputs.

It does not redistribute the private operating archive. It also does not claim to reproduce a full multi-stop EVRPTW solver, a deployed learned policy, a citywide air-quality model, or an audited before-after operating study.

## Full Workflow

```bash
make stage-data
make download-data
make build-graph
make run-routing
make validation
make trr-figures
```

The `trr-figures` target refreshes the final figure assets and robustness/sensitivity tables.

## Quick Workflow

After the public graph and seed routing outputs are present:

```bash
make run-routing
make operational-extensions
make robustness-tables
```

## Evidence Tables

Primary CSV outputs are under `outputs/tables/`. The core robustness and sensitivity checks are:

- `table_feasibility_failure_decomposition.csv`
- `table_feasibility_failure_by_monte_carlo_state.csv`
- `table_soft_penalty_comparison.csv`
- `table_monte_carlo_state_distributions.csv`
- `table_monte_carlo_robustness_ci.csv`
- `table_battery_binding_stress.csv`
- `table_threshold_sensitivity.csv`
- `table_environment_cost_sensitivity.csv`
- `table_vehicle_charger_access_assumptions.csv`

## Figure Assets

Final figure assets are under `outputs/figures/`:

- `fig_trr_01_layered_truck_workflow.pdf`
- `fig_trr_02_bogota_truck_charger_case.pdf`
- `fig_trr_03_masked_action_model.pdf`
- `fig_trr_04_stress_robustness.pdf`
- `fig_trr_05_environment_economics.pdf`
- `fig_trr_06_operational_extensions.pdf`

## Data Access

Public layers are downloaded or staged by the scripts and documented in `docs/04_bogota_data_source_matrix.md` and `outputs/logs/*manifest.json`.

The anonymized operating archive cannot be redistributed. The public package therefore includes aggregate outputs and schema-facing workflow artifacts, not private shipment records.
