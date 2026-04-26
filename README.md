# Bogotá EV Freight Charger-Access Reproducibility Package

This repository contains the data and code needed to reproduce the Bogotá electric-freight charger-access experiments reported in the associated Transportation Research Record submission.

Public repository URL for data availability:
`https://github.com/jorgeiv500/routing-ev-bogota-trr`

## Scope

The reproducible object is a charger-access decision layer. The package rebuilds or verifies:

- the Bogotá road and freight-origin decision substrate;
- public fast-charger access candidates;
- deterministic battery, outage, delay, and compound stress tests;
- paired Monte Carlo graph states;
- hard-mask versus soft-penalty comparisons;
- battery-binding, threshold, environmental, and operating-cost sensitivity tables;
- operational-extension tables and final figure assets.

The anonymized operating archive used in the manuscript cannot be redistributed. This repository includes only aggregate compatibility tables and schema-facing workflow artifacts for that component.

## Repository Contents

- `configs/`: experiment configuration.
- `data/reference/`: non-restricted reference inputs used by the benchmark.
- `data/processed/`: lightweight processed node tables needed for quick checks.
- `data/validation/`: aggregate or synthetic compatibility files.
- `docs/`: data-source and experiment documentation.
- `outputs/figures/`: final reproducible figure assets.
- `outputs/logs/`: download, staging, graph-build, seed-routing, and reproducibility manifests.
- `outputs/tables/`: generated CSV evidence tables.
- `scripts/`: data staging, graph building, experiments, sensitivity, and figure-generation scripts.
- `src/`: shared configuration loader.

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Rebuild

```bash
make stage-data
make download-data
make build-graph
make run-routing
make validation
make trr-figures
```

For a lighter check after the processed graph and routing outputs already exist:

```bash
make run-routing
make operational-extensions
make robustness-tables
```

## Expected Checks

- 24 UTAM origins.
- Five public fast-charging sites.
- 360 route-charger candidate actions.
- 300 paired Monte Carlo states.
- `safe_graph_decision` has 0 unsafe selected actions and 88 empty feasible sets in Monte Carlo.
- Mean operational time is 29.50 min for `safe_graph_decision`, 30.81 min for `fastest_feasible`, and 32.22 min for `energy_feasible`.

The generated reproducibility manifest is `outputs/logs/trr_reproducibility_manifest.json`.
