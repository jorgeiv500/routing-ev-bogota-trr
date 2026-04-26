.PHONY: stage-data download-data build-graph run-routing trr-figures validation operational-extensions robustness-tables malla-summary experiment clean

stage-data:
	python scripts/00_stage_existing_bogota_inputs.py

download-data:
	python scripts/01_download_bogota_open_layers.py

build-graph:
	python scripts/02_build_bogota_routing_graph.py

run-routing:
	python scripts/03_run_seed_routing_experiment.py

trr-figures:
	python scripts/08_build_trr_assets.py
	python scripts/09_build_operational_extensions.py
	python scripts/10_build_robustness_and_sensitivity_tables.py

validation:
	python scripts/07_build_real_freight_validation.py

operational-extensions:
	python scripts/09_build_operational_extensions.py

robustness-tables:
	python scripts/10_build_robustness_and_sensitivity_tables.py

malla-summary:
	python scripts/05_summarize_malla_vial_integral.py

experiment: stage-data download-data build-graph run-routing validation malla-summary trr-figures

clean:
	rm -f outputs/figures/fig_trr_*.pdf outputs/figures/fig_trr_*.png
