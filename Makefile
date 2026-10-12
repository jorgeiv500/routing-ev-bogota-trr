.PHONY: venv stage-data download-data build-graph run-routing trr-figures validation operational-extensions robustness-tables malla-summary experiment repro-envio clean

# Intérprete: el del entorno fijo (.venv, Python 3.13, requirements-lock.txt) si existe;
# si no, el "python" del sistema, como antes. Se puede forzar con `make ... PYTHON=/ruta/python`.
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python)
UV ?= uv

# Crea el entorno fijo desde el lock con hashes.
venv:
	$(UV) venv .venv --python 3.13
	$(UV) pip sync --python .venv/bin/python --require-hashes requirements-lock.txt

stage-data:
	$(PYTHON) scripts/00_stage_existing_bogota_inputs.py

download-data:
	$(PYTHON) scripts/01_download_bogota_open_layers.py

build-graph:
	$(PYTHON) scripts/02_build_bogota_routing_graph.py

run-routing:
	$(PYTHON) scripts/03_run_seed_routing_experiment.py

trr-figures:
	$(PYTHON) scripts/08_build_trr_assets.py
	$(PYTHON) scripts/09_build_operational_extensions.py
	$(PYTHON) scripts/10_build_robustness_and_sensitivity_tables.py

validation:
	$(PYTHON) scripts/07_build_real_freight_validation.py

operational-extensions:
	$(PYTHON) scripts/09_build_operational_extensions.py

robustness-tables:
	$(PYTHON) scripts/10_build_robustness_and_sensitivity_tables.py

malla-summary:
	$(PYTHON) scripts/05_summarize_malla_vial_integral.py

experiment: stage-data download-data build-graph run-routing validation malla-summary trr-figures

# Reproduce el envío de abril de 2026 en work/repro_envio/ sin tocar outputs/ ni data/processed/.
repro-envio:
	ROUTING_EV_CONFIG=configs/repro_envio_2026-04.toml $(PYTHON) scripts/02_build_bogota_routing_graph.py
	ROUTING_EV_CONFIG=configs/repro_envio_2026-04.toml $(PYTHON) scripts/03_run_seed_routing_experiment.py
	ROUTING_EV_CONFIG=configs/repro_envio_2026-04.toml $(PYTHON) scripts/10_build_robustness_and_sensitivity_tables.py

clean:
	rm -f outputs/figures/fig_trr_*.pdf outputs/figures/fig_trr_*.png
