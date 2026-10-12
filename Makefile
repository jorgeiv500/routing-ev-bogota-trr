.PHONY: venv stage-data download-data build-graph run-routing trr-figures validation operational-extensions robustness-tables malla-summary experiment repro-envio r1 antes-despues clean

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

# Revisión R1 (C12): 09 sale de este objetivo (clasificador y secuencia de servicio retirados, D3 y D13).
trr-figures:
	$(PYTHON) scripts/08_build_trr_assets.py
	$(PYTHON) scripts/10_build_robustness_and_sensitivity_tables.py

# Solo para reproducir el envío: archivo operativo (07, retirado por D4) y extensiones (09, D3 y D13).
# Ningún objetivo principal los llama.
validation:
	$(PYTHON) scripts/07_build_real_freight_validation.py

operational-extensions:
	$(PYTHON) scripts/09_build_operational_extensions.py

robustness-tables:
	$(PYTHON) scripts/10_build_robustness_and_sensitivity_tables.py

malla-summary:
	$(PYTHON) scripts/05_summarize_malla_vial_integral.py

# Objetivo principal del envío, sin 07 ni 09 desde la revisión R1 (C12).
experiment: stage-data download-data build-graph run-routing malla-summary trr-figures

# Reproduce el envío de abril de 2026 en work/repro_envio/ sin tocar outputs/ ni data/processed/.
repro-envio:
	ROUTING_EV_CONFIG=configs/repro_envio_2026-04.toml $(PYTHON) scripts/02_build_bogota_routing_graph.py
	ROUTING_EV_CONFIG=configs/repro_envio_2026-04.toml $(PYTHON) scripts/03_run_seed_routing_experiment.py
	ROUTING_EV_CONFIG=configs/repro_envio_2026-04.toml $(PYTHON) scripts/10_build_robustness_and_sensitivity_tables.py

# Revisión R1: flujo nuevo con el TOML principal (secciones [paths_r1], [origins], [chargers],
# [traffic] y [energy]). Salidas en data/processed/r1/ y outputs/r1/; no toca outputs/ ni
# data/processed/*.csv del envío. Orden:
#   02 --r1  C4: grafo sin raceway en la mayor componente fuerte; orígenes de D.C. a <= 500 m
#   11       C15: redes de cargadores N5, DC2025 y DC2026
#   12, 12b  C16 (bloque B): tiempos por hora (Waze) y razones día a día (Bitcarrier)
#   13       C17: energía por arista con pendiente y carga útil
#   14 a 18  huecos: aún no existen (se anuncian y no fallan)
r1:
	$(PYTHON) scripts/02_build_bogota_routing_graph.py --r1
	$(PYTHON) scripts/11_build_charger_networks.py
	$(PYTHON) scripts/12_build_hourly_travel_times.py
	$(PYTHON) scripts/12b_build_bitcarrier_day_ratios.py
	$(PYTHON) scripts/13_build_energy_model.py
	@echo "Hueco 14 (C5): conjunto único de candidatos por origen, hora y sitio. Aún no existe."
	@echo "Hueco 15 (C6 a C8, C19): reglas sobre el mismo conjunto factible, Monte Carlo y colas M/M/c. Aún no existe."
	@echo "Hueco 16 (C18): regímenes de información y recurso. Aún no existe."
	@echo "Hueco 17 (C9 a C11): sensibilidad, recarga, CO2 y costo. Aún no existe."
	@echo "Hueco 18 (C13): tablas finales. Hoy solo cubre S0 a S2 (objetivo antes-despues)."

# Tabla de antes y después (especificación de la fase 2, sección 12). S0 es `make repro-envio`;
# S1 corrige la unión de la prioridad; S2 usa los orígenes de D.C. acoplados a <= 500 m.
# 02, 03 y 10 corren con la lógica del envío; cada paso escribe en work/antes_despues/<paso>/.
S1_CONFIG ?= configs/antes_despues_S1.toml
S2_CONFIG ?= configs/antes_despues_S2.toml
antes-despues:
	ROUTING_EV_CONFIG=$(S1_CONFIG) $(PYTHON) scripts/02_build_bogota_routing_graph.py --r1
	ROUTING_EV_CONFIG=$(S1_CONFIG) $(PYTHON) scripts/03_run_seed_routing_experiment.py
	ROUTING_EV_CONFIG=$(S1_CONFIG) $(PYTHON) scripts/10_build_robustness_and_sensitivity_tables.py
	ROUTING_EV_CONFIG=$(S2_CONFIG) $(PYTHON) scripts/02_build_bogota_routing_graph.py --r1
	ROUTING_EV_CONFIG=$(S2_CONFIG) $(PYTHON) scripts/03_run_seed_routing_experiment.py
	ROUTING_EV_CONFIG=$(S2_CONFIG) $(PYTHON) scripts/10_build_robustness_and_sensitivity_tables.py
	$(PYTHON) scripts/18_build_before_after_tables.py

clean:
	rm -f outputs/figures/fig_trr_*.pdf outputs/figures/fig_trr_*.png
