.PHONY: venv stage-data download-data download-fabdem build-graph run-routing trr-figures validation operational-extensions robustness-tables malla-summary experiment repro-envio r1 antes-despues etapa2 m21 clean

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
# [traffic], [energy], [candidates], [experiment] y [before_after]). Salidas en data/processed/r1/ y
# outputs/r1/; no toca outputs/ ni data/processed/*.csv del envío. Orden:
#   02 --r1  C4: grafo sin raceway ni vías exclusivas de buses, en la mayor componente fuerte; orígenes de D.C. a <= 500 m
#   11       C15, D24, D25: redes N5, DC2025 y DC2026; potencia base solo de campos CCS
#   12, 12b  C16: tiempos por hora (Waze) y razones día a día (Bitcarrier); aristas del GeoParquet de 02 --r1
#   13       C17: energía con pendiente (Copernicus GLO-30) y 13 --dem fabdem (FABDEM; teselas con `make download-fabdem`)
#   13b      D23: comparación de los DEM y validación de la especificación 4b (veredicto del modelo principal)
#   14       C5: conjunto único de candidatos por origen, hora y sitio
#   15       C6 a C8, C19: Monte Carlo S5; --paso D25 (compatibilidad CCS frente a GB/T en DC2025)
#   15b      especificación 3.4: caminos recalculados con el tráfico del día en los primeros 50 estados
#   16       RQ1, RQ2, C7, diagnóstico, convergencia y D25
#   Etapa 2: objetivo `make etapa2` (después de `make r1` y `make antes-despues`).
r1:
	$(PYTHON) scripts/02_build_bogota_routing_graph.py --r1
	$(PYTHON) scripts/11_build_charger_networks.py
	$(PYTHON) scripts/12_build_hourly_travel_times.py
	$(PYTHON) scripts/12b_build_bitcarrier_day_ratios.py
	$(PYTHON) scripts/13_build_energy_model.py
	$(PYTHON) scripts/13_build_energy_model.py --dem fabdem
	$(PYTHON) scripts/13b_compare_dem_models.py
	$(PYTHON) scripts/14_build_candidate_set.py
	$(PYTHON) scripts/15_run_feasibility_ranking_experiment.py
	$(PYTHON) scripts/15_run_feasibility_ranking_experiment.py --paso D25
	$(PYTHON) scripts/15b_check_path_reoptimization.py
	$(PYTHON) scripts/16_summarize_rq1_rq2.py

# Teselas FABDEM V1-2 que cubren Bogotá (D23), por rangos HTTP desde data.bris.ac.uk.
download-fabdem:
	$(PYTHON) scripts/13a_download_fabdem_tiles.py

# Tabla de antes y después (especificación de la fase 2, sección 12). S0 es `make repro-envio`;
# S1 corrige la unión de la prioridad; S2 usa los orígenes de D.C. acoplados a <= 500 m; S2b quita del
# grafo las vías exclusivas de buses. 02, 03 y 10 corren con la lógica del envío; cada paso escribe en
# work/antes_despues/<paso>/. S3 y S4 corren con el motor nuevo (15 --paso); S5 es la corrida de `make r1`.
S1_CONFIG ?= configs/antes_despues_S1.toml
S2_CONFIG ?= configs/antes_despues_S2.toml
S2B_CONFIG ?= configs/antes_despues_S2b.toml
antes-despues:
	ROUTING_EV_CONFIG=$(S1_CONFIG) $(PYTHON) scripts/02_build_bogota_routing_graph.py --r1
	ROUTING_EV_CONFIG=$(S1_CONFIG) $(PYTHON) scripts/03_run_seed_routing_experiment.py
	ROUTING_EV_CONFIG=$(S1_CONFIG) $(PYTHON) scripts/10_build_robustness_and_sensitivity_tables.py
	ROUTING_EV_CONFIG=$(S2_CONFIG) $(PYTHON) scripts/02_build_bogota_routing_graph.py --r1
	ROUTING_EV_CONFIG=$(S2_CONFIG) $(PYTHON) scripts/03_run_seed_routing_experiment.py
	ROUTING_EV_CONFIG=$(S2_CONFIG) $(PYTHON) scripts/10_build_robustness_and_sensitivity_tables.py
	ROUTING_EV_CONFIG=$(S2B_CONFIG) $(PYTHON) scripts/02_build_bogota_routing_graph.py --r1
	ROUTING_EV_CONFIG=$(S2B_CONFIG) $(PYTHON) scripts/03_run_seed_routing_experiment.py
	ROUTING_EV_CONFIG=$(S2B_CONFIG) $(PYTHON) scripts/10_build_robustness_and_sensitivity_tables.py
	$(PYTHON) scripts/15_run_feasibility_ranking_experiment.py --paso S3
	$(PYTHON) scripts/15_run_feasibility_ranking_experiment.py --paso S4
	$(PYTHON) scripts/18_build_before_after_tables.py

# Etapa 2 de la revisión R1 ([stage2] y [co2_cost] del TOML). Orden:
#   17       C18: matriz de caminos entre sitios por hora (distancia, energía, tiempo de la hora de salida)
#   19       descomposición de S4 a S5 (N5, factorial 2^4); corridas principales con demanda fija y adaptada
#            (RQ1, RQ2 y RQ3 con regímenes de información y recurso; costo, mapa por UTAM y criticidad); sensibilidad C9
#   20       tablas de la descomposición, RQ1 con dos demandas, RQ3, C9 y D22
#   21       C11: CO2 por electrificar, por regla y por información; costo de energía con la tarifa pública
#   18       tabla de antes y después con los pasos intermedios S4' y S4a a S4d
etapa2:
	$(PYTHON) scripts/17_build_site_to_site_paths.py
	$(PYTHON) scripts/19_run_stage2_experiments.py --tarea descomposicion
	$(PYTHON) scripts/19_run_stage2_experiments.py --tarea principal --demanda fixed
	$(PYTHON) scripts/19_run_stage2_experiments.py --tarea principal --demanda adaptive
	$(PYTHON) scripts/19_run_stage2_experiments.py --tarea sensibilidad --variante todas
	$(PYTHON) scripts/20_summarize_stage2.py
	$(PYTHON) scripts/21_build_co2_energy_cost.py
	$(PYTHON) scripts/18_build_before_after_tables.py

# Hallazgo M2-1 (ronda 6): régimen availability_functional ([stage2.m21]), nivel base, min(T+W), mismos estados.
# Requiere las salidas de 17 y de las corridas principales de etapa2.
m21:
	PYTHONHASHSEED=0 $(PYTHON) scripts/19_run_stage2_experiments.py --tarea m21 --demanda fixed
	PYTHONHASHSEED=0 $(PYTHON) scripts/19_run_stage2_experiments.py --tarea m21 --demanda adaptive
	$(PYTHON) scripts/20_summarize_stage2.py --solo m21

clean:
	rm -f outputs/figures/fig_trr_*.pdf outputs/figures/fig_trr_*.png
