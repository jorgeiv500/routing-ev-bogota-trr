# Dataset Inventory

Verification date: `2026-04-24`.

## Downloaded Bogotá Layers

- `data/raw/bogota/osm_bogota_drive_ways.geojson`: OSM drive-road ways downloaded from Overpass.
- `data/raw/bogota/malla_vial_integral_sdm.geojson`: official SDM/IDECA Malla Vial Integral downloaded from ArcGIS REST.
- `data/raw/bogota/malla_vial_intermedia_pot.gpkg`: official POT intermediate road layer from Datos Abiertos Bogotá.
- `data/raw/bogota/zonas_cargue_descargue.geojson`: official loading/unloading zones from SDM ArcGIS.
- `data/raw/bogota/capacidad_electrica_pot.geojson`: POT electrical-capacity proxy layer.
- `data/raw/bogota/estado_superficial_vial.csv`: IDU/IDECA road surface-condition table.
- `data/raw/bogota/conteo_vehiculos_cgt.geojson`: CGT vehicle-count sensor point layer.

## Staged Reference Inputs

- UTAM geometry and freight-priority surfaces staged under `data/reference/bogota/`.
- Social-vulnerability, travel-time, temporal-attention, venue-priority, public fast-charger, and EV-growth files staged under `data/reference/bogota/`.

## Graph Snapshot

- OSM ways: `96,524`
- Directed edges: `754,089`
- Nodes: `401,053`
- Total directed length: `21,799.9` km
- Largest weak component nodes: `398,267`

## Seed Routing Outputs

- `outputs/tables/table_seed_route_results.csv`
- `outputs/tables/table_seed_route_summary.csv`
- `outputs/tables/table_seed_charger_dependency.csv`
- `outputs/tables/table_safe_policy_candidate_actions.csv`
