# Bogotá Data Source Matrix

This matrix separates official open data, restricted data, complementary data, and scenario proxies. Source availability and rules should be rechecked before submission because public portals and mobility regulations change.

Current verification date: `2026-04-24`.

## Source matrix

| Layer | Preferred source | Use in model | Current evidence | Caveat |
|---|---|---|---|---|
| Road graph | OSMnx + OpenStreetMap | Operational routable graph with nodes, directed edges, length, oneway, highway, travel time | NetworkX documents OSMnx street-network download and MultiDiGraph construction: https://networkx.org/documentation/stable/auto_examples/geospatial/plot_osmnx.html | OSM must be validated against official Bogotá layers. |
| Official road attributes | Malla Vial Integral Bogotá, IDECA/SDM | Road class, nomenclature, traffic direction, official hierarchy | IDECA describes it as road-axis lines with road nomenclature, traffic direction, and classification by supported traffic type; formats include Esri REST, WMS, WFS, KMZ, SHP, GPKG, GeoJSON: https://www.ideca.gov.co/recursos/mapas/malla-vial-integral-bogota-dc | Good institutional layer, but may need topology cleaning before routing. |
| Road condition | Estado Superficial Bogotá, IDECA/IDU | Edge penalty for pavement quality or speed/energy degradation | IDECA/IDU describes pavement surface condition using PCI-related classifications: https://www.ideca.gov.co/recursos/mapas/estado-superficial-bogota-dc | Match to road graph by segment geometry. |
| Mobility zones | SIMUR Encuesta de Movilidad 2023 UTAM/ZAT | Zonal demand, aggregation, mobility intensity, temporal profiles | SIMUR lists 2023 household/interception surveys, UTAM/ZAT shapefiles, households, vehicles, people, trips, stages, and indicators: https://www.simur.gov.co/index.php/encuestas-de-movilidad | Passenger mobility is a proxy, not direct freight demand. |
| Freight OD | Bogotá freight OD matrix reports | Calibration of freight generation/attraction and product/time patterns | SDM reporting confirms freight OD matrices and 2015 freight matrix products; Observatorio notes matrices from 2005, 2010, 2015, and 2020: https://observatorio.movilidadbogota.gov.co/tableros/transporte-de-carga | Detailed matrix may require authorization or may not be open in full. |
| Loading/unloading zones | Zonas de Cargue y Descargue Bogotá D.C. | Loading-zone nodes, service feasibility, curbside time windows, illegal-stop penalty | Datos Abiertos Bogotá defines the layer as road segments enabled in established hours for cargo loading/unloading and provides REST, GeoJSON, CSV, KML, SHP: https://datosabiertos.bogota.gov.co/dataset/zonas-de-cargue-y-descargue-bogota-d-c | Metadata page reports no explicit license; verify before publication. |
| Traffic speed | Velocidad Actual en Vía Bogotá D.C. | Dynamic edge travel time and congestion index | Dataset describes average corridor/segment speed for a time interval captured by sensors: https://datosabiertos.bogota.gov.co/dataset/velocidad-actual-en-via-bogota-d-c | Corridor-to-edge matching is required. |
| Vehicle counts | Conteo Vehículos CGT Bogotá D.C. | Volume/congestion calibration | ArcGIS service exists for CGT vehicle counts: https://services2.arcgis.com/NEwhEo9GGSHXcRXV/arcgis/rest/services/Conteo_Vehiculos_CGT_Bogot%C3%A1_D_C/FeatureServer/0 | Confirm fields, update frequency, and completeness before use. |
| Elevation/slope | Modelo Digital de Terreno zona urbana Bogotá 2020 | Edge slope, elevation gain, energy model | IDECA describes a 0.50 m raster grid covering Bogotá D.C.: https://www.ideca.gov.co/recursos/mapas/modelo-digital-terreno-de-la-zona-urbana-bogota-bogota-dc-ano-2020 | Heavy raster processing; contours may be used as fallback. |
| Public chargers | Bogotá/La Rolita public charging network | Charger nodes, connector compatibility, charging stops, station criticality | Bogotá.gov lists Calle 97, Modelia, Alhambra, San Andresito de La 38, Nicolás de Federmán, and Terminal de Transporte; chargers are fast and support CCS1, CCS2, and GBT: https://bogota.gov.co/en/node/212754 | Availability, queue, reliability, and price may need scenario modeling. |
| Global public charging context | IEA Global EV Outlook 2025 | Motivation for public charging as mass-adoption infrastructure | IEA reports public chargers doubled since 2022 to more than 5 million and stresses public access for users without home charging: https://www.iea.org/reports/global-ev-outlook-2025/electric-vehicle-charging | Global context, not Bogotá-specific operational data. |
| EV and low-emission vehicle context | Bogotá zero/low-emission mobility pages; national RUNT/datos.gov.co | Vehicle-class assumptions and adoption context | RUNT/datos.gov.co provides national EV/hybrid records via `Número de Vehículos Eléctricos`: https://herramientas.datos.gov.co/usos/cantidad-vehiculos-electricos | Bogotá reported zero/low-emission freight counts may include hybrids or gas, not only BEV trucks. |
| Fleet renewal policy | Foncarga | Freight electrification policy motivation and vehicle class scope | Foncarga targets light/medium freight vehicles with PBV <= 10.5 tons and three-axle dump trucks, with vehicle age conditions: https://www.ambientebogota.gov.co/foncarga | Policy program, not direct operational fleet data. |
| Freight restrictions | SDM freight restriction FAQ and Decreto 652 de 2025 | Hard route masks, restricted zones, time windows by vehicle class | SDM page states current restrictions under Decreto 652 del 25 de diciembre de 2025, including Candelaria restrictions for vehicles over 3,500 kg and District-wide restrictions for cargo vehicles over 20 years old: https://www.movilidadbogota.gov.co/preguntas-frecuentes/cuales-son-las-areas-y-horarios-de-restriccion-de-circulacion-de-vehiculos-de | Important: older 5-ton and 7-ton restrictions lost validity under Decreto 652 de 2025. |
| Land use and commerce | Catastro/Uso Bogotá, commercial facilities, registry proxies | Freight demand proxy by zone | Use as proxy for establishments, commercial area, industrial area, markets, malls, warehouses | Need source-specific license checks. |
| Equity geography | Estratificación, UPL/UPZ/localities, UTAM/ZAT | Equity and underserved-zone indicators | Available through Bogotá open-data/geospatial portals | Equity should be secondary for this paper unless framed as policy output. |
| Grid capacity | Capacidad eléctrica POT Bogotá D.C. | Grid-capacity proxy, charger-grid links, grid-stress penalty | Datos Abiertos Bogotá provides Capacidad eléctrica as GPKG/GeoJSON/SHP/KMZ/DXF with CC BY 4.0 and data update 2022-05-09: https://datosabiertos.bogota.gov.co/dataset/capacidad-electrica-bogota-d-c/resource/3d0804d8-ba0b-4881-9a40-49708c31d5e1 | This is a planning proxy, not live distribution-network capacity. |
| Substations/transmission | UPME geographic tools | Distance to substations and high-level grid infrastructure | UPME lists geographic tools including substation reporting: https://www.upme.gov.co/simec/energia-electrica/cobertura/herramientas-geograficas/ | Distribution-level Enel network may not be openly available. |

## Recommended model variables

### Road edge variables

```text
edge_features_ij,t = [
  length_ij,
  road_class_ij,
  oneway_ij,
  speed_ij,t,
  travel_time_ij,t,
  congestion_index_ij,t,
  vehicle_count_ij,t,
  pavement_condition_ij,
  slope_ij,
  elevation_gain_ij,
  freight_restriction_mask_ij,t,
  loading_zone_access_ij
]
```

### Energy variables

```text
energy_ij,t = f(
  length_ij,
  slope_ij,
  speed_ij,t,
  congestion_ij,t,
  payload_t,
  vehicle_type,
  stop_frequency_ij,
  pavement_condition_ij
)
```

### Charger node variables

```text
charger_node = {
  location,
  power_level,
  connector_type,
  public_access,
  estimated_waiting_time,
  reliability_score,
  charging_price_proxy,
  nearby_logistic_activity,
  distance_to_freight_corridors,
  grid_capacity_proxy
}
```

### Zone variables

```text
zone_features_z = [
  UTAM_or_ZAT_id,
  trip_generation,
  trip_attraction,
  commercial_density,
  industrial_density,
  loading_zone_density,
  population,
  vulnerability_or_equity_index,
  charger_accessibility,
  freight_restriction_exposure,
  grid_capacity_proxy
]
```

## Demand proxy formula

Use only if no detailed freight OD or operator demand is available:

```text
delivery_demand_z =
  alpha_1 * commercial_area_z
  + alpha_2 * number_of_establishments_z
  + alpha_3 * loading_zones_z
  + alpha_4 * population_z
  + alpha_5 * trip_attraction_z
  + alpha_6 * industrial_or_logistics_activity_z
```

Calibrate the `alpha` weights against available freight OD reports, observed loading-zone density, and sensitivity scenarios.

## Data hierarchy for publication

Use this hierarchy in the paper:

1. **Official open data**
   Road network attributes, mobility survey, loading zones, traffic speeds, terrain, restrictions, public charger locations, grid-capacity proxy.

2. **Restricted or permission-based data**
   Detailed freight OD matrix, real logistics orders, real charger occupancy/queue data.

3. **Complementary data**
   OSM, OSMnx graph, commercial facility lists, non-official charging maps.

4. **Synthetic/scenario data**
   Customer locations, freight demand, charger availability, waiting times, payloads, vehicle fleet mix, grid stress.

## Submission caveats

State these clearly in the manuscript:

- OSMnx is used as the operational routing graph; Malla Vial Integral is used to validate and enrich official road attributes.
- The 2023 Mobility Survey supports territorial and temporal demand proxies, not direct freight demand.
- Freight OD data should be treated as restricted/permission-based unless full open data are obtained.
- Public charger station locations are official, but charger availability and queue states are scenario variables unless live telemetry is obtained.
- As of `2026-04-24`, freight restrictions should follow SDM/Decreto 652 de 2025; older 5-ton and 7-ton rules should not be stated as current unless specifically used for historical comparison.
- Grid capacity is modeled as a proxy layer unless a detailed power-flow model and distribution-network data are added.
