# Malla Vial Integral Download

The official `Malla Vial Integral Bogota D.C` ArcGIS REST layer was downloaded from:

`https://services2.arcgis.com/NEwhEo9GGSHXcRXV/arcgis/rest/services/Malla_Vial_Integral_Bogota_D_C/FeatureServer/0`

## Local Files

- `data/raw/bogota/malla_vial_integral_sdm.geojson`
- `outputs/tables/table_malla_vial_integral_summary.csv`
- `outputs/tables/table_malla_vial_integral_attributes.csv`
- `outputs/figures/fig_malla_vial_integral_official.png`

## Key Counts

```text
                       metric         value
                     segments 136957.000000
              total_length_km   9379.387276
segments_with_regulated_speed 110278.000000
     segments_with_lane_count 112287.000000
      segments_with_direction 136957.000000
```

This layer should be used as the official road-attribute reference. The operational routing graph remains OSM-derived because it is already routable; the official layer provides direction, lane, speed, road-state and cargo-restriction attributes for enrichment and validation.