# Supplied HydraQ dataset assessment

## Inventory

`data/hydraqdataset.csv` is a 3.1 MB collection of multiple CSV tables concatenated into one file, not a single rectangular dataset. It contains facility-reported hospital water records, Chennai Basin industry projections, contextual indicators, a 15-zone Chennai supply/usage table, Census enumeration-block population records, school records and institution listings.

## Integrated section

The application reads the 15-row table beginning at its `City Name,Zone Name,Ward name...` header. Supply and usage values are in litres/day and are converted to MLD by dividing by 1,000,000. The resulting totals in this file section are 478.06 MLD reported supply capacity and 490.45 MLD reported usage. The UI labels the converted fields as derived and keeps this dataset out of the optimizer because the section does not establish its measurement date, source methodology or comparability to the optimizer's dated 1,015 MLD citywide basis.

The ratio can exceed 100% for an individual zone. This is displayed as reported, not clipped or presented as a validated physical balance.

## Not integrated into optimization

- Hospital entries have different reporting types: annual facility consumption, media-reported daily consumption, requested supply and national planning standards. They cannot be pooled as equivalent measurements.
- Industry tables include Chennai Basin projections and a Tamil Nadu policy supply figure; their geography and time basis do not match the model's Scope A/Scope B demand records.
- Census enumeration-block population and school records have substantial detail, but require boundary crosswalks, date/provenance review and documented demand assumptions before replacing existing zone aggregates.
- The file has repeated headers and heterogeneous schemas. It must be parsed by table section, not loaded as one dataframe.

## Spatial visual correction

The ward cluster chart now uses supplied KML centroid longitude/latitude directly on a Plotly scatter axis. It does not request third-party basemap tiles, so the chart remains visible offline. The model network remains a schematic topology, distinct from the KML ward coordinates.
