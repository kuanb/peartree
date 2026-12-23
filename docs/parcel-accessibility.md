# Fruitvale parcel accessibility

This example estimates which AC Transit routes and BART stations each parcel
in a Fruitvale pilot can walk to within ten minutes. It writes parcel coverage
and a sparse table of minimum walk times by parcel and route or station.

## Inputs

- The [Oakland public parcel layer](https://services.arcgis.com/9tC74aDHuml0x5Yz/ArcGIS/rest/services/Oakland_Parcels_Public/FeatureServer/0)
  supplies polygon geometry and `PRINTPARCEL` APNs. Query intersecting parcels
  in the EPSG:4326 envelope `-122.2322,37.7705,-122.2185,37.7802` with geometry
  and the APN field. The pilot paginated in object ID order and dissolved
  duplicate APNs. The [Bay Area UrbanSim project](https://github.com/BayAreaMetro/bayarea_urbansim)
  describes its model inputs as hosted internally at MTC. The pilot uses the
  Oakland layer and keeps parcel geometry with the local inputs.
- The pedestrian graph uses [OpenStreetMap contributors' data](https://www.openstreetmap.org/copyright)
  and extends at least one kilometer beyond the parcel envelope.
- The pilot uses [AC Transit static GTFS](https://api.actransit.org/transit/Help/Api/GET-gtfs-download)
  version `S1000256` and the [BART static GTFS](https://www.bart.gov/schedules/developers/gtfs)
  with a calendar through January 10, 2027. Both calendars select December
  21, 2026 service. The BART ZIP's `feed_info.txt` lists an older end date
  than the service calendar.

Install the optional dependencies from a source checkout.

```sh
python -m pip install '.[analysis,osm,plot]'
```

Generate the walk graph with intermediate OSM vertices for closer snaps.

```python
import osmnx as ox

ox.settings.useful_tags_way = [*ox.settings.useful_tags_way, "oneway:foot"]
walk = ox.graph_from_bbox(
    (-122.244, 37.760, -122.207, 37.792),
    network_type="walk", simplify=False, retain_all=True,
)
ox.save_graphml(walk, "walk.graphml")
```

```sh
python -m examples.parcel_accessibility \
  --parcels parcels.geojson --parcel-id PRINTPARCEL --walk-graph walk.graphml \
  --ac-gtfs actransit.zip --bart-gtfs bart.zip --date 2026-12-21 \
  --output fruitvale-results --plots
```

## Method

The 07:00–10:00 window includes stops with a departure that permits boarding
and a later stop on the same trip. The BART layer uses GTFS entrances for active stations, with a
labeled station-point fallback where entrance data is missing. The pilot
used the Fruitvale main entrance.

Parcel origins use an interior representative point. Parcel and boarding
points snap to nearby pedestrian vertices in a local meter-based CRS.
The model counts connector distances as walking, applies a 75 m snap
limit and assumes 4.5 km/h. Routes follow network arcs and explicit pedestrian
direction tags. The straight snap connectors approximate access and warrant
local review near fences, freeways, and grade-separated paths.

The program reverses the network and runs one bounded multi-source search per
route or station. It stores reachable pairs and distinguishes unsnapped
parcels from snapped parcels with no service within ten minutes.

## Pilot result

![Fruitvale map showing AC Transit route counts and walking times to the BART entrance by parcel](assets/fruitvale-parcel-access-map.png)

Each point represents a parcel. The left map shows how many routes can be
reached within ten minutes. The right map shows modeled walk time to the
Fruitvale BART entrance.

![Cumulative share of parcels with access by walk time and counts of reachable parcels by bus route](assets/fruitvale-parcel-coverage-chart.png)

The coverage curve uses all 1,396 pilot parcels as its denominator. The bar
chart counts each parcel once per reachable AC Transit route.

| Measure | Count |
| --- | ---: |
| Parcel features | 1,397 |
| Unique parcels | 1,396 |
| Parcels with AC Transit access | 1,358 |
| Parcels with Fruitvale BART access | 813 |
| Snapped parcels with no access in ten minutes | 24 |
| Unsnapped parcels | 14 |
| Reachable parcel–route pairs | 9,366 |
| Reachable parcel–station pairs | 813 |

The pedestrian graph has 9,883 nodes and 22,348 directed edges.
SciPy's parcel snapping and searches took 0.65 s on Apple Silicon.
The full run took 2.87 s and peaked at 479 MiB RSS. NetworkX reproduced
all 10,179 pairs and their times. For BART the closest cases on either
side of the cutoff were 599.57 s and 600.63 s. One parcel south of the
station was 242 m away in a straight line and 651 s away on the walk
network.

The outputs record exact input checksums. The pilot covers the documented
Fruitvale envelope. Regional analysis needs wider parcel and pedestrian
coverage and connector review in the additional areas.

The command writes `parcel_coverage.csv`, `reachable_services.csv`, and
`summary.json` to the output directory. With `--plots`, it also writes the
map and chart PNGs using the same results that go into the CSVs.
