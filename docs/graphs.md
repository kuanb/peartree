# Graphs and GTFS

## Service dates and time windows

`get_representative_feed` accepts a GTFS ZIP or a directory. With no date
specified, it selects the earliest of the dates with the maximum number of
scheduled trips. An explicit ISO date or Python date applies weekly calendar
rules plus additions and removals in `calendar_dates.txt`. A feed can define
all its service through exceptions.

The window is half-open, `[start_time, end_time)`, in GTFS service-day
seconds. A departure at 24:01:00 has value 86460. Adjacent ride segments
that overlap the window keep their full travel time. Negative travel times
are skipped with a warning. Missing interior stop times are interpolated
from the preceding departure and the following arrival. Missing end
anchors stay missing. Active frequency service requires a schedule with
explicit departures before it can be analyzed. [GTFS Schedule reference](https://gtfs.org/documentation/schedule/reference/)

## Graph attributes

| Object | Attributes |
| --- | --- |
| Node | `x` and `y` in the graph CRS, `boarding_cost` in seconds, `modes`, `feed`, original `stop_id` |
| Transit edge | `length` in seconds, `mode="transit"`, and optional `trip_count` |
| Walk transfer | `length` in seconds, `mode="walk"`, and `transfer=True` |

Node names combine the feed name and original stop ID. Use distinct feed
names when stacking feeds. The default geographic CRS is EPSG:4326 with
longitude as x and latitude as y. `peartree.reproject` creates a copy in
the target EPSG CRS.

Pass `include_trip_counts=True` to `load_feed_as_graph` to add an integer
`trip_count` to scheduled transit edges. It counts distinct trips in the
selected feed with a traversal of the directed stop pair that overlaps the
graph's time window under the travel-cost rules. A trip that
loops through the pair counts once. Counts are per feed, so identical trip
IDs in stacked feeds are independent. Walk transfers and synthetic edges
omit the attribute. Graph ZIP export preserves it.

Default boarding estimates use departures where ordinary boarding is allowed
inside the time window. They approximate uniform passenger arrival and cap
the wait at the query window end through a virtual departure. A stop with
fewer than two distinct departures per route and direction uses the
configured fallback if it lacks any usable estimate. Custom callables
receive the window bounds and sorted eligible departure times.

Walk links imputed from geometric proximity are symmetric. Their distances
are in meters and their speeds in km/h. Directed street networks can also
be supplied separately as plotting backgrounds. The timetable router accepts
directed walking links for journey planning.

## Extensions

Synthetic routes are a GeoJSON FeatureCollection of LineString features.
Coordinates are longitude and latitude. Each feature needs either a
`stops` array of explicit coordinates or a positive
`stop_distance_distribution` in meters. Endpoints are always stops.
Explicit interior stops are snapped onto the route. The optional
`average_speed` is a positive number in km/h, `headway` is positive seconds,
`mode` is a mode ID, and `bidirectional` is a JSON Boolean.

`simplify_graph` contracts single-mode chains while retaining parallel
alternatives and costs between surviving nodes. `convert_to_digraph`
explicitly reduces parallel edges to the shortest transit or walk edge.
`coalesce` moves stops to a grid in a projected meter CRS. It preserves
directed mode alternatives by default and exposes the original-to-new stop
mapping on the graph. Routes can change after coalescing because stops
within a cell become interchangeable.

The graph-tool exporter is optional. Install graph-tool from a supported
system package or conda-forge and install Peartree in that environment.
[graph-tool installation guide](https://graph-tool.skewed.de/installation.html)
