History
=======

1.2.0
-----

* Add ``include_trip_counts=True`` to ``load_feed_as_graph``. Each directed
  transit edge can carry a ``trip_count`` of distinct scheduled trips that
  traverse the stop pair during the selected time window.

1.1.1
-----

* Add a native install extra that pulls in prebuilt Rust timetable routing
  wheels from PyPI on supported platforms.

1.1.0
-----

* Add optional SciPy-backed static graph analysis, including batched weighted
  distance matrices, bounded reachability, and weighted inbound closeness.
* Add optional rustworkx conversion and exact unweighted node betweenness.
* Add opt-in Rust timetable scans with a Python fallback and benchmark an
  experimental Rust GTFS stop-time reader.
* Add a reproducible Fruitvale parcel-accessibility example, with a walking
  access map, coverage chart, and CSV outputs for AC Transit and BART.

0.4.0 (2018-04-22)
------------------

* Refactor map operation for multiprocessing pool
* MultiDiGraph to DiGraph converter
* Simplify graph method
* Refactor of coalesce to deal with lost edges problem

0.3.0 (2018-04-01)
------------------

* Parallelization of route segments processing
* Fix log
* Coalescing function to sumarize complex graphs
* Graph re-projection
* Fix absent wait times during bus stop processing
* Bidirectional synthetic networks


0.2.0 (2018-03-06)
------------------

* Refactor graph creation
* Break out and consolidate methods to support synthetic graphs
* Stop interpolation
* Docker and Jupyter Notebook configurations
* Node aggregation and naming fixes


0.1.2 (	2017-11-23)
------------------

* Fixed dependencies-related issues


0.1.0 (	2017-11-21)
------------------

* PyPI initial release
1.0.0
-----

* Support Python 3.11 through 3.13 and use the Partridge 1.1.2 series.
* Select the earliest busiest date by default. Pass `service_date` to
  `get_representative_feed` to choose a specific operating date.
* The analysis window is half-open, `[start_time, end_time)`, measured in
  GTFS service-day seconds. Ride segments that overlap the window retain
  their full adjacent-stop travel time. Zero-duration observations count at
  their timestamp. Negative observations are skipped with a warning.
* Waiting estimates use departures in the window where ordinary boarding is
  allowed. Zero or one distinct departure uses the fallback boarding cost.
  With two or more departures, the default averages the wait over uniform
  arrival times in the window, treating the closing boundary as a virtual
  departure. Direction estimates are averaged per route, then across routes
  with available estimates at the stop.
* Interpolation fills missing interior events between time anchors in stop
  sequence order. Missing end anchors stay missing and do not create edges
  that skip intervening stops.

* Batch trip and stop observations and index nearby walk transfers. Walk
  transfers are symmetric. Graph nodes retain their original feed and stop
  IDs for joins.
* Add reusable timetables, earliest-arrival queries, directed footpaths,
  transfer constraints, and walk, wait and ride itinerary legs.
* Retain optional GTFS shape geometry for route maps and support straight
  graph edges, street backgrounds, and caller-supplied rasters.
* Preserve modes and alternatives during simplification, and store edge
  keys, CRS and attributes in versioned graph archives with a legacy reader.
