History
=======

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
1.0.0 (in development)
----------------------

* Support Python 3.11 through 3.13 and use Partridge 1.1.2 or later.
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
