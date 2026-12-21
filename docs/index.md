# Peartree

Peartree turns GTFS schedules into directed NetworkX multigraphs. Use a
representative graph to study connectivity and travel costs over a time window.
Use the timetable API to find specific departures, transfers, and arrivals.

| Task | Start here |
| --- | --- |
| Build a graph from a local GTFS ZIP | [Quickstart](quickstart.md) |
| Understand edge weights, schedules, or extensions | [Graphs and GTFS](graphs.md) |
| Plan a journey at a specified time | [Timetable routing](routing.md) |
| Render routes, stops, and walking layers | [Map gallery](gallery.md) |
| Move code from Peartree 0.6.x | [Migration](migration.md) |

The documentation follows the Peartree 1.0 development branch. The timetable
API and the versioned graph archive are new in that series.

## Citation

For work using the library, cite Kuan Butts, *Peartree*, and record the version
of the software and the hash of the GTFS input. [Peartree repository](https://github.com/kuanb/peartree)

The timetable router follows the round-based approach from Delling, Pajor, and
Werneck, *Round-Based Public Transit Routing*. [Microsoft Research publication](https://www.microsoft.com/en-us/research/publication/round-based-public-transit-routing/)
