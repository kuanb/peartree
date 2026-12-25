# Timetable routing

Build the timetable directly from selected GTFS tables and reuse it for
queries. Each returned journey is an option that improves arrival time over
options using fewer transfers.

```python
from peartree.routing import build_timetable, route

timetable = build_timetable(
    "examples/data/ac_transit_walkthrough.zip",
    footpaths=[("51a-alight", "1t-board", 300)],
)
journey, = route(
    timetable, "santa-clara-mozart", "10th-avenue-sb", 8 * 3600 + 30 * 60,
    max_transfers=1, max_walk_seconds=300,
)
assert journey.elapsed == 33 * 60
assert journey.transfers == 1
```

| Leg | Local service time | Duration |
| --- | --- | --- |
| Wait | 08:30–08:37 | 7 minutes |
| 51A | 08:37–08:49 | 12 minutes |
| Walk | 08:49–08:54 | 5 minutes |
| Wait | 08:54–08:56 | 2 minutes |
| 1T | 08:56–09:03 | 7 minutes |

The frozen fixture uses the written schedule and the five-minute walk
constant from the notebooks. Its stop IDs and coordinates are illustrative.
Both notebooks logged 35.5 minutes on the feed they queried. The written
26-minute figure measures 08:37 through 09:03, starting when the first bus
departs. Reusing compiled patterns and scanning marked stops carries over
the caching notebook's main ideas. [Original notebook](https://gist.github.com/kuanb/755ba136ff9ec0bea24ca4962a33168c) · [Cached notebook](https://gist.github.com/kuanb/a45b65c3135dce717497643e7f35f0ab)

Zero transfers permits boarding one vehicle. Walk time counts against
the same cumulative budget before, between, and after rides. A stop-pair
rule in `transfers.txt` can recommend, set a minimum time for, or prohibit
a boarding after alighting. Supported types are 0, 2, and 3 for scheduled
stop IDs. Walking links between distinct stops must be provided explicitly.
Timed, route-specific, trip-specific, and parent-station rules are outside
the supported scope. Pickup and drop-off types that require arrangements
are excluded. Frequency-based schedules require expansion first.

Trip times and requested departure times are absolute seconds within the
GTFS service day, including times beyond midnight. A zero-leg journey is
returned for a request from a stop to itself. An empty result means no
journey met the limits. Invalid inputs raise an error.

Use `footpaths_from_street_graph` to convert directed pedestrian paths in a
NetworkX or OSMnx graph to timetable footpaths. Edge lengths are in meters.
Pass a mapping from GTFS stop IDs to street node IDs and a walk speed in
km/h. See the offline [one-way walk example](https://github.com/kuanb/peartree/blob/master/examples/walk_network.py).

## Optional native boarding scans

Install the native extra on a platform with a compatible wheel.

```sh
python -m pip install 'peartree[native]'
uv add 'peartree[native]'
```

This extra is available from Peartree 1.1.1. PyPI provides prebuilt wheels
for CPython 3.11 through 3.13 on Apple Silicon macOS 11+ and glibc 2.28+
Linux on x86-64 and ARM64. Wheel installs require no Rust toolchain.

Pass `backend="rust"` to `build_timetable` to require native scans or use
`backend="auto"` to allow falling back to Python. The default is
`backend="python"`.
`timetable.backend` reports the backend in use. The route function and its
journey and leg types work the same way with either backend.

The extension encodes the timetable once, so reuse the compiled timetable
across queries. Compatible wheels are available in the
[GitHub release downloads](https://github.com/kuanb/peartree/releases).
The [native build instructions](https://github.com/kuanb/peartree/tree/master/native)
cover local builds and the experimental GTFS benchmark.
