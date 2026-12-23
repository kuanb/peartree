# Benchmarks

## Pull request performance check

The **GTFS performance regression** check measures the proposed merge and
exact PR target commit on the same runner. It generates one fixed GTFS
archive with 576 stops and 16,128 stop-time rows. Both revisions load the
same bytes. The check alternates execution order and compares the medians
of five trials after warming the file cache with one unmeasured trial per side.
Each timed sample still starts in a fresh process with an unloaded feed.

The Actions summary reports per-stage results, including service-date
selection, stop and stop-time parsing, graph assembly, walking stop lookup,
and timetable indexing after the feed is materialized. The job fails when a comparable stage slows by
more than the largest of 25% of the base median, 25 ms, or three base median
absolute deviations. The artifacts include the individual timings, commit
IDs, workload sizes, and dependency versions. Candidate-only stages are
reported and become comparable after they reach the target branch.

To reproduce it, supply a separate checkout of the intended target.

```sh
bash performance/run-ci.sh /path/to/target-checkout /tmp/peartree-performance
```

The check uses a pinned Python 3.11 dependency set. The pre-1.0 target
uses pandas 1.5 because its graph code still calls APIs removed in pandas
2. The version difference is shown in the first PR's report. Future baselines
with modern packaging use the same pandas version as the candidate.

## Manual graph benchmark

Run the graph benchmark from the repository root. Cold trials reopen the ZIP
and select the service day. Warm trials reuse a loaded feed and rebuild the
graph. The report includes input sizes, per-table and per-stage timings,
graph checksums and process peak RSS. It reports service selection and graph
assembly totals alongside the individual operations they contain.

```sh
python -m performance.benchmark tests/fixtures/tiny_gtfs.zip --end 25800
python -m performance.benchmark /path/to/actransit.zip --date 2026-08-11
```

## Inputs and baseline

The offline fixture has two trips, three stops, and six stop-time rows on
its busiest day. The larger input is the AC Transit static feed snapshot
fetched August 9, 2026. Download the particular version and check its
SHA-256 before comparing runs. Its terms require attribution to Alameda–
Contra Costa Transit District. The test uses the unmodified archive.
[Transitland snapshot](https://www.transit.land/data/feeds/f-9q9-actransit/versions/7e3c7dcc8d5fd74b4e1d3f2aaca14bb24af18fd1)

```text
073404069aa19e66ee7f1a723b161aad9d60eb85ff5c75621e0e4f54fba05e22
```

The August 11 service day contains 5,096 trips, 232,480 stop-time rows
and 4,471 stops. The 07:00–10:00 graph has 4,259 nodes and 7,774 directed
edges with walk imputation enabled. Timings below are medians on Apple
Silicon using Python 3.13.13, pandas 3.1.2, NumPy 2.5.5, NetworkX 3.7 and
Partridge 1.1.2. The baseline includes the corrected schedule rules and
uses the original per-route and per-trip costing architecture.

| Input and implementation | Cold graph | Warm graph | Peak process RSS |
| --- | ---: | ---: | ---: |
| Tiny, corrected baseline | 29.7 ms | 15.0 ms | 104 MiB |
| Tiny, 1.0 grouped and indexed | 27.6 ms | 15.1 ms | 107 MiB |
| AC Transit, corrected baseline serial | 15.41 s | 13.72 s | 747 MiB |
| AC Transit, corrected baseline spawn manager | 18.29 s | 16.27 s | 773 MiB |
| AC Transit, 1.0 grouped and indexed | 1.98 s | 0.51 s | 468 MiB |

The final AC Transit cold run spent 0.15 s selecting service, including
0.052 s reading calendars and counting trips, and 1.25 s materializing
stop times. Interpolation took under 1 ms for this complete schedule,
edge and wait observations took 0.056 s, walking queries took 0.116 s,
and adding graph edges and nodes took 0.031 s. Timings exclude the initial
archive download. For a same-host comparison, investigate time above 2.5 s
cold or 0.7 s warm on the pinned snapshot, and keep the three-stop fixture
below 50 ms cold. CI avoids machine-specific wall-time assertions.

Cold and warm runs of the same implementation produce the same checksum.
The AC Transit 1.0 checksum is
`1157b1e8e17be343d2c622b69209872da139b1efc1f2f1af345cacf7fbbd692c`.
Checksums cover graph attributes and numerical values. Changes to edge
semantics, stop identity fields, or distance precision can change them.
On the pinned AC Transit feed, the corrected baseline and 1.0 selected
identical services, trip IDs, graph stops and edge pairs. Transit costs
matched exactly. The largest wait difference was below 10⁻¹² seconds,
and the largest walk difference was 0.00056 seconds after the distance
formula was updated.

The radius index and direct distance scan returned identical rounded
metrics on seeded Bay Area points, with a 50-meter cutoff.

| Stops | Direct scan | Index construction and queries | Direct / indexed peak RSS |
| ---: | ---: | ---: | ---: |
| 100 | 0.095 s | 0.006 s | 100 / 101 MiB |
| 1,000 | 1.050 s | 0.028 s | 100 / 102 MiB |
| 5,000 | 7.396 s | 0.130 s | 105 / 107 MiB |

Run `python -m performance.benchmark_walk 5000 direct` and repeat with
`index` to measure each method in its own process.

## Worker comparison

```sh
python -m pip install '.[benchmark]'
python -m performance.benchmark_workers /path/to/actransit.zip --date 2026-08-11
```

Coarse worker partitions held complete routes. Output parity was checked
against grouped serial observations. The times below include each executor's
startup, task dispatch, serialization and shutdown. The parent-plus-child
RSS samples include processes active during the job.

| AC Transit costing | Apple Silicon | Linux container |
| --- | ---: | ---: |
| Serial | 0.107 s | 0.067 s |
| Threads, two workers | 0.098 s | 0.068 s |
| Threads, four workers | 0.137 s | 0.112 s |
| Spawn, two workers | 0.595 s | 0.511 s |
| Spawn, four workers | 0.584 s | 0.534 s |

Serial costing sampled 344 MiB on macOS and 296 MiB inside the Linux
container. Four spawned workers reached 821 MiB and 770 MiB respectively.
Removing interpolation did not change the relative ranking. These results
favor grouped serial processing for the default workload.
Process ID tracing in the old pool confirmed that the interpolation and
costing bodies ran in manager processes separate from the pool workers
dispatching requests.

## Timetable queries

The service-day index for the pinned AC Transit snapshot compiled in
1.71 s with about 468 MiB process peak RSS. It contains 4,471 stops, 274
patterns and 5,096 trips. Four reachable stop pairs were queried with a limit
of two transfers and no supplied footpaths.

```sh
python -m performance.benchmark_routing actransit.zip --date 2026-08-11 \
  --od 6164 2488 31200 --od 2844 3720 29520 \
  --od 6402 6553 31440 --od 5308 5572 30300
```

The first pass measured 6.1 ms p50 and 12.5 ms p95. Repeated queries measured
5.3 ms p50 and 11.5 ms p95. Queries reuse the timetable without a result
cache. The separate [walkthrough](routing.md) verifies the transfer
semantics on a smaller fixture.

## Native scan experiment

The PyO3/Maturin probe in `performance/native_probe` measures an arrival-only
boarding round with compact stop codes, contiguous time arrays, and pickup
and drop-off flags. Both native implementations matched the Python reference
on the tiny and AC Transit fixtures. The probe does not model the richer
walking and transfer context used by the production router.

| First-round probe | AC Transit | Tiny schedule |
| --- | ---: | ---: |
| Tuples to contiguous arrays | 3.57 ms | 6.0 µs |
| Python reference kernel | 1.18 ms | 2.9 µs |
| Rust kernel, single thread | 0.021 ms | 0.83 µs |
| Rust kernel, four Rayon threads | 0.26 ms | 18.7 µs |

For cold graph builds, observation processing accounts for about 3% of
the final time. Eliminating that entire stage would reduce 1.98 s to about
1.92 s. The independent routing probe can speed up a pre-encoded round, but
conversion by itself exceeds the Python reference time. The current router's
median repeated query takes about 5 ms. The measured workloads favor keeping
the release pure Python. Revisit a native scan if repeated queries become
a measured bottleneck and a pre-encoded timetable can be reused with
full walking and transfer parity.

## Rust backend and current AC Transit feed

The agency's active [static GTFS download](https://api.actransit.org/transit/Help/Api/GET-gtfs-download)
returned version `S1000256`, valid from August 9, 2026 through April 3, 2027.
The ZIP still matches the archived SHA-256 above. These measurements use the
December 21, 2026 service day, with 4,985 trips, 4,118 stops, and 229,139 stop
times. The 2020 example remains a fixed routing correctness fixture.

### Reusing a native timetable

Pass `--backend python` or `--backend rust` to the same query benchmark after
installing the optional wheel.

```sh
python -m performance.benchmark_routing actransit.zip --date 2026-12-21 \
  --repeat 5 --backend rust --od 6164 2488 31200 --od 2844 3720 29520 \
  --od 6402 6553 31440 --od 5308 5572 30300
```

| Routing backend | Median cold timetable build | Repeated query p50 | Repeated query p95 | Peak process RSS |
| --- | ---: | ---: | ---: | ---: |
| Python | 1.65 s | 5.08 ms | 10.49 ms | 471 MiB |
| Rust scans | 1.79 s | 0.88 ms | 2.61 ms | 471 MiB |

The native encode took about 100 ms once per timetable. Full itinerary
checksums matched for all four AC Transit queries and the frozen 51A → 1T
journey. The small fixture showed little query-time difference. The measured
gain favors reusing the native timetable for many queries.

### Cold graph initialization

The experimental reader is built with `--features gtfs-probe`. Measure the
production loader, a Python reader that filters trips before normalizing
the other columns, and the Rust reader with the following command.

```sh
python -m performance.benchmark actransit.zip --date 2026-12-21 --repeat 5 \
  --stop-times-reader rust-probe
```

Use `default` and `filtered-python` for the other two comparisons. The graph
timing includes reading the ZIP, selecting service, materializing the Python
tables, and building the final NetworkX graph.

| Stop-time reader | Cold graph | Stop-time table | Warm graph | Peak process RSS |
| --- | ---: | ---: | ---: | ---: |
| Current Python loader | 1.891 s | 1.233 s | 0.464 s | 489 MiB |
| Python, filtered before normalization | 1.582 s | 0.952 s | 0.459 s | 467 MiB |
| Experimental Rust reader | 1.030 s | 0.404 s | 0.464 s | 279 MiB |

The Rust reader spent about 151 ms parsing the selected rows and 247 ms
materializing the pandas columns and converting their remaining numeric
fields. ZIP extraction took approximately 94 ms and service calendar
selection excluding extraction took 50 ms. All 11 selected stop-time columns
matched exactly across readers. Graph and journey checksums matched on both
the large and small fixtures. The Caltrain, SamTrans, and High Desert Point
fixtures also produced identical stop-time tables and graph attributes. Cold
builds of the three-stop graph were approximately 24 ms with any reader.

These measurements were collected on Apple Silicon with Python 3.13.13,
pandas 3.1.2, NumPy 2.5.5 and Partridge 1.1.2. The cold-build and memory gains
justify testing the reader as an opt-in path for larger feeds. Keep it
benchmark-only until handling of alternate encodings and malformed CSV rows
has been verified against the production loader.
