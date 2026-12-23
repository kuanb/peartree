# Static graph analysis

Compile a finished Peartree NetworkX graph once to reuse its static edge costs
for shortest-path and centrality queries.

```sh
python -m pip install 'peartree[analysis,analysis-rust]'
```

```python
from peartree.analysis import compile_graph

analysis = compile_graph(graph)
matrix = analysis.distance_matrix(sources=["origin"], targets=["destination"])
print(matrix.sources, matrix.targets, matrix.seconds)
```

Distances use SciPy when available, with NetworkX as the fallback. Select
`backend="scipy"` or `backend="networkx"` to require a particular backend.
The compiler preserves stop IDs, direction and parallel edge records.
Shortest paths use the minimum cost for each directed neighbor pair.
Costs are finite, nonnegative seconds, including zero. An unreachable
entry is `numpy.inf`. Use `weight=` to select a cost attribute.

The compiled object snapshots the topology and scalar edge weights.
Compile again after changing the source graph. Other attributes use
NetworkX's shallow-copy semantics. `to_rustworkx()` returns a separate
directed multigraph with `(node_id, attributes)` and `(edge_key, attributes)`
payloads.

`distance_matrix()` allocates a dense result for the selected origins and
destinations. `iter_distance_matrices()` lets callers save or reduce source
batches independently. `nearest_distances(sources, targets=..., cutoff=600)`
returns targets reachable from the closest source within the cutoff using a
single multi-source search.

`closeness_centrality()` computes travel-time-weighted inbound closeness and
applies the NetworkX correction for disconnected graphs.
`betweenness_centrality()` computes exact unweighted node betweenness with
rustworkx when available and NetworkX as the fallback. Parallel edges to the
same neighbor contribute one adjacency to the unweighted node calculation.

The explicit compiled object exposes the snapshot lifetime and matrix labels.
NetworkX backend dispatch could be useful for broader interoperability as
more operations are supported. For departure-time journeys and transfer rules,
use [timetable routing](routing.md).

## Distance benchmark

Each backend runs in a separate process. The harness reports conversion,
shortest-path query, and output timings together with peak RSS. Pass
`--matrix-output reference.npy` to NetworkX and
`--matrix-reference reference.npy` to each candidate for a full comparison.

```sh
RAYON_NUM_THREADS=4 python -m performance.benchmark_analysis actransit.zip \
  --date 2026-12-21 --sources 96 --targets 192 --backend scipy
```

On Apple Silicon, all three backends matched across the tiny fixture, the
December 21 AC Transit graph and the Fruitvale pedestrian graph. Median
times include graph conversion and materialization of the requested matrix.

| Workload | NetworkX | rustworkx | SciPy |
| --- | ---: | ---: | ---: |
| Tiny fixture, 3 × 3 | 10 µs | 44 µs | 150 µs |
| AC Transit, 1 × 192 | 5.9 ms | 30.1 ms | 29.7 ms |
| AC Transit, 96 × 192 | 492 ms | 98 ms | 60 ms |
| Fruitvale walk graph, 96 × 192 | 1.57 s | 305 ms | 190 ms |

The 96-origin AC Transit SciPy run spent about 29 ms converting the graph,
31 ms in Dijkstra, and under 1 ms selecting and assembling the output.
Process peak RSS was 346 MiB, compared with 339 MiB for NetworkX and 340 MiB
for rustworkx. At the measured one-source costs, reusing the SciPy snapshot
repays conversion after roughly six similar source queries.
