# Quickstart

Peartree 1.0 targets Python 3.11 through 3.13. In a checkout of the repository,
install it with the optional plotting dependencies.

```sh
python -m pip install '.[plot]'
```

The tiny fixture below ships with the source checkout. Its Monday schedule
has two trips along three stops. The B stop in the first trip is untimed.

```python
import networkx as nx
import peartree as pt

feed = pt.get_representative_feed(
    "tests/fixtures/tiny_gtfs.zip", service_date="2025-01-06"
)
graph = pt.load_feed_as_graph(
    feed, 7 * 3600, 7 * 3600 + 600, name="tiny"
)
assert graph.number_of_nodes() == 3
assert nx.shortest_path_length(
    graph, "tiny_001", "tiny_003", weight="length"
) == 1200

fig, ax = pt.generate_plot(graph, use_agg=True)
fig.savefig("tiny.png", dpi=150)
```

The path length adds representative travel seconds on the edges. Boarding
waits live on the nodes as `boarding_cost`. For a journey at a specific
departure time, use [timetable routing](routing.md).
