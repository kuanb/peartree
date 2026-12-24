"""Compare weighted distance matrices in separate processes for peak RSS."""

import argparse
import json
import os
from pathlib import Path
import resource
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

import networkx as nx
import numpy as np

from peartree import get_representative_feed, load_feed_as_graph
from peartree.analysis import compile_graph


def timed_matrix(graph, backend, sources, targets):
    kernel_seconds = 0.0
    if backend == "scipy":
        from scipy.sparse.csgraph import dijkstra

        def timed_dijkstra(*args, **kwargs):
            nonlocal kernel_seconds
            start = perf_counter()
            distances = dijkstra(*args, **kwargs)
            kernel_seconds += perf_counter() - start
            return distances

        start = perf_counter()
        compiled = compile_graph(graph, backend="scipy")
        conversion = perf_counter() - start
        start = perf_counter()
        with patch("scipy.sparse.csgraph.dijkstra", timed_dijkstra):
            matrix = compiled.distance_matrix(sources=sources, targets=targets).seconds
        total = perf_counter() - start
        return matrix, (conversion, kernel_seconds, total - kernel_seconds)

    native = None
    conversion = 0.0
    if backend == "rustworkx":
        import rustworkx as rx

        start = perf_counter()
        compiled = compile_graph(graph, backend="networkx")
        native = compiled.to_rustworkx()
        index = {node: i for i, node in enumerate(compiled.nodes)}
        conversion = perf_counter() - start

    start = perf_counter()
    matrix = np.empty((len(sources), len(targets)))
    for i, source in enumerate(sources):
        query_start = perf_counter()
        if native is None:
            row = nx.single_source_dijkstra_path_length(graph, source, weight="length")
            lookup = targets
        else:
            row = rx.digraph_dijkstra_shortest_path_lengths(
                native, index[source], lambda payload: payload[1]["length"])
            lookup = [index[target] for target in targets]
        kernel_seconds += perf_counter() - query_start
        if native is None:
            matrix[i, :] = [row.get(target, np.inf) for target in lookup]
        else:
            matrix[i, :] = [0.0 if target == source else row[position] if position in row else np.inf
                            for target, position in zip(targets, lookup)]
    total = perf_counter() - start
    return matrix, (conversion, kernel_seconds, total - kernel_seconds)


def _sample(nodes, count):
    if count is None or count >= len(nodes):
        return nodes
    return tuple(nodes[i] for i in np.linspace(0, len(nodes) - 1, count, dtype=int))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="GTFS ZIP or local OSMnx GraphML")
    parser.add_argument("--backend", required=True, choices=["networkx", "scipy", "rustworkx"])
    parser.add_argument("--date")
    parser.add_argument("--start", type=int, default=7 * 3600)
    parser.add_argument("--end", type=int, default=10 * 3600)
    parser.add_argument("--sources", type=int)
    parser.add_argument("--targets", type=int)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--matrix-output", type=Path)
    parser.add_argument("--matrix-reference", type=Path)
    args = parser.parse_args()
    if any(count is not None and count < 1 for count in (args.sources, args.targets, args.repeat)):
        parser.error("Counts must be positive.")
    if args.input.suffix.lower() == ".graphml":
        import osmnx as ox

        graph = ox.load_graphml(args.input)
    else:
        feed = get_representative_feed(args.input, service_date=args.date)
        graph = load_feed_as_graph(feed, args.start, args.end, name="bench", impute_walk_transfers=True)
    if not graph:
        parser.error("The selected input produced an empty graph.")
    nodes = tuple(graph)
    sources = _sample(nodes, args.sources)
    targets = _sample(nodes, args.targets)
    durations = []
    reference = np.load(args.matrix_reference, mmap_mode="r") if args.matrix_reference else None
    for _ in range(args.repeat):
        matrix, timings = timed_matrix(graph, args.backend, sources, targets)
        if reference is not None:
            np.testing.assert_allclose(matrix, reference, rtol=1e-12, atol=1e-7)
        durations.append(timings)
    if args.matrix_output:
        with args.matrix_output.open("wb") as stream:
            np.save(stream, matrix)
    output = {
        "backend": args.backend, "nodes": len(nodes), "edges": graph.number_of_edges(),
        "shape": matrix.shape, "conversion_s": median(t[0] for t in durations),
        "kernel_s": median(t[1] for t in durations), "output_s": median(t[2] for t in durations),
        "total_s": median(map(sum, durations)), "trials": durations,
        "rayon_threads": os.environ.get("RAYON_NUM_THREADS"),
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (2 ** 20 if sys.platform == "darwin" else 1024),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
