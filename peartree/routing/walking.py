"""Build directed timetable footpaths from a pedestrian network."""

from collections import defaultdict
from math import isfinite

import networkx as nx


def footpaths_from_street_graph(graph, stop_nodes, *, max_walk_seconds,
                                walk_speed_kmph=4.5, distance_attribute='length'):
    """Return (from_stop_id, to_stop_id, seconds) from shortest street walks.

    Map each stop ID to a known street node. Named edge distances are in
    meters. One-way connectivity in a directed graph applies to the returned
    footpaths. The caller should supply explicit stop access links when a
    station and its mapped street node are separated.
    """
    if not isfinite(walk_speed_kmph) or walk_speed_kmph <= 0:
        raise ValueError('walk_speed_kmph must be finite and positive.')
    if not isfinite(max_walk_seconds) or max_walk_seconds < 0:
        raise ValueError('max_walk_seconds must be finite and nonnegative.')
    per_node = defaultdict(list)
    for stop, node in stop_nodes.items():
        if node not in graph:
            raise ValueError(f'Stop {stop!r} references an unknown street node {node!r}.')
        per_node[node].append(stop)
    for u, v, edge in graph.edges(data=True):
        distance = edge.get(distance_attribute)
        if distance is None or not isfinite(distance) or distance < 0:
            raise ValueError(f'Street edge {u!r} → {v!r} requires a finite nonnegative distance.')
    meters_per_second = walk_speed_kmph / 3.6
    paths = []
    for source, origin_stops in per_node.items():
        distances = nx.single_source_dijkstra_path_length(
            graph, source, cutoff=max_walk_seconds * meters_per_second, weight=distance_attribute)
        for target, dest_stops in per_node.items():
            if target not in distances:
                continue
            for origin in origin_stops:
                for destination in dest_stops:
                    if origin != destination:
                        paths.append((origin, destination, distances[target] / meters_per_second))
    return tuple(paths)
