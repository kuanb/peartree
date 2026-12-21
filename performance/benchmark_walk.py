"""Compare radius indexing against direct great-circle distances."""

import argparse
import hashlib
import json
import platform
import resource
from time import perf_counter

import networkx as nx
import numpy as np
import pandas as pd

from peartree.graph import generate_cross_feed_edges
from peartree.toolkit import generate_graph_node_dataframe, get_nearest_nodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stops', type=int)
    parser.add_argument('method', choices=['index', 'direct'])
    args = parser.parse_args()
    if args.stops < 1:
        parser.error('stops must be positive')
    rng = np.random.default_rng(44)
    ids = [str(i) for i in range(args.stops)]
    samples = pd.DataFrame({'stop_id': ids, 'stop_lat': rng.uniform(37.75, 37.85, args.stops),
                            'stop_lon': rng.uniform(-122.35, -122.23, args.stops)})
    graph = nx.MultiDiGraph(crs='EPSG:4326')
    graph.add_nodes_from((f'grid_{row.stop_id}', {'x': row.stop_lon, 'y': row.stop_lat})
                         for row in samples.itertuples(index=False))
    start = perf_counter()
    if args.method == 'index':
        frame = generate_cross_feed_edges(graph, 'grid', samples, [], 50)
        observations = list(frame.itertuples(index=False, name=None))
    else:
        sites = generate_graph_node_dataframe(graph)
        observations = [
            (row.stop_id, to, distance) for row in samples.itertuples(index=False)
            for to, distance in get_nearest_nodes(
                sites, (row.stop_lat, row.stop_lon), 50, f'grid_{row.stop_id}').items()
        ]
    elapsed = perf_counter() - start
    values = sorted((u, v, round(distance, 8)) for u, v, distance in observations)
    factor = 1 if platform.system() == 'Darwin' else 1024
    print(json.dumps({
        'method': args.method, 'stops': args.stops, 'seconds': round(elapsed, 4),
        'links': len(values), 'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * factor / 2**20,
        'sha256': hashlib.sha256(json.dumps(values).encode()).hexdigest(),
    }))


if __name__ == '__main__':
    main()
