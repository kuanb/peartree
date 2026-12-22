"""Offline benchmark for representative GTFS graph construction."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import hashlib
from importlib import import_module
from importlib.metadata import version
import json
from pathlib import Path
import platform
import resource
from statistics import median
from time import perf_counter
from unittest.mock import patch

import partridge

from peartree import load_feed_as_graph
from peartree import graph, paths, summarizer


@contextmanager
def timed(timings, stage):
    start = perf_counter()
    try:
        yield
    finally:
        timings[stage] += perf_counter() - start


def measure_calls(stack, timings, module, name, stage):
    original = getattr(module, name, None)
    if original is None:
        return

    def wrapped(*args, **kwargs):
        with timed(timings, stage):
            return original(*args, **kwargs)

    stack.enter_context(patch.object(module, name, wrapped))


def optional_module(name):
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        return None


def graph_checksum(result):
    nodes = sorted((node, data) for node, data in result.nodes(data=True))
    edges = sorted((u, v, data['mode'], round(data['length'], 8))
                   for u, v, data in result.edges(data=True))
    return hashlib.sha256(json.dumps(
        [nodes, edges], sort_keys=True, allow_nan=False).encode()).hexdigest()


def run_trial(args, selected_feed=None):
    times = defaultdict(float)
    cold = selected_feed is None
    loader = getattr(args, 'stop_times_reader', 'default')
    with ExitStack() as stack:
        for module, function, stage in [
            (partridge, 'load_feed', 'feed_open'),
            (optional_module('peartree.feed'), '_open_source', 'feed_open'),
            (optional_module('peartree.feed'), '_select_service_day', 'calendar_and_trips'),
            (summarizer, '_linearly_interpolate_infill_times', 'interpolation'),
            (summarizer, '_generate_route_processing_results', 'edge_and_wait_observations'),
            (graph, 'generate_summary_edge_costs', 'edge_aggregation'),
            (graph, 'generate_summary_wait_times', 'wait_aggregation'),
            (graph, 'generate_cross_feed_edges', 'walking'),
            (graph, '_add_nodes_and_edges', 'graph_nodes_and_edges'),
            (graph, '_add_cross_feed_edges', 'graph_walk_edges'),
        ]:
            measure_calls(stack, times, module, function, stage)
        with timed(times, 'total'):
            if selected_feed is None:
                with timed(times, 'service_selection'):
                    options = {'service_date': args.date} if args.date is not None else {}
                    selected_feed = paths.get_representative_feed(str(args.feed), **options)
            counts = {}
            for table in ('trips', 'stop_times', 'stops', 'routes', 'frequencies'):
                with timed(times, f'table_{table}'):
                    if cold and table == 'stop_times' and loader != 'default':
                        from .gtfs_probe import load_stop_times

                        load_stop_times(selected_feed, loader, times)
                    counts[table] = len(getattr(selected_feed, table))
            with timed(times, 'graph_build'):
                result = load_feed_as_graph(
                    selected_feed, args.start, args.end, name='bench',
                    impute_walk_transfers=True, use_multiprocessing=args.parallel)
    return selected_feed, times, counts, result


def benchmark(args):
    results = {}
    identity = None
    feed = None
    for mode in ('cold', 'warm'):
        samples = []
        for _ in range(args.repeat):
            feed, times, counts, result = run_trial(args, feed if mode == 'warm' else None)
            samples.append(times)
            digest = graph_checksum(result)
            if identity is not None and digest != identity:
                raise RuntimeError('Graph output differed between trials.')
            identity = digest
        results[mode] = {
            k: round(median(sample.get(k, 0) for sample in samples), 6)
            for k in sorted(set().union(*samples))
        }
    rss_factor = 1 if platform.system() == 'Darwin' else 1024
    return {
        'feed': args.feed.name,
        'bytes': args.feed.stat().st_size,
        'input_sha256': hashlib.sha256(args.feed.read_bytes()).hexdigest(),
        'trip_rows_and_tables': counts,
        'window_seconds': [args.start, args.end],
        'service_date': args.date or 'busiest',
        'parallel': args.parallel,
        'stop_times_reader': getattr(args, 'stop_times_reader', 'default'),
        'graph': {'nodes': result.number_of_nodes(), 'edges': result.number_of_edges(),
                  'sha256': identity},
        'versions': {pkg: version(pkg) for pkg in ('numpy', 'pandas', 'partridge', 'networkx')},
        'python': platform.python_version(),
        'platform': platform.platform(),
        'repeat': args.repeat,
        'peak_parent_rss_mib': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                     * rss_factor / 2**20, 2),
        'peak_child_rss_mib': round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
                                    * rss_factor / 2**20, 2),
        'median_seconds': results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('feed', type=Path, help='local GTFS ZIP')
    parser.add_argument('--date', help='explicit GTFS service date')
    parser.add_argument('--start', type=int, default=7 * 3600)
    parser.add_argument('--end', type=int, default=10 * 3600)
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--parallel', action='store_true')
    parser.add_argument('--stop-times-reader', choices=['default', 'filtered-python', 'rust-probe'],
                        default='default', help='experimental graph benchmark readers')
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    print(json.dumps(benchmark(args), indent=2))


if __name__ == '__main__':
    main()
