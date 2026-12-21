"""Compare serial costing with independent threads and spawn workers."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter

import pandas as pd
import psutil

from peartree import get_representative_feed
from peartree.parallel import _default_wait, order_stop_times
from peartree.summarizer import (
    _generate_route_processing_results,
    _linearly_interpolate_infill_times,
    _trim_stop_times_by_timeframe,
)


def _cost_partition(partition):
    stops, trips, start, end, interpolate, custom_callback = partition
    ordered = order_stop_times(stops).reset_index(drop=True)
    if interpolate:
        ordered = _linearly_interpolate_infill_times(ordered)
    estimate = _custom_wait if custom_callback else _default_wait
    return _generate_route_processing_results(ordered, trips, start, end, estimate)


def _custom_wait(start, end, departures):
    return (departures[-1] - departures[0]) / max(1, (len(departures) - 1) * 2)


def _peak_group_rss(stop, readings):
    parent = psutil.Process()
    while not stop.is_set():
        total = parent.memory_info().rss
        for child in parent.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                continue
        readings.append(total)
        stop.wait(0.02)


def _compare(reference, results):
    for expected, parts in zip(reference, zip(*results)):
        combined = pd.concat(parts, ignore_index=True)
        columns = list(expected.columns)
        pd.testing.assert_frame_equal(expected.sort_values(columns).reset_index(drop=True),
                                      combined.sort_values(columns).reset_index(drop=True),
                                      check_dtype=False, rtol=1e-11, atol=1e-10)


def benchmark(args):
    feed = get_representative_feed(args.feed, service_date=args.date)
    stops = _trim_stop_times_by_timeframe(feed.stop_times, args.start, args.end)
    rest = args.start, args.end, args.interpolate, args.custom_callback
    serial = stops, feed.trips, *rest
    reference = _cost_partition(serial)
    summaries = []
    route_ids = sorted(feed.trips.route_id.unique())
    for workers in args.workers:
        partitions = []
        for i in range(workers):
            trips = feed.trips[feed.trips.route_id.isin(route_ids[i::workers])]
            trip_stops = stops[stops.trip_id.isin(trips.trip_id)]
            partitions.append((trip_stops, trips, *rest))
        for method in ('serial', 'threads', 'spawn'):
            if workers > 1 and method == 'serial':
                continue
            samples = []
            peaks = []
            for _ in range(args.repeat):
                done = Event()
                readings = [psutil.Process().memory_info().rss]
                monitor = Thread(target=_peak_group_rss, args=(done, readings), daemon=True)
                monitor.start()
                try:
                    start = perf_counter()
                    if method == 'serial':
                        results = [_cost_partition(serial)]
                    elif method == 'threads':
                        with ThreadPoolExecutor(max_workers=workers) as executor:
                            results = list(executor.map(_cost_partition, partitions))
                    else:
                        with ProcessPoolExecutor(
                                max_workers=workers, mp_context=get_context('spawn')) as executor:
                            results = list(executor.map(_cost_partition, partitions))
                    samples.append(perf_counter() - start)
                finally:
                    done.set()
                    monitor.join()
                peaks.append(max(readings) / 2**20)
                _compare(reference, results)
            summaries.append({'model': method, 'workers': workers, 'median_s': median(samples),
                              'median_parent_plus_children_rss_mib': median(peaks)})
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('feed', type=Path)
    parser.add_argument('--date')
    parser.add_argument('--start', type=int, default=25200)
    parser.add_argument('--end', type=int, default=36000)
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--no-interpolation', dest='interpolate', action='store_false')
    parser.add_argument('--custom-callback', action='store_true')
    args = parser.parse_args()
    if min([args.repeat] + args.workers) < 1:
        parser.error('Repeat and worker counts must be positive.')
    print(json.dumps(benchmark(args), indent=2))


if __name__ == '__main__':
    main()
