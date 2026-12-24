"""Measure timetable compilation and repeated departure queries separately."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import resource
from statistics import median, quantiles
from time import perf_counter
from unittest.mock import patch

from peartree.routing import build_timetable, route
from peartree.routing.timetable import encode_timetable


def benchmark(feed, service_date, samples, repeat, max_transfers, footpaths, backend='python'):
    compile_times = []
    native_encodes = []
    first_query = []
    repeated = []
    reachable = 0
    expected = {}
    def timed_encode(*args):
        start = perf_counter()
        native = encode_timetable(*args)
        native_encodes.append(perf_counter() - start)
        return native

    for _ in range(repeat):
        start = perf_counter()
        with patch('peartree.routing.timetable.encode_timetable', timed_encode):
            timetable = build_timetable(feed, service_date=service_date, footpaths=footpaths,
                                        backend=backend)
        compile_times.append(perf_counter() - start)
        for i, (origin, destination, departure) in enumerate(samples):
            start = perf_counter()
            answer = route(timetable, origin, destination, departure, max_transfers=max_transfers)
            first_query.append(perf_counter() - start)
            reachable += bool(answer)
            if i in expected and answer != expected[i]:
                raise RuntimeError('Timetable query changed after rebuilding the index.')
            expected[i] = answer
        for _ in range(10):
            for i, (origin, destination, departure) in enumerate(samples):
                start = perf_counter()
                answer = route(timetable, origin, destination, departure, max_transfers=max_transfers)
                repeated.append(perf_counter() - start)
                if answer != expected[i]:
                    raise RuntimeError('Timetable query changed after reuse.')
    multiplier = 1 if platform.system() == 'Darwin' else 1024
    return {
        'platform': platform.platform(),
        'backend': timetable.backend,
        'answers_sha256': hashlib.sha256(json.dumps(
            [[asdict(journey) for journey in expected[i]] for i in range(len(samples))],
            sort_keys=True, allow_nan=False,
        ).encode()).hexdigest(),
        'native_encode_median_ms': 1000 * median(native_encodes) if native_encodes else None,
        'build_median_s': median(compile_times),
        'process_peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * multiplier / 2**20,
        'stops': len(timetable.stop_ids), 'patterns': len(timetable.patterns),
        'trips': sum(len(pattern.trips) for pattern in timetable.patterns),
        'reachable_queries_per_index': reachable / repeat,
        'od_departures': samples,
        'first_pass_p50_ms': 1000 * median(first_query),
        'first_pass_p95_ms': 1000 * quantiles(first_query, n=20, method='inclusive')[-1],
        'repeated_p50_ms': 1000 * median(repeated),
        'repeated_p95_ms': 1000 * quantiles(repeated, n=20, method='inclusive')[-1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('feed', type=Path)
    parser.add_argument('--date')
    parser.add_argument('--od', nargs=3, metavar=('ORIGIN', 'DESTINATION', 'SECONDS'),
                        action='append', required=True)
    parser.add_argument('--footpath', nargs=3, metavar=('FROM', 'TO', 'SECONDS'),
                        action='append', default=[])
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--max-transfers', type=int, default=2)
    parser.add_argument('--backend', choices=['python', 'rust', 'auto'], default='python')
    args = parser.parse_args()
    def to_seconds(rows):
        return [(u, v, float(seconds)) for u, v, seconds in rows]

    if args.repeat < 2:
        parser.error('--repeat must be at least 2')
    result = benchmark(args.feed, args.date, to_seconds(args.od), args.repeat,
                       args.max_transfers, to_seconds(args.footpath), args.backend)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
