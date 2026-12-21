"""Benchmark an experimental one-round scan with encoded and Python arrays."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np

from _peartree_scan_probe import scan_round
from peartree.routing import build_timetable


def _indices(timetable, ready):
    return sorted({index for stop in np.flatnonzero(np.isfinite(ready))
                   for index in timetable.stop_patterns[stop]})


def _encode(timetable, patterns):
    arrivals, departures, flags, stops, offsets = [], [], [], [], [0]
    for index in patterns:
        pattern = timetable.patterns[index]
        for trip in pattern.trips:
            arrivals.extend(trip.arrivals)
            departures.extend(trip.departures)
            flags.extend(int(pickup) | int(drop_off) << 1
                         for pickup, drop_off in zip(trip.pickup, trip.drop_off))
            stops.extend(pattern.stops)
            offsets.append(len(stops))
    return (np.asarray(offsets, dtype=np.uintp), np.asarray(stops, dtype=np.uintp),
            np.asarray(arrivals, dtype=float), np.asarray(departures, dtype=float),
            np.asarray(flags, dtype=np.uint8))


def _scan_python(timetable, patterns, ready):
    best = np.full(len(ready), np.inf)
    for index in patterns:
        pattern = timetable.patterns[index]
        for trip in pattern.trips:
            boarded = False
            for stop, arrival, departure, pickup, drop_off in zip(
                    pattern.stops, trip.arrivals, trip.departures, trip.pickup, trip.drop_off):
                if boarded and drop_off and arrival < best[stop]:
                    best[stop] = arrival
                if pickup and departure >= ready[stop]:
                    boarded = True
    return best


def _median_call(function, repeat):
    times = []
    for _ in range(repeat):
        start = perf_counter()
        function()
        times.append(perf_counter() - start)
    return round(1000 * median(times), 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('feed')
    parser.add_argument('origin')
    parser.add_argument('departure', type=float)
    parser.add_argument('--date')
    parser.add_argument('--repeat', type=int, default=30)
    args = parser.parse_args()
    timetable = build_timetable(args.feed, service_date=args.date)
    ready = np.full(len(timetable.stop_ids), np.inf)
    ready[timetable.stop_index[args.origin]] = args.departure
    rounds = []
    for _ in range(2):
        patterns = _indices(timetable, ready)
        encoded = _encode(timetable, patterns)
        expected = _scan_python(timetable, patterns, ready)
        for parallel in (False, True):
            np.testing.assert_array_equal(scan_round(*encoded, ready, parallel), expected)
        rounds.append({
            'patterns': len(patterns), 'stop_events': len(encoded[1]),
            'encode_median_ms': _median_call(lambda: _encode(timetable, patterns), args.repeat),
            'python_median_ms': _median_call(lambda: _scan_python(timetable, patterns, ready), args.repeat),
            'rust_serial_median_ms': _median_call(lambda: scan_round(*encoded, ready, False), args.repeat),
            'rust_rayon_median_ms': _median_call(lambda: scan_round(*encoded, ready, True), args.repeat),
        })
        ready = expected
    print(json.dumps(rounds, indent=2))


if __name__ == '__main__':
    main()
