"""Compare PR and target-branch GTFS stage timings on one machine."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from importlib.metadata import version
from io import StringIO
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROUTES, TRIPS_PER_ROUTE, STOPS_PER_ROUTE = 24, 28, 24
REQUIRED = {
    'total', 'service_selection', 'table_stops', 'table_stop_times', 'graph_build', 'walking',
}


def write_fixture(path):
    """Make a single-date workload with ride edges and neighboring stop pairs."""
    tables = {
        'agency': [('agency_id', 'agency_name', 'agency_url', 'agency_timezone'),
                   ('1', 'Benchmark Transit', 'https://example.com', 'America/Los_Angeles')],
        'routes': [('route_id', 'agency_id', 'route_short_name', 'route_long_name', 'route_type')],
        'stops': [('stop_id', 'stop_name', 'stop_lat', 'stop_lon')],
        'trips': [('route_id', 'service_id', 'trip_id', 'direction_id')],
        'stop_times': [('trip_id', 'arrival_time', 'departure_time', 'stop_id', 'stop_sequence')],
        'calendar_dates': [('service_id', 'date', 'exception_type'), ('day', '20251201', 1)],
    }
    for route in range(ROUTES):
        tables['routes'].append((route, '1', f'R{route}', f'Route {route}', 3))
        for stop in range(STOPS_PER_ROUTE):
            # Pairs of routes are about 17 m apart. Stops along each route
            # are over 100 m apart, comfortably outside the walking radius.
            latitude = 37.7 + (route // 2) * 0.004
            longitude = -122.4 + stop * 0.0012 + (route % 2) * 0.0002
            tables['stops'].append((f'{route}-{stop}', f'Stop {route}-{stop}',
                                    f'{latitude:.6f}', f'{longitude:.6f}'))
        for trip in range(TRIPS_PER_ROUTE):
            trip_id = f'{route}-{trip}'
            tables['trips'].append((route, 'day', trip_id, 0))
            for stop in range(STOPS_PER_ROUTE):
                seconds = 25200 + trip * 240 + stop * 80
                hours, rest = divmod(seconds, 3600)
                minutes, seconds = divmod(rest, 60)
                clock = f'{hours:02}:{minutes:02}:{seconds:02}'
                tables['stop_times'].append((trip_id, clock, clock, f'{route}-{stop}', stop))

    with ZipFile(path, 'w') as archive:
        for name, rows in tables.items():
            output = StringIO()
            csv.writer(output, lineterminator='\n').writerows(rows)
            archive.writestr(ZipInfo(f'{name}.txt'), output.getvalue(), compress_type=ZIP_DEFLATED)


def measure(fixture, source):
    """Run a clean sample with imports and fixture generation outside the timers."""
    import peartree

    # The script directory contains the candidate's benchmark module.
    # Use that same instrumentation even if the target has its own harness.
    from benchmark import optional_module, run_trial

    if Path(peartree.__file__).resolve().parent.parent != source:
        raise RuntimeError(f'Expected Peartree from {source}, got {peartree.__file__}')
    args = argparse.Namespace(feed=fixture, date=None, start=25200, end=36000, parallel=False)
    feed, times, counts, graph = run_trial(args)
    stop_count = ROUTES * STOPS_PER_ROUTE
    expected_edges = {'transit': ROUTES * (STOPS_PER_ROUTE - 1), 'walk': stop_count}
    edges = Counter(edge['mode'] for _, _, edge in graph.edges(data=True))
    if (counts['stop_times'] != ROUTES * TRIPS_PER_ROUTE * STOPS_PER_ROUTE
            or len(graph) != stop_count or edges != expected_edges):
        raise RuntimeError(f'Unexpected benchmark workload: {counts}, {len(graph)} nodes, {edges}')

    routing = optional_module('peartree.routing')
    if routing is not None and hasattr(routing, 'build_timetable'):
        start = perf_counter()
        table = routing.build_timetable(feed)
        times['timetable_index'] = perf_counter() - start
        if len(table.stop_ids) != counts['stops']:
            raise RuntimeError('Timetable index omitted expected stops')

    if missing := REQUIRED - times.keys():
        raise RuntimeError(f'Missing required benchmark stages: {sorted(missing)}')
    return {
        'seconds': dict(times),
        'rows': counts,
        'nodes': len(graph),
        'edges': dict(edges),
        'versions': {'python': platform.python_version(), **{
            name: version(name) for name in ('numpy', 'pandas', 'partridge', 'networkx', 'shapely')
        }},
    }


def compare(baseline, candidate, *, relative=0.25, absolute=0.025):
    """Allow an absolute floor, relative slowdown, and observed baseline variation."""
    results = {}
    for stage in sorted(baseline.keys() | candidate.keys()):
        old = baseline.get(stage)
        new = candidate.get(stage)
        if old is None or new is None:
            results[stage] = {
                'baseline': median(old) if old else None,
                'candidate': median(new) if new else None,
                'status': ('candidate only' if old is None else
                           'regression' if stage == 'timetable_index' else 'baseline only'),
            }
            continue
        base, head = median(old), median(new)
        mad = median(abs(sample - base) for sample in old)
        budget = max(absolute, relative * base, 3 * mad)
        results[stage] = {
            'baseline': base, 'candidate': head, 'budget': budget,
            'status': 'regression' if head - base > budget else 'pass',
        }
    return results


def _sample(python, checkout, fixture):
    harness = Path(__file__).resolve()
    env = os.environ | {
        'PYTHONPATH': str(checkout),
        'PYTHONHASHSEED': '0', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
    }
    command = [str(python), str(harness), 'sample', str(fixture), str(checkout)]
    result = subprocess.run(command, cwd=checkout, env=env, text=True,
                            capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f'Sampling {checkout} failed\n{result.stdout}{result.stderr}')
    return json.loads(result.stdout)


def _markdown(report):
    base, head = report['baseline'], report['candidate']
    lines = [
        '## GTFS performance',
        '',
        f"Base `{base['revision']}` · Candidate `{head['revision']}`",
        '',
        f"{len(base['samples'])} alternating samples per revision. "
        "Medians in milliseconds. A comparable stage fails if its median slowdown exceeds the larger "
        "of 25%, 25 ms, or three baseline median absolute deviations.",
        '',
        f"Base dependencies `{json.dumps(base['samples'][0]['versions'], sort_keys=True)}`",
        f"Candidate dependencies `{json.dumps(head['samples'][0]['versions'], sort_keys=True)}`",
        '',
        '| Stage | Base | Candidate | Increase | Result |',
        '| --- | ---: | ---: | ---: | --- |',
    ]
    for stage, row in report['comparison'].items():
        old, new = row['baseline'], row['candidate']
        old_label = f'{old * 1000:.1f}' if old is not None else '—'
        new_label = f'{new * 1000:.1f}' if new is not None else '—'
        delta = f'{(new - old) * 1000:+.1f}' if old is not None and new is not None else '—'
        lines.append(f"| `{stage}` | {old_label} | {new_label} | {delta} | {row['status']} |")
    return '\n'.join(lines) + '\n'


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fixture = output / 'benchmark.zip'
    write_fixture(fixture)
    arms = {
        'baseline': (args.baseline_python.absolute(), args.baseline.resolve()),
        'candidate': (args.candidate_python.absolute(), args.candidate.resolve()),
    }
    report = {'fixture_sha256': hashlib.sha256(fixture.read_bytes()).hexdigest()}
    durations = {}
    for name, (_, checkout) in arms.items():
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=checkout, text=True).strip()
        report[name] = {'revision': revision, 'samples': []}
        durations[name] = defaultdict(list)
    # First samples warm filesystem caches and are discarded for both sides.
    for python, checkout in arms.values():
        _sample(python, checkout, fixture)
    for trial in range(args.repeat):
        order = ('baseline', 'candidate') if trial % 2 == 0 else ('candidate', 'baseline')
        for name in order:
            sample = _sample(*arms[name], fixture)
            report[name]['samples'].append(sample)
            for stage, seconds in sample['seconds'].items():
                if not math.isfinite(seconds) or seconds < 0:
                    raise RuntimeError(f'Invalid timing for {stage}: {seconds}')
                durations[name][stage].append(seconds)
    for name, stages in durations.items():
        if any(len(samples) != args.repeat for samples in stages.values()):
            raise RuntimeError(f'Inconsistent benchmark stages for {name}')
    report['comparison'] = compare(durations['baseline'], durations['candidate'])
    (output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    summary = _markdown(report)
    (output / 'summary.md').write_text(summary)
    if path := os.environ.get('GITHUB_STEP_SUMMARY'):
        with Path(path).open('a') as stream:
            stream.write(summary)
    print(summary)
    return int(any(row['status'] == 'regression' for row in report['comparison'].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    sampler = commands.add_parser('sample')
    sampler.add_argument('fixture', type=Path)
    sampler.add_argument('source', type=Path)
    runner = commands.add_parser('compare')
    for label in ('baseline', 'candidate'):
        runner.add_argument(f'--{label}', type=Path, required=True)
        runner.add_argument(f'--{label}-python', type=Path, required=True)
    runner.add_argument('--repeat', type=int, default=5)
    runner.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'sample':
        print(json.dumps(measure(args.fixture, args.source)))
    else:
        if args.repeat < 3 or args.repeat % 2 == 0:
            parser.error('--repeat must be an odd number of at least three samples')
        sys.exit(run(args))


if __name__ == '__main__':
    main()
