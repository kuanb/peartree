from collections import deque
from functools import partial
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pandas as pd
import pytest

from peartree.routing import build_timetable, route



@pytest.fixture(params=['python', 'rust'])
def compile_timetable(request):
    if request.param == 'rust':
        pytest.importorskip('_peartree_native')
    return partial(build_timetable, backend=request.param)


def feed_for(trips, rules=(), extra_stops=()):
    """Make GTFS frames from explicit trip event lists."""
    stop_ids = sorted(set(extra_stops) | {row[0] for _, events in trips for row in events})
    stop_times = []
    trip_rows = []
    for i, (line, events) in enumerate(trips):
        trip_rows.append((str(i), line))
        for pos, (stop, arr, dep, pickup, drop_off) in enumerate(events):
            stop_times.append((str(i), stop, pos, arr, dep, pickup, drop_off))
    return SimpleNamespace(
        trips=pd.DataFrame(trip_rows, columns=['trip_id', 'route_id']),
        stop_times=pd.DataFrame(stop_times, columns=[
            'trip_id', 'stop_id', 'stop_sequence', 'arrival_time', 'departure_time',
            'pickup_type', 'drop_off_type']),
        routes=pd.DataFrame({'route_id': sorted({line for line, _ in trips}), 'route_type': 3}),
        stops=pd.DataFrame({'stop_id': stop_ids, 'stop_lon': -122.27, 'stop_lat': 37.80}),
        frequencies=pd.DataFrame(),
        transfers=pd.DataFrame(rules, columns=[
            'from_stop_id', 'to_stop_id', 'transfer_type', 'min_transfer_time']),
    )


def event(stop, time, pickup=0, drop_off=0):
    return stop, time, time, pickup, drop_off


def exhaustive(trips, paths, origin, destination, departure, limit, budget, rules=()):
    """Enumerate raw ride/walk choices with no reliance on route scan or patterns."""
    rulebook = {(u, v): minimum if kind == 2 else float('inf') if kind == 3 else 0
                for u, v, kind, minimum in rules}
    initial = (origin, departure, 0, 0, None, departure)
    queue = deque([initial])
    explored = {initial}
    arrivals = {}
    while queue:
        stop, time, walked, rides, alighted, alight_time = queue.popleft()
        if stop == destination:
            transfers = max(0, rides - 1)
            arrivals[transfers] = min(time, arrivals.get(transfers, float('inf')))
        next_states = [
            (v, time + cost, walked + cost, rides, alighted, alight_time)
            for u, v, cost in paths if u == stop and walked + cost <= budget
        ]
        if rides <= limit:
            minimum = rulebook.get((alighted, stop), 0)
            for _, events in trips:
                for i, (at, _, dep, pickup, _) in enumerate(events):
                    if stop == at and pickup == 0 and dep >= max(time, alight_time + minimum):
                        next_states.extend(
                            (target, arr, walked, rides + 1, target, arr)
                            for target, arr, _, _, drop_off in events[i + 1:] if drop_off == 0
                        )
        for state in next_states:
            if state not in explored:
                queue.append(state)
                explored.add(state)
    best = float('inf')
    options = []
    for transfers, arrival in sorted(arrivals.items()):
        if arrival < best:
            options.append((transfers, arrival))
            best = arrival
    return options


def test_ac_transit_frozen_walkthrough(compile_timetable):
    path = Path(__file__).parents[1] / 'examples/data/ac_transit_walkthrough.zip'
    paths = [('51a-alight', '1t-board', 300)]
    schedule = compile_timetable(path, footpaths=paths)
    request = 30600
    journey, = route(schedule, 'santa-clara-mozart', '10th-avenue-sb', request,
                     max_transfers=1, max_walk_seconds=300)
    assert journey.arrival == 32580
    assert journey.elapsed == 1980 and journey.transfers == 1
    assert [leg.mode for leg in journey.legs] == ['wait', 'ride', 'walk', 'wait', 'ride']
    assert [leg.duration for leg in journey.legs] == [420, 720, 300, 120, 420]
    assert [leg.route_id for leg in journey.legs if leg.mode == 'ride'] == ['51A', '1T']
    assert not route(schedule, 'santa-clara-mozart', '10th-avenue-sb', 31021)
    assert not route(schedule, '10th-avenue-sb', 'santa-clara-mozart', request)


def test_overtaking_repeated_stops_restrictions_and_pareto_results(compile_timetable):
    trips = [
        ('loop', [event('A', 10, pickup=1), event('X', 15), event('A', 20), event('B', 40)]),
        ('loop', [event('A', 21), event('X', 22), event('A', 23), event('B', 30)]),
        ('slow', [event('A', 10), event('C', 80)]),
        ('connection', [event('B', 30), event('C', 50)]),
    ]
    schedule = compile_timetable(feed_for(trips))
    assert len(schedule.patterns) == 3
    pattern, = [pattern for pattern in schedule.patterns if pattern.route_id == 'loop']
    assert tuple(schedule.stop_ids[i] for i in pattern.stops) == ('A', 'X', 'A', 'B')
    assert len(pattern.trips) == 2
    result = route(schedule, 'A', 'C', 10)
    assert [(j.transfers, j.arrival) for j in result] == [(0, 80), (1, 50)]
    assert [(j.transfers, j.arrival) for j in route(schedule, 'A', 'C', 10, max_transfers=0)] == [(0, 80)]
    assert not route(schedule, 'A', 'C', 41)
    assert route(schedule, 'A', 'C', 10) == result


def test_cumulative_walk_budget_and_stop_pair_transfer_rules(compile_timetable):
    trips = [
        ('first', [event('A', 10), event('B', 20)]),
        ('second', [event('D', 32), event('E', 38)]),
        ('second', [event('D', 40), event('E', 47)]),
    ]
    paths = [('O', 'A', 3), ('B', 'C', 2), ('C', 'D', 5), ('E', 'Z', 3)]
    rules = [('B', 'D', 2, 13)]
    timetable = compile_timetable(feed_for(trips, rules, ('O', 'Z', 'C')), footpaths=paths)
    result, = route(timetable, 'O', 'Z', 0, max_walk_seconds=13)
    assert result.arrival == 50 and result.walking_seconds == 13
    assert sum(leg.duration for leg in result.legs) == result.elapsed
    assert not route(timetable, 'O', 'Z', 0, max_walk_seconds=12)
    assert not route(timetable, 'O', 'Z', 0, max_transfers=0)
    assert not route(timetable, 'O', 'Z', 0, max_walk_seconds=0)
    blocked = compile_timetable(
        feed_for(trips, [('B', 'D', 3, 0)], ('O', 'Z', 'C')), footpaths=paths)
    assert not route(blocked, 'O', 'Z', 0, max_walk_seconds=13)
    with pytest.raises(ValueError, match='transfer_type'):
        compile_timetable(feed_for(trips, [('B', 'D', 1, 0)]))


def test_small_random_timetables_match_raw_event_oracle(compile_timetable):
    rng = Random(1312)
    stops = list('ABCD')
    for _ in range(35):
        trips = []
        for i in range(8):
            clock = rng.randrange(20)
            events = []
            for _ in range(rng.randrange(2, 6)):
                clock += rng.randrange(1, 9)
                stop = rng.choice(stops)
                events.append(event(stop, clock, int(rng.random() < 0.1), int(rng.random() < 0.1)))
            trips.append((str(i % 2), events))
        paths = [(rng.choice(stops), rng.choice(stops), rng.randrange(5)) for _ in range(4)]
        rules = [('A', 'B', 2, 3), ('C', 'C', 3, 0)]
        timetable = compile_timetable(feed_for(trips, rules, stops), footpaths=paths)
        reference = build_timetable(feed_for(trips, rules, stops), footpaths=paths)
        for origin, target in [('A', 'B'), ('D', 'A')]:
            for departure in (0, 7, 20):
                actual = route(timetable, origin, target, departure,
                               max_transfers=2, max_walk_seconds=5)
                assert actual == route(reference, origin, target, departure,
                                       max_transfers=2, max_walk_seconds=5)
                assert [(j.transfers, j.arrival) for j in actual] == exhaustive(
                    trips, paths, origin, target, departure, 2, 5, rules)
                for journey in actual:
                    assert sum(leg.duration for leg in journey.legs) == journey.elapsed


def test_exact_boarding_with_fractional_footpaths(compile_timetable):
    trips = [
        ('1', [event('A', 30500), event('B', 30600)]),
        ('2', [event('D', 30720), event('E', 30800)]),
    ]
    paths = [('B', 'C', 30.2), ('C', 'P', 40.4), ('P', 'D', 49.4)]
    table = compile_timetable(feed_for(trips, extra_stops=('C', 'P')), footpaths=paths)
    journey, = route(table, 'A', 'E', 30500, max_walk_seconds=120)
    assert journey.arrival == 30800
    assert journey.walking_seconds == 120
    assert all(leg.duration >= 0 for leg in journey.legs)


def test_string_gtfs_drop_off_and_numeric_specific_transfer_selectors(compile_timetable):
    trips = [('line', [event('A', 0), event('B', 10, drop_off=1), event('C', 20)])]
    feed = feed_for(trips)
    feed.stop_times['drop_off_type'] = feed.stop_times.drop_off_type.astype(str)
    timetable = compile_timetable(feed)
    assert not route(timetable, 'A', 'B', 0)
    assert route(timetable, 'A', 'C', 0)[0].arrival == 20
    feed.transfers.loc[0] = ('A', 'B', 3, 0)
    feed.transfers['from_route_id'] = [42]
    with pytest.raises(ValueError, match='specific'):
        compile_timetable(feed)


def test_equal_arrival_prefers_less_walking_within_round(compile_timetable):
    trips = [
        ('first', [event('B', 10), event('C', 50)]),
        ('second', [event('A', 12), event('C', 50)]),
    ]
    timetable = compile_timetable(feed_for(trips), footpaths=[('A', 'B', 10)])
    journey, = route(timetable, 'A', 'C', 0, max_transfers=0, max_walk_seconds=10)
    assert journey.arrival == 50 and journey.walking_seconds == 0


def test_street_footpaths_preserve_direction_and_meter_costs():
    import networkx as nx

    from peartree.routing import footpaths_from_street_graph

    streets = nx.MultiDiGraph()
    streets.add_edge('x', 'y', length=125.0, key=7)
    streets.add_edge('x', 'y', length=250.0, key=9)
    streets.add_edge('y', 'z', length=250.0)
    stops = {'A': 'x', 'B': 'z'}
    assert footpaths_from_street_graph(streets, stops, max_walk_seconds=300) == (('A', 'B', 300),)
    assert not footpaths_from_street_graph(streets, stops, max_walk_seconds=299)
    with pytest.raises(ValueError, match='positive'):
        footpaths_from_street_graph(streets, stops, max_walk_seconds=300, walk_speed_kmph=0)


def test_native_opt_in_fallback_when_extension_is_missing(monkeypatch):
    from peartree.routing import _native

    def missing(module):
        raise ModuleNotFoundError(name=module)

    monkeypatch.setattr(_native, 'import_module', missing)
    feed = feed_for([('line', [event('A', 0), event('B', 10)])])
    assert build_timetable(feed).backend == 'python'
    assert build_timetable(feed, backend='auto').backend == 'python'
    with pytest.raises(ImportError, match='peartree-native wheel'):
        build_timetable(feed, backend='rust')
    with pytest.raises(ValueError, match='backend'):
        build_timetable(feed, backend='other')


def test_auto_uses_native_backend_when_available():
    pytest.importorskip('_peartree_native')
    timetable = build_timetable(feed_for([('line', [event('A', 0), event('B', 10)])]),
                                backend='auto')
    assert timetable.backend == 'rust'
    assert route(timetable, 'A', 'B', 0)[0].arrival == 10


def test_after_midnight_preserves_late_boarding_and_stop_ids(compile_timetable):
    path = Path(__file__).parent / 'fixtures' / 'tiny_gtfs.zip'
    table = compile_timetable(path, service_date='2025-01-08')
    journey, = route(table, '004', '003', 86400)
    assert journey.arrival == 86550
    assert journey.legs[-1].trip_id == '003'


def test_incompatible_native_wheel_does_not_break_auto(monkeypatch):
    from peartree.routing import _native

    monkeypatch.setattr(_native, 'import_module', lambda _: SimpleNamespace())
    feed = feed_for([('line', [event('A', 0), event('B', 10)])])
    with pytest.warns(UserWarning, match='Using Python routing'):
        assert build_timetable(feed, backend='auto').backend == 'python'
    with pytest.raises(ImportError, match='compatible peartree-native wheel'):
        build_timetable(feed, backend='rust')
