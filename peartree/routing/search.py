from collections import defaultdict, deque
from dataclasses import dataclass
from math import inf, isclose
from numbers import Integral
from typing import Literal

from .timetable import Timetable, _seconds


@dataclass(frozen=True, slots=True)
class Leg:
    mode: Literal['walk', 'wait', 'ride']
    from_stop_id: str
    to_stop_id: str
    departure: float
    arrival: float
    route_id: str | None = None
    trip_id: str | None = None

    @property
    def duration(self):
        return self.arrival - self.departure


@dataclass(frozen=True, slots=True)
class Journey:
    departure: float
    arrival: float
    boardings: int
    walking_seconds: float
    legs: tuple[Leg, ...]

    @property
    def transfers(self):
        return max(0, self.boardings - 1)

    @property
    def elapsed(self):
        return self.arrival - self.departure


@dataclass(frozen=True, slots=True, eq=False)
class _Label:
    stop: int
    arrival: float
    walked: float
    alighted_stop: int | None
    alighted_time: float
    previous: '_Label | None'
    legs: tuple[Leg, ...]


def _dominates(first, second):
    return (first.alighted_stop == second.alighted_stop
            and first.arrival <= second.arrival
            and first.walked <= second.walked
            and first.alighted_time <= second.alighted_time)


def _insert(labels, candidate):
    at_stop = labels[candidate.stop]
    if any(_dominates(existing, candidate) for existing in at_stop):
        return False
    at_stop[:] = [existing for existing in at_stop if not _dominates(candidate, existing)]
    at_stop.append(candidate)
    return True


def _expand_footpaths(timetable, labels, seeds, walking_limit):
    frontier = deque(seeds)
    stops = timetable.stop_ids
    while frontier:
        label = frontier.popleft()
        if label not in labels[label.stop]:
            continue
        for target, seconds in timetable.footpaths[label.stop]:
            walked = label.walked + seconds
            if walked > walking_limit and not isclose(walked, walking_limit, abs_tol=1e-9, rel_tol=0):
                continue
            walked = min(walked, walking_limit)
            arrival = label.arrival + seconds
            leg = Leg('walk', stops[label.stop], stops[target], label.arrival, arrival)
            candidate = _Label(target, arrival, walked, label.alighted_stop,
                               label.alighted_time, label, (leg,))
            if _insert(labels, candidate):
                frontier.append(candidate)


def _earliest_boarding(timetable, label):
    if label.alighted_stop is None:
        return label.arrival
    minimum = timetable.transfer_rules.get((label.alighted_stop, label.stop), 0)
    return max(label.arrival, label.alighted_time + minimum)


def _scan_round(timetable, previous, reached, earlier_rounds, target, arrival_limit):
    """Use prior-round labels to scan each affected route pattern."""
    marked = {pattern for stop in previous for pattern in timetable.stop_patterns[stop]}
    stops = timetable.stop_ids
    for index in sorted(marked):
        pattern = timetable.patterns[index]
        available = [
            [(ready, label) for label in previous.get(stop, ())
             if (ready := _earliest_boarding(timetable, label)) <= arrival_limit]
            for stop in pattern.stops
        ]
        first = next((i for i, labels in enumerate(available) if labels), len(available))
        for trip in pattern.trips:
            boarded = None
            departure = 0.0
            for position in range(first, len(pattern.stops)):
                stop = pattern.stops[position]
                if trip.arrivals[position] > arrival_limit:
                    break
                if boarded is not None and trip.drop_off[position]:
                    arrival = float(trip.arrivals[position])
                    if not any(label.walked <= boarded.walked and label.arrival <= arrival
                               for label in earlier_rounds.get(stop, ()) if label.alighted_stop == stop):
                        boarding_time = max(boarded.arrival, departure)
                        ride = _ride_label(stops, stop, arrival, boarding_time, pattern, trip, boarded)
                        _insert(reached, ride)
                        if stop == target:
                            arrival_limit = min(arrival_limit, ride.arrival)
                if trip.pickup[position]:
                    event = trip.departures[position]
                    for earliest, label in available[position]:
                        feasible = event >= earliest or isclose(event, earliest, abs_tol=1e-9, rel_tol=0)
                        if feasible and (boarded is None or label.walked < boarded.walked):
                            boarded, departure = label, float(event)


def _ride_label(stops, stop, arrival, boarding_time, pattern, trip, boarded):
    arrival = max(boarding_time, arrival)
    ride = Leg('ride', stops[boarded.stop], stops[stop], boarding_time,
               arrival, pattern.route_id, trip.trip_id)
    legs = (ride,)
    if boarded.arrival < boarding_time:
        wait = Leg('wait', stops[boarded.stop], stops[boarded.stop], boarded.arrival, boarding_time)
        legs = (wait, ride)
    return _Label(stop, arrival, boarded.walked, stop, arrival, boarded, legs)


def _scan_native_round(timetable, previous, reached, earlier_rounds, target, arrival_limit):
    labels = []
    ready = []
    for stop, stop_labels in previous.items():
        boardings = []
        for label in stop_labels:
            earliest = _earliest_boarding(timetable, label)
            if earliest <= arrival_limit:
                boardings.append((len(labels), earliest, label.arrival, label.walked))
                labels.append(label)
        if boardings:
            ready.append((stop, boardings))
    earlier = [
        (stop, [(label.arrival, label.walked) for label in at_stop if label.alighted_stop == stop])
        for stop, at_stop in earlier_rounds.items()
    ]
    for stop, rides in timetable._native.scan_round(ready, earlier, target, arrival_limit):
        for pattern_id, trip_id, label_id, departure, arrival in rides:
            pattern = timetable.patterns[pattern_id]
            reached[stop].append(_ride_label(
                timetable.stop_ids, stop, arrival, departure, pattern,
                pattern.trips[trip_id], labels[label_id],
            ))


def _journey(label, departure, boardings):
    reversed_batches = []
    current = label
    while current.previous is not None:
        reversed_batches.append(current.legs)
        current = current.previous
    legs = tuple(leg for batch in reversed(reversed_batches) for leg in batch)
    return Journey(departure, label.arrival, boardings, label.walked, legs)


def route(timetable: Timetable, origin: str, destination: str, departure: float, *,
          max_transfers: int = 3, max_walk_seconds: float = inf) -> tuple[Journey, ...]:
    """Return nondominated arrival/transfer options in service-day seconds.

    A transfer is a boarding after the first ride. Walking before, between
    and after rides uses a single cumulative budget. An empty tuple means
    the destination is unreachable within the supplied limits.
    """
    departure = _seconds(departure, 'Departure')
    if isinstance(max_transfers, bool) or not isinstance(max_transfers, Integral) or max_transfers < 0:
        raise ValueError('max_transfers must be a nonnegative integer.')
    walking_limit = inf if max_walk_seconds == inf else _seconds(max_walk_seconds, 'Walking budget')
    try:
        source, target = timetable.stop_index[origin], timetable.stop_index[destination]
    except KeyError as exc:
        raise ValueError(f'Unknown timetable stop: {exc.args[0]!r}.') from exc
    if source == target:
        return (Journey(departure, departure, 0, 0, ()),)

    initial = _Label(source, departure, 0, None, departure, None, ())
    previous = defaultdict(list, {source: [initial]})
    _expand_footpaths(timetable, previous, (initial,), walking_limit)
    earlier_rounds = defaultdict(list)
    options = []
    scan = _scan_round if timetable._native is None else _scan_native_round
    for boardings in range(max_transfers + 2):
        if boardings:
            reached = defaultdict(list)
            arrival_limit = options[-1].arrival if options else inf
            scan(timetable, previous, reached, earlier_rounds, target, arrival_limit)
            if not reached:
                break
            seeds = [label for at_stop in reached.values() for label in at_stop]
            _expand_footpaths(timetable, reached, seeds, walking_limit)
            for stop, labels in previous.items():
                for label in labels:
                    _insert(earlier_rounds, label)
            previous = reached
        if target in previous:
            goal = min(previous[target], key=lambda label: (label.arrival, label.walked))
            # Walking and the first boarding both have zero transfers.
            if options and max(0, boardings - 1) == options[-1].transfers:
                best = options[-1]
                if (goal.arrival, goal.walked) >= (best.arrival, best.walking_seconds):
                    continue
                options.pop()
            if not options or goal.arrival < options[-1].arrival:
                options.append(_journey(goal, departure, boardings))
    return tuple(options)
