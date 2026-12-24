from collections import defaultdict
from dataclasses import dataclass, field as dataclass_field
from math import isfinite
from numbers import Real
from os import PathLike
from types import MappingProxyType
from typing import Mapping

import numpy as np
import pandas as pd

from peartree.feed import InvalidGTFS, load_service_day, require_scheduled_service
from peartree.parallel import order_stop_times
from peartree.summarizer import _linearly_interpolate_infill_times

from ._native import encode_timetable, native_timetable_class


@dataclass(frozen=True, slots=True)
class _Trip:
    trip_id: str
    arrivals: tuple[float, ...]
    departures: tuple[float, ...]
    pickup: tuple[bool, ...]
    drop_off: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class _Pattern:
    route_id: str
    direction_id: int | None
    stops: tuple[int, ...]
    trips: tuple[_Trip, ...]


@dataclass(frozen=True, slots=True)
class Timetable:
    """Reusable service-day index produced by build_timetable."""

    stop_ids: tuple[str, ...]
    stop_index: Mapping[str, int]
    patterns: tuple[_Pattern, ...]
    stop_patterns: tuple[tuple[int, ...], ...]
    footpaths: tuple[tuple[tuple[int, float], ...], ...]
    transfer_rules: Mapping[tuple[int, int], float]
    service_date: object = None
    _native: object = dataclass_field(default=None, init=False, repr=False, compare=False, hash=False)

    @property
    def backend(self) -> str:
        """The routing backend in use for this timetable."""
        return 'rust' if self._native is not None else 'python'


def _seconds(value, label):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
        raise ValueError(f'{label} must be a finite nonnegative number of seconds.')
    return float(value)


def _transfer_rules(feed, stop_index):
    rules = {}
    if feed.transfers.empty:
        return rules
    if not {'from_stop_id', 'to_stop_id', 'transfer_type'} <= set(feed.transfers):
        raise InvalidGTFS('transfers.txt requires stop IDs and transfer_type.')
    specific_fields = (
        'from_route_id', 'to_route_id', 'from_trip_id', 'to_trip_id',
    )
    for row in feed.transfers.itertuples(index=False):
        for field in specific_fields:
            value = getattr(row, field, '')
            if pd.notna(value) and str(value).strip():
                raise InvalidGTFS('Route- and trip-specific transfers.txt rules are unsupported.')
        kind = row.transfer_type
        if kind not in (0, 2, 3):
            raise InvalidGTFS(f'Unsupported transfers.txt transfer_type {kind!r}.')
        if row.from_stop_id not in stop_index or row.to_stop_id not in stop_index:
            raise InvalidGTFS('Transfers must reference known scheduled stops.')
        pair = stop_index[row.from_stop_id], stop_index[row.to_stop_id]
        if pair in rules:
            raise InvalidGTFS('Duplicate stop pair in transfers.txt.')
        if kind == 2:
            try:
                rules[pair] = _seconds(float(getattr(row, 'min_transfer_time', np.nan)),
                                       'min_transfer_time')
            except (TypeError, ValueError) as exc:
                raise InvalidGTFS('Type 2 transfers require a valid min_transfer_time.') from exc
        else:
            rules[pair] = np.inf if kind == 3 else 0.0
    return rules


def build_timetable(feed, *, service_date=None, footpaths=(), backend='python'):
    """Compile a selected GTFS feed or load a GTFS path and compile one day.

    Footpaths are directed (from_stop_id, to_stop_id, seconds) triples.
    Supported stop-pair transfer rules are recommended, minimum time and
    prohibited. A rule constrains boarding after alighting, and a footpath
    supplies the actual walking connection when the two stops differ.

    Use backend='rust' to require the optional native wheel or backend='auto'
    to use it when available. The default uses the Python implementation.
    """
    constructor = native_timetable_class(backend)
    selected = None
    if isinstance(feed, (str, PathLike)):
        feed, selected, _ = load_service_day(feed, service_date)
    elif service_date is not None:
        raise ValueError('service_date can only be used when passing a GTFS path.')
    require_scheduled_service(feed)
    stop_ids = tuple(sorted(feed.stops.stop_id))
    stop_index = {stop: index for index, stop in enumerate(stop_ids)}
    all_trips = feed.trips.set_index('trip_id')
    groups = defaultdict(list)
    ordered = order_stop_times(feed.stop_times).reset_index(drop=True)
    ordered = _linearly_interpolate_infill_times(ordered)
    trip_ids = ordered.trip_id.to_numpy()
    missing_trips = set(all_trips.index) - set(trip_ids)
    if missing_trips:
        sample = min(missing_trips)
        raise InvalidGTFS(f'Trip {sample!r} has no stop times.')
    arrivals = ordered.arrival_time.to_numpy(dtype=float)
    departures = ordered.departure_time.to_numpy(dtype=float)
    stop_codes = ordered.stop_id.map(stop_index).to_numpy()
    ordinary = {}
    for field in ('pickup_type', 'drop_off_type'):
        if field in ordered:
            try:
                ordinary[field] = pd.to_numeric(ordered[field]).fillna(0).eq(0).to_numpy()
            except (ValueError, TypeError) as exc:
                raise InvalidGTFS(f'Invalid {field} in stop_times.txt.') from exc
        else:
            ordinary[field] = np.ones(len(ordered), dtype=bool)
    changes = np.flatnonzero(trip_ids[1:] != trip_ids[:-1]) + 1
    invalid = (~np.isfinite(arrivals) | ~np.isfinite(departures)
               | (arrivals < 0) | (departures < arrivals))
    reversed_pairs = arrivals[1:] < departures[:-1]
    reversed_pairs[changes - 1] = False
    invalid[1:] |= reversed_pairs
    if invalid.any():
        raise InvalidGTFS(f'Trip {trip_ids[invalid][0]!r} has missing or nonmonotonic service times.')
    boundaries = np.r_[0, changes, len(ordered)]
    directions = all_trips.get('direction_id', pd.Series(dtype=float)).to_dict()
    routes = all_trips.route_id.to_dict()
    for start, end in zip(boundaries, boundaries[1:]):
        trip_id = trip_ids[start]
        direction = directions.get(trip_id)
        stops = tuple(map(int, stop_codes[start:end]))
        key = routes[trip_id], int(direction) if pd.notna(direction) and direction in (0, 1) else None, stops
        groups[key].append(_Trip(
            trip_id, tuple(arrivals[start:end]), tuple(departures[start:end]),
            tuple(ordinary['pickup_type'][start:end]), tuple(ordinary['drop_off_type'][start:end])))

    patterns = tuple(_Pattern(*key, tuple(trips)) for key, trips in groups.items())
    reverse = [[] for _ in stop_ids]
    for idx, pattern in enumerate(patterns):
        for stop in dict.fromkeys(pattern.stops):
            reverse[stop].append(idx)
    paths = [dict() for _ in stop_ids]
    for source, target, seconds in footpaths:
        if source not in stop_index or target not in stop_index:
            raise ValueError(f'Footpath references an unknown stop: {source!r} to {target!r}.')
        seconds = _seconds(seconds, 'Footpath duration')
        source_index, target_index = stop_index[source], stop_index[target]
        if source_index != target_index:
            paths[source_index][target_index] = min(seconds, paths[source_index].get(target_index, np.inf))
    timetable = Timetable(stop_ids, MappingProxyType(stop_index), patterns,
                          tuple(tuple(indices) for indices in reverse),
                          tuple(tuple(links.items()) for links in paths),
                          MappingProxyType(_transfer_rules(feed, stop_index)), selected)
    if constructor is not None:
        object.__setattr__(timetable, '_native', encode_timetable(timetable, constructor))
    return timetable
