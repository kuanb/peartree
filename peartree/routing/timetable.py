from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from os import PathLike
from types import MappingProxyType
from typing import Mapping

import numpy as np
import pandas as pd

from peartree.feed import InvalidGTFS, load_service_day, require_scheduled_service
from peartree.parallel import interpolate_stop_events, order_stop_times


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


def build_timetable(feed, *, service_date=None, footpaths=()):
    """Compile a selected GTFS feed or load a GTFS path and compile one day.

    Footpaths are directed (from_stop_id, to_stop_id, seconds) triples.
    Supported stop-pair transfer rules are recommended, minimum time and
    prohibited. A rule constrains boarding after alighting, and a footpath
    supplies the actual walking connection when the two stops differ.
    """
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
    ordered = order_stop_times(feed.stop_times)
    missing_trips = set(all_trips.index) - set(ordered.trip_id)
    if missing_trips:
        sample = min(missing_trips)
        raise InvalidGTFS(f'Trip {sample!r} has no stop times.')
    for trip_id, rows in ordered.groupby('trip_id', sort=False):
        trip = all_trips.loc[trip_id]
        if rows[['arrival_time', 'departure_time']].isna().any().any():
            rows = interpolate_stop_events(rows)
        arrivals = rows.arrival_time.to_numpy(dtype=float)
        departures = rows.departure_time.to_numpy(dtype=float)
        if (not np.isfinite(arrivals).all() or not np.isfinite(departures).all()
                or (arrivals < 0).any() or (departures < arrivals).any()
                or (arrivals[1:] < departures[:-1]).any()):
            raise InvalidGTFS(f'Trip {trip_id!r} has missing or nonmonotonic service times.')
        pickup = tuple(rows.pickup_type.fillna(0).eq(0)) if 'pickup_type' in rows else (True,) * len(rows)
        drop_off = (tuple(rows.drop_off_type.fillna(0).eq(0))
                    if 'drop_off_type' in rows else (True,) * len(rows))
        stops = tuple(stop_index[stop] for stop in rows.stop_id)
        direction = trip.get('direction_id')
        key = trip.route_id, int(direction) if pd.notna(direction) and direction in (0, 1) else None, stops
        groups[key].append(_Trip(trip_id, tuple(arrivals), tuple(departures), pickup, drop_off))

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
    return Timetable(stop_ids, MappingProxyType(stop_index), patterns,
                     tuple(tuple(indices) for indices in reverse),
                     tuple(tuple(links.items()) for links in paths),
                     MappingProxyType(_transfer_rules(feed, stop_index)), selected)
