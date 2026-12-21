"""GTFS service-day selection using Partridge's lazy table loader."""

from datetime import date, datetime, timedelta
from os.path import getsize
from os import fspath
from pathlib import Path
from tempfile import TemporaryDirectory
from weakref import finalize
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
import partridge as ptg
from partridge.config import default_config, empty_config
from partridge.utilities import detect_encoding


class InvalidGTFS(ValueError):
    """The feed is missing usable schedule data."""


_WEEKDAYS = (
    'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday',
)


class _Feed(ptg.gtfs.Feed):
    """Keep IDs such as 'NA' and 'NULL' when reading a Partridge table."""

    def _read_csv(self, filename):
        path = self._pathmap.get(filename)
        if path is None or getsize(path) == 0:
            columns = default_config().nodes.get(filename, {}).get('required_columns', ())
            return pd.DataFrame(columns=columns)
        with open(path, 'rb') as source:
            encoding = detect_encoding(source)
        frame = pd.read_csv(path, dtype=str, encoding=encoding, index_col=False,
                            keep_default_na=False, na_values=[''])
        frame.columns = frame.columns.str.strip()
        if not frame.empty:
            for column in frame.columns:
                frame[column] = frame[column].str.strip()
        return frame


class _SourceFeed(_Feed):
    def get(self, filename):
        # Calendar selection and the filtered view both need the raw trips.
        # Other raw tables can be released after the filtered view reads them.
        if filename == 'trips.txt':
            return super().get(filename)
        return self._read_csv(filename)


def _open_source(path):
    if Path(path).is_dir():
        return path, None
    extracted = TemporaryDirectory(prefix='peartree-gtfs-')
    try:
        with ZipFile(path) as archive:
            archive.extractall(extracted.name)
    except BaseException:
        extracted.cleanup()
        raise
    return extracted.name, extracted


def _select_service_day(feed, service_date):
    """Return the effective date, service IDs and trip count."""
    trips = feed.trips
    if trips.empty or not {'service_id', 'trip_id', 'route_id'} <= set(trips):
        raise InvalidGTFS('GTFS requires trips.txt with trip_id, route_id and service_id.')
    if trips[['service_id', 'trip_id', 'route_id']].isna().any().any():
        raise InvalidGTFS('trips.txt has missing service_id, trip_id or route_id values.')
    trip_counts = trips.groupby('service_id').size().to_dict()
    active = {}
    calendar = feed.calendar
    if not calendar.empty:
        relevant = calendar[calendar.service_id.isin(trip_counts)]
        for row in relevant.itertuples(index=False):
            if service_date is not None:
                dates = (service_date,) if row.start_date <= service_date <= row.end_date else ()
            else:
                duration = (row.end_date - row.start_date).days
                dates = (row.start_date + timedelta(days=n) for n in range(duration + 1))
            for day in dates:
                if getattr(row, _WEEKDAYS[day.weekday()]) == 1:
                    active.setdefault(day, set()).add(row.service_id)

    exceptions = feed.calendar_dates
    if not exceptions.empty:
        relevant = exceptions[exceptions.service_id.isin(trip_counts)]
        if service_date is not None:
            relevant = relevant[relevant.date == service_date]
        for row in relevant.itertuples(index=False):
            if row.exception_type == 1:
                active.setdefault(row.date, set()).add(row.service_id)
            elif row.exception_type == 2:
                active.setdefault(row.date, set()).discard(row.service_id)
            else:
                raise InvalidGTFS(f'Invalid calendar exception type {row.exception_type!r}.')

    counts = {
        day: sum(trip_counts[service] for service in services)
        for day, services in active.items() if services
    }
    if not counts:
        suffix = f' on {service_date}' if service_date is not None else ''
        raise InvalidGTFS(f'No scheduled GTFS trips{suffix}. Check calendar.txt and calendar_dates.txt.')
    selected = min(counts, key=lambda day: (-counts[day], day))
    return selected, frozenset(active[selected]), counts[selected]


def load_service_day(path, service_date=None):
    """Load the busiest or explicit service date from a GTFS ZIP or directory."""
    if isinstance(service_date, str):
        try:
            service_date = date.fromisoformat(service_date)
        except ValueError as exc:
            raise ValueError('service_date must be a date or an ISO date string.') from exc
    if service_date is not None and (
        not isinstance(service_date, date) or isinstance(service_date, datetime)
    ):
        raise TypeError('service_date must be a date or an ISO date string.')

    path = fspath(path)
    extracted = None
    try:
        source, extracted = _open_source(path)
        raw = _SourceFeed(source, config=empty_config())
        selected, services, trip_count = _select_service_day(
            _Feed(raw, config=default_config()), service_date)
        feed = _Feed(raw, view={'trips.txt': {'service_id': services}}, config=default_config())
    except (AttributeError, KeyError, ValueError, TypeError, OSError, BadZipFile) as exc:
        if extracted is not None:
            extracted.cleanup()
        if isinstance(exc, InvalidGTFS):
            raise
        raise InvalidGTFS(f'Could not read GTFS service calendar from {path}: {exc}') from exc
    if extracted is not None:
        finalize(feed, extracted.cleanup)
    return feed, selected, trip_count


def require_scheduled_service(feed):
    if not feed.frequencies.empty:
        raise InvalidGTFS(
            'Active trips use frequencies.txt. Peartree requires explicit scheduled trips.'
        )
    for table, columns in {
        'routes': {'route_id', 'route_type'},
        'stop_times': {'trip_id', 'stop_id', 'stop_sequence', 'arrival_time', 'departure_time'},
        'stops': {'stop_id', 'stop_lat', 'stop_lon'},
    }.items():
        try:
            frame = getattr(feed, table)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise InvalidGTFS(f'Could not load {table}.txt: {exc}') from exc
        if frame.empty or not columns <= set(frame):
            raise InvalidGTFS(f'GTFS requires usable {table}.txt with {", ".join(sorted(columns))}.')

    coordinates = feed.stops.set_index('stop_id')[['stop_lat', 'stop_lon']]
    referenced = feed.stop_times.stop_id.unique()
    if coordinates.index.has_duplicates or not set(referenced) <= set(coordinates.index):
        raise InvalidGTFS('stops.txt must contain a unique row for every scheduled stop_id.')
    points = coordinates.loc[referenced].to_numpy(dtype=float)
    if not np.isfinite(points).all() or (np.abs(points) > [90, 180]).any():
        raise InvalidGTFS('stops.txt has missing or out-of-range stop coordinates.')
