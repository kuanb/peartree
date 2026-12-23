"""Adapter for the optional Rust timetable extension."""

from importlib import import_module
from warnings import warn


def native_timetable_class(backend):
    if backend == 'python':
        return None
    if backend not in ('auto', 'rust'):
        raise ValueError("backend must be 'python', 'rust' or 'auto'.")

    try:
        constructor = getattr(import_module('_peartree_native'), 'NativeTimetable', None)
        if not callable(constructor):
            raise ImportError('The installed peartree-native wheel lacks the timetable backend.')
        return constructor
    except ImportError as exc:
        if backend == 'rust':
            raise ImportError(
                'The Rust routing backend requires a compatible peartree-native wheel.'
            ) from exc
        if not isinstance(exc, ModuleNotFoundError) or exc.name != '_peartree_native':
            warn(f'Could not load peartree-native. Using Python routing: {exc}', stacklevel=3)
        return None


def encode_timetable(timetable, constructor):
    """Copy stop codes, times and restrictions into the reusable Rust index."""
    return constructor(len(timetable.stop_ids), [
        (pattern.stops, [
            (trip.arrivals, trip.departures,
             bytes(int(pickup) | (int(drop_off) << 1)
                   for pickup, drop_off in zip(trip.pickup, trip.drop_off)))
            for trip in pattern.trips
        ])
        for pattern in timetable.patterns
    ])
