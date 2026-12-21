"""Optional WGS84 route geometry kept separately from graph travel costs."""

import re
from warnings import warn

import numpy as np
import pandas as pd
from shapely.geometry import LineString
from shapely.ops import substring

from .summarizer import _trim_stop_times_by_timeframe


def _ordered_shape_slice(coords, stops):
    """Locate stop positions in increasing order along a shape, including loops."""
    vectors = np.diff(coords, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    measured = np.r_[0, np.cumsum(lengths)]
    if not lengths.any():
        return None
    length2 = lengths ** 2
    position = 0.0
    measures = []
    for stop in stops:
        points = stop - coords[:-1]
        fractions = np.divide((points * vectors).sum(axis=1), length2,
                              out=np.zeros_like(length2), where=length2 != 0)
        low = np.divide(position - measured[:-1], lengths,
                        out=np.zeros_like(lengths), where=lengths != 0)
        fractions = np.clip(fractions, np.clip(low, 0, 1), 1)
        projected = coords[:-1] + fractions[:, None] * vectors
        distances = np.linalg.norm(projected - stop, axis=1)
        distances[(measured[1:] < position) | (lengths == 0)] = np.inf
        closest = int(np.argmin(distances))
        if not np.isfinite(distances[closest]) or distances[closest] > 0.005:
            return None
        position = max(position, measured[closest] + fractions[closest] * lengths[closest])
        measures.append(position)
    if measures[-1] <= measures[0]:
        return None
    return substring(LineString(coords), measures[0], measures[-1])


def route_patterns(feed, name, start, end):
    """Build route/direction/stop-pattern records without changing graph edges."""
    times = _trim_stop_times_by_timeframe(feed.stop_times, start, end)
    times = times.sort_values(['trip_id', 'stop_sequence'], kind='stable')
    known_trips = feed.trips.set_index('trip_id')
    route_ids = feed.routes.set_index('route_id')
    stops = feed.stops.set_index('stop_id')
    shapes = {}
    if 'shape_id' in known_trips and known_trips.shape_id.notna().any():
        try:
            table = feed.shapes
        except (ValueError, TypeError) as exc:
            warn(f'Could not read shapes.txt. Using stop-to-stop geometry: {exc}', stacklevel=2)
            table = pd.DataFrame()
        required = {'shape_id', 'shape_pt_lon', 'shape_pt_lat', 'shape_pt_sequence'}
        if not table.empty and required <= set(table):
            for shape_id, points in table.sort_values('shape_pt_sequence').groupby('shape_id'):
                coords = points[['shape_pt_lon', 'shape_pt_lat']].to_numpy(dtype=float)
                if (len(coords) >= 2 and np.isfinite(coords).all()
                        and (np.abs(coords) <= [180, 90]).all()
                        and points.shape_pt_sequence.notna().all()
                        and not points.shape_pt_sequence.duplicated().any()):
                    shapes[shape_id] = coords

    records = {}
    for trip_id, trip_times in times.groupby('trip_id', sort=False):
        trip = known_trips.loc[trip_id]
        stop_ids = tuple(trip_times.stop_id)
        if len(stop_ids) < 2 or trip.route_id not in route_ids.index:
            continue
        direction = trip.get('direction_id')
        direction = int(direction) if pd.notna(direction) and direction in (0, 1) else None
        shape_id = trip.get('shape_id')
        shape_id = shape_id if isinstance(shape_id, str) else None
        key = (trip.route_id, direction, stop_ids, shape_id)
        if key in records:
            continue
        coords = stops.loc[list(stop_ids), ['stop_lon', 'stop_lat']].to_numpy(dtype=float)
        geometry = _ordered_shape_slice(shapes[shape_id], coords) if shape_id in shapes else None
        fallback = geometry is None
        color = route_ids.loc[trip.route_id].get('route_color')
        if isinstance(color, str) and re.fullmatch(r'[0-9a-fA-F]{6}', color):
            color = '#' + color
        else:
            color = None
        records[key] = {
            'feed': name,
            'route_id': trip.route_id,
            'direction_id': direction,
            'stop_ids': stop_ids,
            'shape_id': shape_id,
            'color': color,
            'geometry': LineString(coords) if fallback else geometry,
            'fallback': fallback,
        }
    return tuple(records.values())
