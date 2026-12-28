"""Trip and stop observation helpers retained at their historical import path."""

from warnings import warn

import numpy as np
import pandas as pd


class NonUniqueSequenceSet(ValueError):
    """A trip has a missing or duplicate stop sequence."""


class InvalidTravelTimeWarning(UserWarning):
    """One or more GTFS stop pairs had decreasing travel times."""


def order_stop_times(stop_times):
    ordered = stop_times.sort_values(['trip_id', 'stop_sequence'], kind='stable')
    invalid = ordered.stop_sequence.isna() | ordered.duplicated(['trip_id', 'stop_sequence'])
    if invalid.any():
        trip = ordered.loc[invalid, 'trip_id'].iloc[0]
        raise NonUniqueSequenceSet(f'Missing or duplicate stop_sequence for trip {trip!r}.')
    return ordered


def apply_interpolation(orig_array):
    values = np.asarray(orig_array, dtype=float).copy()
    anchors = np.flatnonzero(np.isfinite(values))
    if anchors.size >= 2:
        interior = np.arange(anchors[0], anchors[-1] + 1)
        values[interior] = np.interp(interior, anchors, values[anchors])
    return values


def interpolate_stop_events(trip):
    arrival = trip.arrival_time.fillna(trip.departure_time).to_numpy(dtype=float, copy=True)
    departure = trip.departure_time.fillna(trip.arrival_time).to_numpy(dtype=float, copy=True)
    anchors = np.flatnonzero(np.isfinite(arrival) & np.isfinite(departure))
    for before, after in zip(anchors, anchors[1:]):
        if after - before > 1 and departure[before] <= arrival[after]:
            interpolated = np.linspace(departure[before], arrival[after], after - before + 1)[1:-1]
            arrival[before + 1:after] = interpolated
            departure[before + 1:after] = interpolated
    return trip.assign(arrival_time=arrival, departure_time=departure)


class TripTimesInterpolator:
    def __init__(self, stop_times_original_df):
        self.stop_times = order_stop_times(stop_times_original_df).set_index('trip_id', drop=False)

    def generate_infilled_times(self, trip_id):
        trip = self.stop_times.loc[[trip_id]].reset_index(drop=True)
        return interpolate_stop_events(trip)


def _default_wait(start, end, departures):
    departures = np.unique(np.asarray(departures, dtype=float))
    departures = departures[(departures >= start) & (departures < end)]
    if departures.size < 2:
        return np.nan
    gaps = np.diff(np.r_[start, departures, end])
    return np.dot(gaps, gaps) / (2 * (end - start))


def wait_observations(start, end, trip_stops, stop_cost_method):
    """One estimated wait per route, stop and direction."""
    keys = ['route_id', 'stop_id', 'direction_id']
    time_col = 'departure_time' if 'departure_time' in trip_stops else 'arrival_time'
    times = trip_stops[time_col]
    boardable = times.ge(start) & times.lt(end)
    if 'pickup_type' in trip_stops:
        boardable &= trip_stops.pickup_type.fillna(0).eq(0)
    events = trip_stops[boardable].copy()
    events[time_col] = events[time_col].astype(float)
    if 'direction_id' not in events:
        events['direction_id'] = -1
    else:
        events['direction_id'] = events.direction_id.where(events.direction_id.isin([0, 1]), -1)
    if stop_cost_method is _default_wait:
        events = events.drop_duplicates(keys + [time_col]).sort_values(time_col)
        groups = events.groupby(keys, sort=False)[time_col]
        gaps = groups.diff().fillna(events[time_col] - start)
        sums = events.assign(squared_gap=gaps ** 2).groupby(keys, sort=False).squared_gap.sum()
        waits = ((sums + (end - groups.max()) ** 2) / (2 * (end - start))).where(groups.size() >= 2)
    else:
        waits = events.groupby(keys, sort=False)[time_col].agg(
            lambda values: stop_cost_method(start, end, np.sort(values.to_numpy(dtype=float))))
    index = pd.MultiIndex.from_frame(trip_stops[['route_id', 'stop_id']].drop_duplicates())
    return (waits.unstack('direction_id').reindex(index=index, columns=[0, 1, -1])
            .rename(columns={0: 'wait_dir_0', 1: 'wait_dir_1', -1: 'wait_unknown'})
            .reset_index())


def generate_wait_times(start, end, trip_stops, stop_cost_method):
    result = wait_observations(start, end, trip_stops.assign(route_id=''), stop_cost_method)
    result = result.set_index('stop_id')
    return {direction: {stop: value if pd.notna(value) else np.nan
                        for stop, value in result[column].items()}
            for direction, column in [(0, 'wait_dir_0'), (1, 'wait_dir_1'), (None, 'wait_unknown')]}


def observed_edges(ordered, start, end, *, include_trip_ids=False):
    grouped = ordered.groupby('trip_id', sort=False)
    next_stop = grouped.stop_id.shift(-1)
    next_arrival = grouped.arrival_time.shift(-1)
    departure = ordered.departure_time
    duration = next_arrival - departure
    valid = np.isfinite(duration)
    invalid_count = (valid & duration.lt(0)).sum()
    if invalid_count:
        warn(f'Skipped {invalid_count} GTFS stop pairs with negative travel times.',
             InvalidTravelTimeWarning, stacklevel=2)
    overlaps = departure.lt(end) & (next_arrival.gt(start) | duration.eq(0) & next_arrival.eq(start))
    use = valid & duration.ge(0) & overlaps
    columns = {
        'edge_cost': duration[use],
        'from_stop_id': ordered.loc[use, 'stop_id'],
        'to_stop_id': next_stop[use],
    }
    if include_trip_ids:
        columns['trip_id'] = ordered.loc[use, 'trip_id']
    return pd.DataFrame(columns).reset_index(drop=True)


def generate_all_observed_edge_costs(trip_stops, start=-np.inf, end=np.inf):
    """Return one observation per adjacent stop pair that overlaps the window."""
    return observed_edges(order_stop_times(trip_stops), start, end)
