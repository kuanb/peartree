import numpy as np
import pandas as pd
import partridge as ptg
from typing import Any, Tuple
from warnings import warn

from peartree.parallel import (
    interpolate_stop_events,
    observed_edges,
    order_stop_times,
    wait_observations,
)



def summarize_edge_costs(
        df: pd.DataFrame,
        unique_edge_operator=lambda x: x.mean()) -> pd.DataFrame:
    """
    Used as a function applied to a grouping operation, pulls out the mean \
    edge cost for each unique edge pair (from node and to node)

    Parameters
    ----------
    df : pd.DataFrame
        A DataFrame representing all edges associated with one from node
    unique_edge_operator : method
        An operation on a numpy array of edge costs to compute the edge \
        impedance given an array of edge impedances associated with a \
        specific graph segment. Default is to calculate the mean value, \
        but a min or max could alternatively be designated, so as to \
        optimistically (or pessimistically) compute impedance.

    Returns
    -------
    df_cleaned : pd.DataFrame
        All unique to-from node pairs gruoped with their average impedance
        assigned to the grouping.
    """
    from_stop_id = df.from_stop_id.values[0]
    results_mtx = []
    for to_stop_id in df.to_stop_id.unique():
        to_mask = (df.to_stop_id == to_stop_id)

        # TODO: Thread through control over the application of this lambda
        #       operator out from the nested summarize_edge_costs method
        avg_cost = unique_edge_operator(df[to_mask].edge_cost)

        # Add each row-array to the reference matrix, which...
        results_mtx.append([avg_cost,
                            from_stop_id,
                            to_stop_id])

    # ...will be converted into a DataFrame upon being returned
    return pd.DataFrame(results_mtx, columns=df.columns)


def generate_summary_edge_costs(
        all_edge_costs: pd.DataFrame, *, include_trip_counts: bool = False) -> pd.DataFrame:
    """
    Given a dataframe of edges costs, get the average for each \
    from node - to node pair

    Parameters
    ----------
    all_edge_costs : pd.DataFrame
        A DataFrame of node pairs with associated impedance values
    include_trip_counts : bool
        Count distinct trip IDs per directed pair. Requires a trip_id column.

    Returns
    -------
    summary_edge_costs : pd.DataFrame
        Edge costs grouped by from-to node pairs.
    """
    grouped = all_edge_costs.groupby(['from_stop_id', 'to_stop_id'], as_index=False)
    columns = ['edge_cost', 'from_stop_id', 'to_stop_id']
    if include_trip_counts:
        summary = grouped.agg(edge_cost=('edge_cost', 'mean'), trip_count=('trip_id', 'nunique'))
        return summary[columns + ['trip_count']]
    return grouped.edge_cost.mean()[columns]


def summarize_waits_at_one_stop(stop_df: pd.DataFrame) -> float:
    """
    Calculates average wait time at this stop, given all observed

    Parameters
    ----------
    stop_df : pd.DataFrame
        A DataFrame wait times in both directions (0 and 1) for a specific \
        stop id

    Returns
    -------
    calculated_boarding_cost : pd.DataFrame
        Returns the estimated cost in tie to wait for and board a service \
        vehicle at this stop, given all determined wait times
    """
    # TODO: Simply dividiing by two may not be appropriate - it is
    #       good for estimation purposes, but I could introduce
    #       more sophisticated wait time calculations here
    divide_by = (len(stop_df) * 2)
    dir_0_sum = stop_df.wait_dir_0.sum()
    dir_1_sum = stop_df.wait_dir_1.sum()

    # A weighted average is performed, which could inaccurately
    # portray a wait time at a given stop if one direction has
    # significantly higher frequence than another
    calculated = ((dir_0_sum + dir_1_sum) / divide_by)

    return calculated


def generate_summary_wait_times(
        df: pd.DataFrame,
        fallback_stop_cost: float) -> pd.DataFrame:
    """
    Calculates average wait time at this stop, given all observed

    Parameters
    ----------
    df : pd.DataFrame
        A DataFrame wait times in both directions (0 and 1) for a specific \
        stop id
    fallback_stop_cost : float
        A fallback wait time (in seconds) if there is not enough information \
        (e.g. discrete arrival times scheduled) to calcualte a headway for a \
        specific transit stop

    Returns
    -------
    summary_wait_times : pd.DataFrame
        Returns a DataFrame of the estimated wait time (boarding cost) for \
        each stop given the wait times associated with that stop in the \
        schedule timeframe
    """
    columns = [col for col in ('wait_dir_0', 'wait_dir_1', 'wait_unknown') if col in df]
    values = df[columns].astype(float)
    valid = values.where(np.isfinite(values) & values.ge(0))
    # Average directions for each route, then average the routes that have a
    # usable wait. A stop with no usable route gets the configured fallback.
    route_waits = valid.mean(axis=1)
    waits = route_waits.groupby(df.stop_id).mean().fillna(fallback_stop_cost)
    return waits.rename('avg_cost').reset_index()


def _linearly_interpolate_infill_times(stop_times):
    missing = stop_times[['arrival_time', 'departure_time']].isna().any(axis=1)
    if not missing.any():
        return stop_times
    incomplete = stop_times.trip_id.isin(stop_times.loc[missing, 'trip_id'])
    repaired = [
        interpolate_stop_events(trip)
        for _, trip in stop_times[incomplete].groupby('trip_id', sort=False)
    ]
    return pd.concat([stop_times[~incomplete], *repaired]).sort_index()


def _generate_route_processing_results(
        stop_times, trips, start, end, stop_cost_method, *, include_trip_counts=False):
    columns = ['trip_id', 'route_id']
    if 'direction_id' in trips:
        columns.append('direction_id')
    # The left merge preserves the pre-sorted order within each trip.
    joined = stop_times.merge(trips[columns], on='trip_id', validate='many_to_one')
    edges = observed_edges(joined, start, end, include_trip_ids=include_trip_counts)
    waits = wait_observations(start, end, joined, stop_cost_method)
    return edges, waits.drop(columns='route_id')


def _trim_stop_times_by_timeframe(
        init_stop_times_orig: pd.DataFrame,
        target_time_start: int,
        target_time_end: int) -> pd.DataFrame:
    # Keep whole candidate trips, including trips whose timed anchors
    # straddle the window and whose intermediate events need interpolation.
    groups = init_stop_times_orig.groupby('trip_id', sort=False)
    first = groups[['arrival_time', 'departure_time']].min().min(axis=1)
    last = groups[['arrival_time', 'departure_time']].max().max(axis=1)
    trips = first.index[first.lt(target_time_end) & last.ge(target_time_start)]
    return init_stop_times_orig[init_stop_times_orig.trip_id.isin(trips)]


def generate_edge_and_wait_values(
        feed: ptg.gtfs.Feed,
        target_time_start: int,
        target_time_end: int,
        interpolate_times: bool,
        stop_cost_method: Any,
        use_multiprocessing: bool,
        *,
        include_trip_counts: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generates 2 DataFrames, one of the stops with their associated boarding \
    cost information and one for the edges with their associated impedance \
    (time it takes to travel along that transit line segment between two \
    stops).

    Parameters
    ----------
    feed : ptg.gtfs.Feed
        A partridge feed object, holding related schedule information as \
        pandas DataFrames for the busiest day in the available schedule.
    target_time_start : float
        Start time in hours (on a 24-hour range). This will be used to \
        determine what part of the available selected schedule to subselect. \
        For example, you could set 7.5, which would be read as 7.5 hours past \
        midnight and converted into seconds.
    target_time_end : float
        End time in hours (on a 24-hour range). This will be used to \
        determine what part of the available selected schedule to subselect. \
        For example, you could set 13.5, which would be read as 17.5 hours \
        past midnight and converted into seconds.
    interpolate_times : bool
        Flag to check if there are intermediary stop in the GTFS feed that do \
        not have specific schedule data associated with them and to impute \
        the approximate arrival and departure times at each of these stops.
    stop_cost_method : Any
        A method is passed in here that handles an arrival time numpy array
        and, from that array, calcualtes a representative average wait time
        value, in seconds, for that stop.
    use_multiprocessing : bool
        Deprecated compatibility argument. Graph costing runs serially.
    include_trip_counts : bool
        Retain the trip ID on each observed edge for distinct trip counting.

    Returns
    -------
    all_edge_costs : pd.DataFrame
        A DataFrame of node pairs with associated impedance values
    all_wait_times : pd.DataFrame
        A DataFrame of the estimated cost in tie to wait for and board a \
        service vehicle at this stop, given all determined wait times
    """
    if use_multiprocessing:
        warn('use_multiprocessing is deprecated. Peartree 1.0 uses grouped serial processing.',
             DeprecationWarning, stacklevel=2)
    candidates = _trim_stop_times_by_timeframe(feed.stop_times, target_time_start, target_time_end)
    stop_times = order_stop_times(candidates).reset_index(drop=True)
    if interpolate_times:
        stop_times = _linearly_interpolate_infill_times(stop_times)
    trips = feed.trips[feed.trips.route_id.isin(feed.routes.route_id)]
    all_edge_costs, all_wait_times = _generate_route_processing_results(
        stop_times, trips, target_time_start, target_time_end, stop_cost_method,
        include_trip_counts=include_trip_counts)
    endpoints = set(all_edge_costs.from_stop_id) | set(all_edge_costs.to_stop_id)
    timestamps = stop_times.departure_time
    window_stops = stop_times.loc[timestamps.ge(target_time_start) &
                                  timestamps.lt(target_time_end), 'stop_id']
    present = all_wait_times.stop_id.isin(endpoints.union(window_stops))
    return all_edge_costs, all_wait_times[present]


def get_modes_at_stops(feed: ptg.gtfs.Feed):
    route_subset = feed.routes[['route_id', 'route_type']]
    trips_subset = feed.trips[['trip_id', 'route_id']]
    route_trips = pd.merge(route_subset, trips_subset, on='route_id')

    stop_times_subset = feed.stop_times[['trip_id', 'stop_id']]
    route_trips_stimes = pd.merge(route_trips, stop_times_subset, on='trip_id')
    rts_sub = route_trips_stimes[['stop_id', 'route_type']]
    grouped = rts_sub.groupby('stop_id')

    as_series = grouped['route_type'].agg(lambda values: sorted(set(values.astype(str))))
    as_df = as_series.to_frame().reset_index()
    as_df.columns = ['stop_id', 'modes']
    return as_df
