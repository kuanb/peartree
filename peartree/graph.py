from typing import Any, Dict, List, Tuple, Union

import networkx as nx
import numpy as np
import pandas as pd
import partridge as ptg
from pyproj import CRS, Transformer
from shapely import STRtree, box, points

from .settings import WGS84
from .summarizer import (generate_edge_and_wait_values,
                         generate_summary_edge_costs,
                         generate_summary_wait_times,
                         get_modes_at_stops)
from .synthetic import SyntheticTransitNetwork
from .toolkit import generate_graph_node_dataframe, great_circle_vec


class InsufficientSummaryResults(Exception):
    pass


def generate_empty_md_graph(name: str, init_crs=None):
    """
    Generates an empty multi-directed graph.

    Parameters
    ———————
    name : str
        The name of the graph
    init_crs : dict
        The coordinate reference system to be assigned to the graph. Example \
        CRS would be `{'init': 'epsg:4326'}`

    Returns
    ——
    G : nx.MultiDiGraph
        The muti-directed graph
    """
    if init_crs is None:
        init_crs = f'EPSG:{WGS84}'
    return nx.MultiDiGraph(name=name, crs=init_crs)


def nameify_stop_id(name, sid):
    name = str(name)
    sid = str(sid)
    return '{}_{}'.format(name, sid)


def generate_summary_graph_elements(
        feed: ptg.gtfs.Feed,
        target_time_start: float,
        target_time_end: float,
        fallback_stop_cost: float,
        interpolate_times: bool,
        stop_cost_method: Any,
        use_multiprocessing: bool,
        *,
        include_trip_counts: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Takes in a feed with a series of settings and produces two results: \
    a table of edge costs and a table of stop (or nodes).

    Output tables represent the two primary components of a network graph: \
    the graph nodes and vertices. This method wraps the primary edge and wait \
    times generator with a few additional validation checks and summary steps.

    Parameters
    ———————
    Feed : ptg.gtfs.Feed
        A partridge feed object, holding related schedule information as pandas
        DataFrames for the busiest day in the available schedule.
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
    fallback_stop_cost : float
        This is measured in seconds. So, if the value is 600, it will equate \
        to a 10 minute fallback cost. The fallback stop cost is used if \
        peartree is unable to determine a time between arrivals for a \
        specific route. This can happen when there is only one arrival in \
        the considered time frame. In such situations, the fallback value \
        is used in lieu of a calculated standard wait time for that stop node.
    interpolate_times : bool
        Flag to check if there are intermediary stop in the GTFS feed that do \
        not have specific schedule data associated with them and to impute \
        the approximate arrival and departure times at each of these stops.
    stop_cost_method : Any
        A method is passed in here that handles an arrival time numpy array
        and, from that array, calcualtes a representative average wait time
        value, in seconds, for that stop.
    use_multiprocessing : bool
        This is a flag to tell the peartree model whether to attempt to \
        parallelize the computing of route-stop average wait times. It can \
        be helpful in speeding up evaluation of larger GTFS feeds.
    include_trip_counts : bool
        Include a count of distinct scheduled trips for each directed edge.


    Returns
    ——
    summary_edge_costs : pd.DataFrame
        The edge DataFrame holds the from and to node (stop) ids, as well \
        as the cost calculated for traversing that edge.
    wait_times_by_stop : pd.DataFrame
        The node, or stops, DataFrame, holds the the stop id and the average \
        boarding cost for that node (calculated based on the distribution of \
        arrival times) within the evaluation time range for the target subset \
        of the feed schedule.
    """

    (all_edge_costs,
     all_wait_times) = generate_edge_and_wait_values(
        feed,
        target_time_start,
        target_time_end,
        interpolate_times,
        stop_cost_method,
        use_multiprocessing,
        include_trip_counts=include_trip_counts)

    # Same sanity checks on the output before we continue
    _verify_outputs(all_edge_costs, all_wait_times)

    summary_edge_costs = generate_summary_edge_costs(
        all_edge_costs, include_trip_counts=include_trip_counts)
    wait_times_by_stop = generate_summary_wait_times(all_wait_times,
                                                     fallback_stop_cost)

    return (summary_edge_costs, wait_times_by_stop)


def generate_cross_feed_edges(G: nx.MultiDiGraph,
                              name: str,
                              stops_df: pd.DataFrame,
                              exempt_nodes: List[str],
                              connection_threshold: float) -> pd.DataFrame:
    """
    Generates a DataFrame containing a list of new node-pairs that should \
    have walk connection edges added between them, determined based on a \
    distance (proximity) threshold.

    Parameters
    ———————
    G : nx.MultiDiGraph
        The muti-directed graph
    name : str
        The name (based on the graph) to be used in creating unique ids
    stops_df : pd.DataFrame
        Dataframe holding all stops and associated stops columns from the \
        graph feed object
    exempt_nodes : List[str]
        An iterable of string objects representing the ids of nodes that \
        should not have connector edges created to or from them
    connection_threshold : float
        The distance (in meters) used to determine if a connector edge should \
        be created between two nodes

    Returns
    ——
    connector_edges_df : pd.DataFrame
        Dataframe holding all edges between existing nodes that were added, \
        with the attributes: from stop id, to stop id, and distance (in meters)
    """
    columns = ['stop_id', 'to_node', 'distance']
    if G.number_of_nodes() == 0 or not connection_threshold:
        return pd.DataFrame(columns=columns)

    nodes = generate_graph_node_dataframe(G)
    nodes = nodes[~nodes.index.isin(exempt_nodes)]
    projection = Transformer.from_crs(G.graph.get('crs', WGS84), WGS84, always_xy=True)
    longitude, latitude = projection.transform(nodes.x.to_numpy(), nodes.y.to_numpy())
    candidate_x, candidate_y = _unit_circle_xy(longitude, latitude)
    index = STRtree(points(candidate_x, candidate_y))
    radius = 2 * np.sin(min(connection_threshold / 6371009.0, np.pi) / 2) + 1e-14
    rows = []
    for stop in stops_df.itertuples(index=False):
        sid = str(stop.stop_id)
        full_id = nameify_stop_id(name, sid)
        x, y = _unit_circle_xy(stop.stop_lon, stop.stop_lat)
        candidates = np.sort(index.query(box(x - radius, y - radius, x + radius, y + radius)))
        distances = great_circle_vec(stop.stop_lat, stop.stop_lon,
                                     latitude[candidates], longitude[candidates])
        for pos, distance in zip(candidates, distances):
            to_node = nodes.index[pos]
            if to_node != full_id and distance < connection_threshold:
                rows.append((sid, to_node, float(distance)))
    return pd.DataFrame(rows, columns=columns)


def _unit_circle_xy(longitude, latitude):
    """Project unit-sphere coordinates for a conservative 2D candidate query."""
    longitude, latitude = np.deg2rad(longitude), np.deg2rad(latitude)
    scale = np.cos(latitude)
    return scale * np.cos(longitude), scale * np.sin(longitude)


def _validate_walk_options(threshold, speed):
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError('connection_threshold must be finite and nonnegative.')
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError('walk_speed_kmph must be finite and positive.')


def _verify_outputs(all_edge_costs: pd.DataFrame,
                    all_wait_times: pd.DataFrame) -> None:
    # Handle if there are no valid edges returned (or wait times)
    if all_edge_costs is None or len(all_edge_costs) == 0:
        raise InsufficientSummaryResults('The target time frame returned no '
                                         'valid edge costs from feed object.')
    if all_wait_times is None or len(all_wait_times) == 0:
        raise InsufficientSummaryResults('The target time frame returned no '
                                         'valid wait times from feed object.')


def _add_modes_to_wait_times(
        feed: ptg.gtfs.Feed,
        wait_times_by_stop: pd.DataFrame):
    # Note: wait_times_by_stop dataframe has 2 columns when passed in:
    #           stop_id, avg_cost
    #       stops_modes_lookup will have 2 columns:
    #           stop_id, modes
    stops_modes_lookup = get_modes_at_stops(feed)

    # Merge the two onto one dataframe with a total of 3 columns:
    #       stop_id, avg_cost, modes
    return pd.merge(
        wait_times_by_stop,
        stops_modes_lookup,
        on='stop_id',
        how='left')


def _merge_stop_waits_and_attributes(wait_times_by_stop: pd.DataFrame,
                                     feed_stops: pd.DataFrame) -> pd.DataFrame:
    wt_sub = wait_times_by_stop[['avg_cost', 'modes', 'stop_id']]
    fs_sub = feed_stops[['stop_lat', 'stop_lon', 'stop_id']]
    mdf = pd.merge(wt_sub, fs_sub, on='stop_id', how='left')
    return mdf


def _add_cross_feed_edges(G: nx.MultiDiGraph,
                          sid_lookup: Dict[str, str],
                          cross_feed_edges: pd.DataFrame,
                          walk_speed_kmph: float) -> nx.MultiDiGraph:
    for row in cross_feed_edges.itertuples(index=False):
        source, target = sid_lookup[row.stop_id], row.to_node
        if source not in G or target not in G:
            raise ValueError('Walk connector references a missing graph node.')
        if source == target:
            continue
        seconds = row.distance * 3.6 / walk_speed_kmph
        for u, v in ((source, target), (target, source)):
            existing = G.get_edge_data(u, v, default={}).values()
            if not any(edge.get('transfer') for edge in existing):
                G.add_edge(u, v, length=seconds, mode='walk', transfer=True)


def _add_nodes_and_edges(G: nx.MultiDiGraph,
                         name: str,
                         stops_df: pd.DataFrame,
                         summary_edge_costs: pd.DataFrame,
                         bidirectional: bool=False) -> Dict[str, str]:
    sid_lookup = {str(sid): nameify_stop_id(name, sid) for sid in stops_df.stop_id}
    if any(node in G for node in sid_lookup.values()):
        raise ValueError(f'Feed name {name!r} would overwrite an existing stop ID.')
    edge_rows = list(summary_edge_costs.itertuples(index=False))
    for row in edge_rows:
        if str(row.from_stop_id) not in sid_lookup or str(row.to_stop_id) not in sid_lookup:
            raise ValueError('Transit edge references a stop absent from the feed nodes.')
    g_crs = CRS.from_user_input(G.graph.get('crs', WGS84))
    projection = Transformer.from_crs(WGS84, g_crs, always_xy=True)
    xs, ys = projection.transform(stops_df.stop_lon.to_numpy(), stops_df.stop_lat.to_numpy())
    for row, x, y in zip(stops_df.itertuples(index=False), xs, ys):
        sid = str(row.stop_id)
        G.add_node(sid_lookup[sid], boarding_cost=float(row.avg_cost), modes=row.modes,
                   x=float(x), y=float(y), feed=name, stop_id=sid)
    has_trip_counts = 'trip_count' in summary_edge_costs
    for row in edge_rows:
        source, target = sid_lookup[str(row.from_stop_id)], sid_lookup[str(row.to_stop_id)]
        attributes = {'length': float(row.edge_cost), 'mode': 'transit'}
        if has_trip_counts:
            attributes['trip_count'] = int(row.trip_count)
        G.add_edge(source, target, **attributes)
        if bidirectional and source != target:
            G.add_edge(target, source, **attributes)
    return sid_lookup


def populate_graph(G: nx.MultiDiGraph,
                   name: str,
                   feed: ptg.gtfs.Feed,
                   wait_times_by_stop: pd.DataFrame,
                   summary_edge_costs: pd.DataFrame,
                   connection_threshold: Union[int, float],
                   walk_speed_kmph: float=4.5,
                   impute_walk_transfers: bool=True) -> nx.MultiDiGraph:
    """
    Takes an existing network graph object and adds all new nodes, transit \
    edges, and connector edges between existing and new nodes (stop ids).

    Parameters
    ———————
    G : nx.MultiDiGraph
        The muti-directed graph
    name : str
        The name (based on the graph) to be used in creating unique ids
    Feed : ptg.gtfs.Feed
        A partridge feed object, holding related schedule information as pandas
        DataFrames for the busiest day in the available schedule
    wait_times_by_stop : pd.DataFrame
        A DataFrame of nodes to be added with their associated boarding costs
    summary_edge_costs : pd.DataFrame
        A DataFrame of edge costs between node-pairs and the related costs \
        a mode type for each of them
    connection_threshold : Union[int, float]
        The distance (in meters) used to determine if a connector edge should \
        be created between two nodes
    walk_speed_kmph : float
        The distance (in meters) used to determine if a connector edge should \
        be created between two nodes
    impute_walk_transfers : bool
        Flag indicating whether or not to utilize the connection threshold \
        value to determine what new transfer edges could be added

    Returns
    ——
    G : nx.MultiDiGraph
        The muti-directed graph
    """
    _validate_walk_options(connection_threshold, walk_speed_kmph)
    wait_times_and_modes = _add_modes_to_wait_times(feed, wait_times_by_stop)

    # Generate a merge of the wait time data and the feed stops data that will
    # be used for both the addition of new stop nodes and the addition of
    # cross feed edges later on (that join one feeds stops to the other if
    # they are within the connection threshold).
    stops_df = _merge_stop_waits_and_attributes(
        wait_times_and_modes, feed.stops)

    # Mutates the G network object
    sid_lookup = _add_nodes_and_edges(G, name, stops_df, summary_edge_costs)

    # Default to exempt new edges created, unless imputing internal
    # walk transfers is requested as well
    exempt_nodes = sid_lookup.values()
    if impute_walk_transfers:
        # In which case, we do not have any exempt nodes
        exempt_nodes = []
    cross_feed_edges = generate_cross_feed_edges(G, name, stops_df,
                                                 exempt_nodes,
                                                 float(connection_threshold))

    # Mutates the G network object
    _add_cross_feed_edges(G, sid_lookup, cross_feed_edges, walk_speed_kmph)

    return G


def make_synthetic_system_network(
        G: nx.MultiDiGraph,
        name: str,
        synthetic_network: SyntheticTransitNetwork,
        connection_threshold: Union[int, float],
        walk_speed_kmph: float=4.5,
        impute_walk_transfers: bool=True) -> nx.MultiDiGraph:
    """
    Consume and validate an input TransitJSON for conversion to network \
    graph components. Add the resulting new network components to the \
    existing network graph provided as a positional argument.

    Parameters
    ———————
    G : nx.MultiDiGraph
        The muti-directed graph
    name : str
        The name (based on the graph) to be used in creating unique ids
    synthetic_network : SyntheticTransitNetwork
        An instantiated SyntheticTransitNetwork object containing all \
        features as individually instantiated and validated \
        SyntheticTransitLine objects
    connection_threshold : Union[int, float]
        The distance (in meters) used to determine if a connector edge should \
        be created between two nodes
    walk_speed_kmph : float
        The distance (in meters) used to determine if a connector edge should \
        be created between two nodes
    impute_walk_transfers : bool
        Flag indicating whether or not to utilize the connection threshold \
        value to determine what new transfer edges could be added

    Returns
    ——
    G : nx.MultiDiGraph
        The muti-directed graph
    """
    # Same as populate_graph, we use this dict to monitor the stop ids
    # that are created
    _validate_walk_options(connection_threshold, walk_speed_kmph)
    sid_lookup = {}
    node_frames = []

    # Now, iterate through each line, extracting a single SyntheticTransitLine
    for line in synthetic_network.lines:
        nodes = line.nodes
        edges = line.edges

        # Mutates the G network object
        sid_lookup_sub = _add_nodes_and_edges(
            G, name, nodes, edges, line.bidirectional)

        sid_lookup.update(sid_lookup_sub)
        node_frames.append(nodes)

    if not node_frames:
        return G
    all_nodes = pd.concat(node_frames, ignore_index=True)

    # Default to exempt new edges created, unless imputing internal
    # walk transfers is requested as well
    exempt_nodes = sid_lookup.values()
    if impute_walk_transfers:
        # In which case, we do not have any exempt nodes
        exempt_nodes = []
    cross_feed_edges = generate_cross_feed_edges(G, name, all_nodes,
                                                 exempt_nodes,
                                                 connection_threshold)
    # Mutates the G network object
    _add_cross_feed_edges(G, sid_lookup, cross_feed_edges, walk_speed_kmph)

    return G
