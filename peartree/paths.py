from typing import Any, Dict

import networkx as nx
import numpy as np
import partridge as ptg

from .feed import InvalidGTFS as InvalidGTFS
from .feed import load_service_day, require_scheduled_service
from .geometry import route_patterns
from .graph import (generate_empty_md_graph, generate_summary_graph_elements,
                    make_synthetic_system_network, populate_graph)
from .parallel import _default_wait as _calculate_means_default
from .synthetic import SyntheticTransitNetwork
from .toolkit import generate_random_name
from .utilities import generate_nodes_gdf_from_graph, log

FALLBACK_STOP_COST_DEFAULT = (30 * 60)  # 30 minutes, converted to seconds


class InvalidTimeBracket(Exception):
    pass


def get_representative_feed(file_loc, day_type='busiest', *, service_date=None) -> ptg.gtfs.Feed:
    """Load a Partridge feed filtered to one service date.

    By default, choose the earliest date among those with the most trips.
    Pass a date or ISO date string as ``service_date`` to select a specific
    operating day. Calendar additions and removals apply in both cases.
    The input can be a GTFS ZIP file or a directory of GTFS tables.
    """
    if day_type != 'busiest':
        raise NotImplementedError(f'Unsupported day type: {day_type!r}')
    feed, selected, trip_count = load_service_day(file_loc, service_date)
    log(f'Selected service date {selected} with {trip_count} trips.')
    return feed


def load_feed_as_graph(feed: ptg.gtfs.Feed,
                       start_time: int,
                       end_time: int,
                       name: str=None,
                       existing_graph: nx.MultiDiGraph=None,
                       connection_threshold: float=50.0,
                       walk_speed_kmph: float=4.5,
                       stop_cost_method: Any=_calculate_means_default,
                       fallback_stop_cost: bool=FALLBACK_STOP_COST_DEFAULT,
                       interpolate_times: bool=True,
                       impute_walk_transfers: bool=False,
                       use_multiprocessing: bool=False,
                       *,
                       include_route_geometry: bool=False,
                       include_trip_counts: bool=False):
    """
    Convert a feed object into a NetworkX Graph, or connect to an existing \
    NetworkX graph if one is supplied.

    Parameters
    ----------
    feed : ptg.gtfs.Feed
        A feed object from Partridge holding a representation of the \
        desired schedule ids and their releated scheudule data from an \
        operator GTFS
    start_time : int
        Represented in seconds after midnight; indicates the start time \
        with which to take the subset of the target feed schedule \
        to be used to measure impedance between stops along \
        the route, as well as cost (wait time) to board at each stop
    end_time : int
        Represented in seconds after midnight; indicates the end time \
        with which to take the subset of the target feed schedule \
        to be used to measure impedance between stops along \
        the route, as well as cost (wait time) to board at each stop
    name : str
        Name of the operator, which is used to create a unique ID for each \
        of the stops, routes, etc. in the feed being supplied
    existing_graph : networkx.Graph
        An existing graph containing other operator or schedule data
    connection_threshold : float
        Treshold by which to create a connection with an existing stop \
        in the existing_graph graph, measured in meters
    walk_speed_kmph : float
        Walk speed in km/h, that is used to determine the cost in time when \
        walking between two nodes that get an internal connection created
    stop_cost_method : Any
        A method is passed in here that handles an arrival time numpy array \
        and, from that array, calcualtes a representative average wait time \
        value, in seconds, for that stop.
    fallback_stop_cost: bool
        Cost in seconds to board a line at a stop if no other data is able \
        to be calculated from schedule data for that stop to determine \
        what wait time is. Example of this situation would be when \
        there is only one scheduled stop time found for the stop id.
    interpolate_times : bool
        A boolean flag to indicate whether or not to infill intermediary \
        stops that do not have all intermediary stop arrival times specified \
        in the GTFS schedule.
    impute_walk_transfers : bool
        A flag to indicate whether to add in walk connections between nodes \
        that are close enough, as measured using connection_trheshold
    use_multiprocessing: bool
        Deprecated compatibility argument. Graph costing runs serially.
    include_route_geometry : bool
        Preserve separate WGS84 route patterns for plotting.
    include_trip_counts : bool
        Add a distinct scheduled trip count to each directed transit edge.

    Returns
    -------
    G : nx.MultiDiGraph
        networkx.Graph, the loaded, combined representation of the schedule \
        data from the feed subset by the time parameters provided
    """

    # Generate a random name for name if it is None
    if not name:
        name = generate_random_name()

    # Some sanity checking, to make sure only positive values are provided
    if not np.isfinite([start_time, end_time]).all() or start_time < 0 or end_time < 0:
        raise InvalidTimeBracket('Invalid start or end target times provided.')

    if end_time <= start_time:
        raise InvalidTimeBracket('Invalid ordering: Start time '
                                 'is greater than end time.')

    require_scheduled_service(feed)

    (summary_edge_costs,
     wait_times_by_stop) = generate_summary_graph_elements(feed,
                                                           start_time,
                                                           end_time,
                                                           fallback_stop_cost,
                                                           interpolate_times,
                                                           stop_cost_method,
                                                           use_multiprocessing,
                                                           include_trip_counts=include_trip_counts)

    # This is a flag used to check if we need to run any additional steps
    # after the feed is returned to ensure that new nodes and edge can connect
    # with existing ones (if they exist/a graph is passed in)
    existing_graph_supplied = existing_graph is not None

    # G is either a new MultiDiGraph or one pass from before
    if existing_graph_supplied:
        # TODO: If passed from before we should run some checks to ensure
        #       it is valid as well as set a flag to create join points with
        #       other feeds so that they can be linked when the next is added.
        G = existing_graph
    else:
        G = generate_empty_md_graph(name)

    patterns = route_patterns(feed, name, start_time, end_time) if include_route_geometry else ()
    populate_graph(G, name, feed, wait_times_by_stop, summary_edge_costs,
                   connection_threshold, walk_speed_kmph, impute_walk_transfers)
    if patterns:
        G.graph['route_patterns'] = (*G.graph.get('route_patterns', ()), *patterns)
    return G


def load_synthetic_network_as_graph(
        reference_geojson: Dict,
        name: str=None,
        existing_graph: nx.MultiDiGraph=None,
        connection_threshold: float=50.0,
        walk_speed_kmph: float=4.5,
        impute_walk_transfers: bool=True,
        wait_time_cost_method: Any=lambda x: x / 2) -> nx.MultiDiGraph:
    """
    Convert formatted transit FeatureCollection into a directed network graph.

    Utilizing a correctly formatted transit FeatureCollection, generate a \
    directed networ graph (or add to an existing one), based off of features \
    included in the reference_geojson parameter.

    Parameters
    ———————
    reference_geojson : dict
        The TransitJSON; a specifically formatted GeoJSON
    name : str
        The name of the graph
    existing_graph : nx.MultiDiGraph
        An existing, populated transit NetworkX graph generated from peartree
    connection_threshold : float
        Distance in meters within which a nearby transit stops should be \
        deemed acceptably close for a walk transfer to be also added
    walk_speed_kmph : float
        Speed in kilometers per hour to be used as the reference walk speed \
        for calculating cost (impedance in time) of walk transfers
    impute_walk_transfers : bool
        A flag to indicate whether or not walk transfers should be calculated
    wait_time_cost_method: Any
        Function that, given a headway float value, produces a wait time value

    Returns
    ——
    G : nx.MultiDiGraph
        The muti-directed graph
    """

    # Generate a random name for name if it is None
    if not name:
        name = generate_random_name()

    # This is a flag used to check if we need to run any additional steps
    # after the feed is returned to ensure that new nodes and edge can connect
    # with existing ones (if they exist/a graph is passed in)
    existing_graph_supplied = existing_graph is not None

    # G is either a new MultiDiGraph or one pass from before
    if existing_graph_supplied:
        # TODO: If passed from before we should run some checks to ensure
        #       it is valid as well as set a flag to create join points with
        #       other feeds so that they can be linked when the next is added.
        G = existing_graph
        existing_graph_nodes = generate_nodes_gdf_from_graph(
            G, to_epsg_crs=2163)
    else:
        G = generate_empty_md_graph(name)
        existing_graph_nodes = None

    # First, instantiate whole TransitJSON as a SyntheticTransitNetwork object;
    # will provide necessory validation prior to synthetic network construction
    as_synthetic_network = SyntheticTransitNetwork(
        reference_geojson,
        wait_time_cost_method,
        existing_graph_nodes)

    return make_synthetic_system_network(
        G,
        name,
        as_synthetic_network,
        connection_threshold,
        walk_speed_kmph,
        impute_walk_transfers)
