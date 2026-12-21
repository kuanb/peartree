import logging as lg
import random
import string
from typing import List, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from shapely.geometry import LineString
from shapely.ops import transform

from .utilities import log


def great_circle_vec(lat1: float,
                     lng1: float,
                     lat2: float,
                     lng2: float,
                     earth_radius: float=6371009.0) -> float:
    """
    Vectorized function to calculate the great-circle distance between two
    points or between vectors of points.

    Please note that this method is copied from OSMnx method of the same name,
    which can be accessed here:
    https://github.com/gboeing/osmnx/blob/
    b32f8d333c6965a0d2f27c1f3224a29de2f08d55/osmnx/utils.py#L262

    Parameters
    ----------
    lat1 : float or array of float
    lng1 : float or array of float
    lat2 : float or array of float
    lng2 : float or array of float
    earth_radius : numeric
        radius of earth in units in which distance will be returned (default is
        meters)

    Returns
    -------
    distance : float
        distance or vector of distances from (lat1, lng1) to (lat2, lng2) in
        units of earth_radius
    """

    lat1, lat2 = np.deg2rad(lat1), np.deg2rad(lat2)
    delta_lon = np.deg2rad((lng2 - lng1 + 180) % 360 - 180)
    haversine = (np.sin((lat2 - lat1) / 2) ** 2
                 + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2)
    return 2 * earth_radius * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))


def generate_random_name(N: int=5):
    choices = (string.ascii_uppercase + string.digits)
    return ''.join(random.SystemRandom().choice(choices) for _ in range(N))


def generate_graph_node_dataframe(G):
    # This method breaks out a portion of a similar method from
    # OSMnx's get_nearest_node; source:
    #   https://github.com/gboeing/osmnx/blob/
    #   b32f8d333c6965a0d2f27c1f3224a29de2f08d55/osmnx/utils.py#L326
    if not G or (G.number_of_nodes() == 0):
        raise ValueError('G argument must be not be empty or '
                         'should contain at least one node')

    # Dump graph node coordinates array
    clist = []
    for node, data in G.nodes(data=True):
        # Ensure that each items is cast as the correct typegi
        x = float(data['x'])
        y = float(data['y'])
        clist.append([node, x, y])
    return pd.DataFrame(clist, columns=['node', 'x', 'y']).set_index('node')


def get_nearest_nodes(df_orig: pd.DataFrame,
                      point: Tuple[float, float],
                      connection_threshold: float,
                      exempt_id: str=None):
    # This method breaks out a portion of a similar method from
    # OSMnx's get_nearest_node; source:
    #   https://github.com/gboeing/osmnx/blob/
    #   b32f8d333c6965a0d2f27c1f3224a29de2f08d55/osmnx/utils.py#L326

    # Make a copy of the DataFrame to prevent mutation outside of function
    df = df_orig.copy()

    if exempt_id is not None:
        mask = ~(df.index == exempt_id)
        df = df[mask]

    # Add second column of reference points
    df['reference_y'] = point[0]
    df['reference_x'] = point[1]

    # TODO: OSMnx supports euclidean as well, for now we have a stumped
    #       version of this same function

    # Ensure each vectorized series is typed correctly
    ref_ys = df['reference_y'].astype(float)
    ref_xs = df['reference_x'].astype(float)
    ys = df['y'].astype(float)
    xs = df['x'].astype(float)

    # Calculate distance vector using great circle distances (ie, for
    # spherical lat-long geometries)
    distances = great_circle_vec(lat1=ref_ys,
                                 lng1=ref_xs,
                                 lat2=ys,
                                 lng2=xs)

    # Filter out nodes outside connection threshold
    mask = (distances < connection_threshold)
    nearest_nodes = distances[mask]

    # Return filtered series
    return nearest_nodes


def nan_helper(y):
    """
    Helper to handle indices and logical indices of NaNs.
    From: https://stackoverflow.com/questions/6518811/
          interpolate-nan-values-in-a-numpy-array#6518811

    Input:
        - y, 1d numpy array with possible NaNs
    Output:
        - nans, logical indices of NaNs
        - index, a function, with signature indices= index(logical_indices),
          to convert logical indices of NaNs to 'equivalent' indices
    Example:
        >>> # linear interpolation of NaNs
        >>> nans, x= nan_helper(y)
        >>> y[nans]= np.interp(x(nans), x(~nans), y[~nans])
    """

    return (np.isnan(y), lambda z: z.to_numpy().nonzero()[0])


def reproject(G: nx.MultiDiGraph, to_epsg: int = 2163) -> nx.MultiDiGraph:
    """Return a copy with node and edge coordinates in the target EPSG CRS."""
    graph = G.copy()
    source = CRS.from_user_input(graph.graph['crs'])
    target = CRS.from_epsg(to_epsg)
    project = Transformer.from_crs(source, target, always_xy=True).transform
    for _, data in graph.nodes(data=True):
        data['x'], data['y'] = project(data['x'], data['y'])
    for _, _, data in graph.edges(data=True):
        if data.get('geometry') is not None:
            data['geometry'] = transform(project, data['geometry'])
    graph.graph['crs'] = target.to_string()
    return graph


def coalesce(G_orig, resolution, edge_summary_method=None,
             boarding_cost_summary_method=np.mean):
    """Group stops on a grid specified in projected meters.

    Each member moves at most resolution / sqrt(2) meters. Stops in one
    cell become interchangeable, so coalescing can alter reachability and
    journey times. The output's stop_mapping records each original stop.
    Parallel edges remain separate unless a reducer is supplied. A reducer
    operates on directed edge lengths within each mode independently.
    """
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError('resolution must be finite and positive.')
    crs = CRS.from_user_input(G_orig.graph.get('crs', 'EPSG:4326'))
    if not crs.is_projected or any(axis.unit_conversion_factor != 1 for axis in crs.axis_info[:2]):
        raise ValueError('Coalescing requires a projected CRS with meter units.')

    graph = nx.MultiDiGraph()
    graph.graph.update(G_orig.graph)
    cells = {}
    for stop, data in G_orig.nodes(data=True):
        coord = (round(data['x'] / resolution) * resolution,
                 round(data['y'] / resolution) * resolution)
        cells.setdefault(coord, []).append(stop)
    mapping = {}
    for index, ((x, y), stops) in enumerate(cells.items()):
        node = f'{G_orig.name}_{index}'
        values = [G_orig.nodes[stop] for stop in stops]
        costs = np.array([data['boarding_cost'] for data in values if 'boarding_cost' in data])
        modes = sorted({mode for data in values for mode in data.get('modes', ())})
        graph.add_node(node, x=x, y=y, modes=modes,
                       boarding_cost=float(boarding_cost_summary_method(costs)) if costs.size else 0)
        mapping.update(dict.fromkeys(stops, node))
    graph.graph['stop_mapping'] = mapping

    groups = {}
    for u, v, data in G_orig.edges(data=True):
        source, target = mapping[u], mapping[v]
        if source == target and u != v:
            continue
        if edge_summary_method is None:
            key = graph.add_edge(source, target)
            graph.edges[source, target, key].update(data)
        else:
            groups.setdefault((source, target, data.get('mode')), []).append(data['length'])
    for (source, target, mode), costs in groups.items():
        graph.add_edge(source, target, length=float(edge_summary_method(pd.Series(costs))), mode=mode)
    return graph


def is_endpoint(G: nx.Graph, node: int, strict=True):
    """
    Return True if the node is a "real" endpoint of an edge in the network, \
    otherwise False. OSM data includes lots of nodes that exist only as \
    points to help streets bend around curves. An end point is a node that \
    either: \
    1) is its own neighbor, ie, it self-loops. \
    2) or, has no incoming edges or no outgoing edges, ie, all its incident \
        edges point inward or all its incident edges point outward. \
    3) or, it does not have exactly two neighbors and degree of 2 or 4. \
    4) or, if strict mode is false, if its edges have different OSM IDs.

    Please note this method is taken directly from OSMnx, and can be found in \
    its original form, here: \
    https://github.com/gboeing/osmnx/blob/ \
    c5916aab5c9b94c951c8fb1964c841899c9467f8/osmnx/simplify.py#L22-L88

    Parameters
    ----------
    G : networkx multidigraph
        The NetworkX graph being evaluated
    node : int
        The node to examine
    strict : bool
        If False, allow nodes to be end points even if they fail all other \
        rules  but have edges with different OSM IDs

    Returns
    -------
    bool
        Indicates whether or not the node is indeed an endpoint
    """

    neighbors = set(list(G.predecessors(node)) + list(G.successors(node)))
    n = len(neighbors)
    d = G.degree(node)

    if node in neighbors:
        # If the node appears in its list of neighbors, it self-loops. this is
        # always an endpoint.
        return True

    # If node has no incoming edges or no outgoing edges, it must be an
    # endpoint
    elif G.out_degree(node) == 0 or G.in_degree(node) == 0:
        return True

    elif not (n == 2 and (d == 2 or d == 4)):
        # Else, if it does NOT have 2 neighbors AND either 2 or 4 directed
        # edges, it is an endpoint. either it has 1 or 3+ neighbors, in which
        # case it is a dead-end or an intersection of multiple streets or has
        # 2 neighbors but 3 degree (indicating a change from oneway to twoway)
        # or more than 4 degree (indicating a parallel edge) and thus is an
        # endpoint
        return True

    elif not strict:
        # Non-strict mode
        osmids = []

        # Add all the edge OSM IDs for incoming edges
        for u in G.predecessors(node):
            for key in G[u][node]:
                osmids.append(G.edges[u, node, key]['osmid'])

        # Add all the edge OSM IDs for outgoing edges
        for v in G.successors(node):
            for key in G[node][v]:
                osmids.append(G.edges[node, v, key]['osmid'])

        # If there is more than 1 OSM ID in the list of edge OSM IDs then it is
        # an endpoint, if not, it isn't
        return len(set(osmids)) > 1

    else:
        # If none of the preceding rules returned true, then it is not an
        # endpoint
        return False


def build_path(
        G: nx.Graph,
        node: int,
        endpoints: List[int],
        path: List[int]) -> List[int]:
    """
    Recursively build a path of nodes until you hit an endpoint node.

    Please note this method is taken directly from OSMnx, and can be found in \
    its original form, here: \
    https://github.com/gboeing/osmnx/blob/ \
    c5916aab5c9b94c951c8fb1964c841899c9467f8/osmnx/simplify.py#L91-L131

    Parameters
    ----------
    G : networkx multidigraph
    node : int
        the current node to start from
    endpoints : set
        the set of all nodes in the graph that are endpoints
    path : list
        the list of nodes in order in the path so far

    Returns
    -------
    paths_to_simplify : list
    """

    # For each successor in the passed-in node
    for successor in G.successors(node):
        if successor not in path:
            # If successor is already in path, ignore it, otherwise add to path
            path.append(successor)

            if successor not in endpoints:
                # If successor not endpoint, recursively call
                # build_path until endpoint found
                path = build_path(G, successor, endpoints, path)

            else:
                # If successor is endpoint, path is completed, so return
                return path

    if (path[-1] not in endpoints) and (path[0] in G.successors(path[-1])):
        # If end of the path is not actually an endpoint and the path's
        # first node is a successor of the path's final node, then this is
        # actually a self loop, so add path's first node to end of path to
        # close it
        path.append(path[0])

    return path


def get_paths_to_simplify(G: nx.Graph, strict: bool=True) -> List[List[int]]:
    """
    Create a list of all the paths to be simplified between endpoint nodes. \
    The path is ordered from the first endpoint, through the interstitial \
    nodes, to the second endpoint.

    Please note this method is taken directly from OSMnx, and can be found in \
    its original form, here: \
    https://github.com/gboeing/osmnx/blob/ \
    c5916aab5c9b94c951c8fb1964c841899c9467f8/osmnx/simplify.py#L134-L181

    Parameters
    ----------
    G : networkx multidigraph
    strict : bool
        if False, allow nodes to be end points even if they fail all other \
        rules but have edges with different OSM IDs

    Returns
    -------
    paths_to_simplify : lists
        Returns a nested set of lists, containing the paths (node ID arrays) \
        for each group of vertices that can be consolidated
    """

    # First identify all the nodes that are endpoints
    endpoints = set([node for node in G.nodes()
                     if is_endpoint(G, node, strict=strict)])

    # Initialize the list to be returned; an empty list
    paths_to_simplify = []

    # For each endpoint node, look at each of its successor nodes
    for node in endpoints:
        for successor in G.successors(node):
            if successor not in endpoints:
                # if the successor is not an endpoint, build a path from the
                # endpoint node to the next endpoint node
                try:
                    paths_to_simplify.append(
                        build_path(G,
                                   successor,
                                   endpoints,
                                   path=[node, successor]))
                except RuntimeError:
                    # Note: Recursion errors occur if some connected component
                    #       is a self-contained ring in which all nodes are not
                    #       end points handle it by just ignoring that
                    #       component and letting its topology remain intact
                    #       (this should be a rare occurrence).
                    log(('Recursion error: exceeded max depth, moving on to '
                         'next endpoint successor'), level=lg.WARNING)

    return paths_to_simplify


def simplify_graph(G_orig: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Contract unbranched, single-mode chains while preserving parallel edges.

    Shortest travel costs between retained nodes remain the same. Chain
    endpoints and routing alternatives remain addressable. Closed rings
    are retained, as are mixed-mode and multi-edge junctions.
    """
    graph = G_orig.copy()
    removable = set()
    for node in graph:
        incoming = list(graph.in_edges(node, data=True))
        outgoing = list(graph.out_edges(node, data=True))
        neighbors = set(graph.predecessors(node)) | set(graph.successors(node))
        modes = {(edge.get('mode'), bool(edge.get('transfer'))) for _, _, edge in incoming + outgoing}
        simple = (
            len(incoming) == len(outgoing) == 1
            or (len(incoming) == len(outgoing) == 2
                and all(graph.has_edge(neighbor, node) and graph.has_edge(node, neighbor)
                        for neighbor in neighbors))
        )
        if node not in neighbors and len(neighbors) == 2 and len(modes) == 1 and simple:
            removable.add(node)

    shortcuts = []
    removed = set()
    for start in graph:
        if start in removable:
            continue
        for successor in graph.successors(start):
            if successor not in removable:
                continue
            path = [start, successor]
            while path[-1] in removable:
                next_node = next(node for node in graph.successors(path[-1]) if node != path[-2])
                path.append(next_node)
            if path[-1] == start:
                continue
            edges = [next(iter(graph[u][v].values())) for u, v in zip(path, path[1:])]
            data = {'length': sum(edge['length'] for edge in edges), 'mode': edges[0].get('mode')}
            if edges[0].get('transfer'):
                data['transfer'] = True
            if all('x' in graph.nodes[n] and 'y' in graph.nodes[n] for n in path):
                data['geometry'] = LineString([(graph.nodes[n]['x'], graph.nodes[n]['y'])
                                               for n in path])
            shortcuts.append((start, path[-1], data))
            removed.update(path[1:-1])
    graph.remove_nodes_from(removed)
    graph.add_edges_from(shortcuts)
    return graph
