import abc
import warnings
from math import isfinite
from typing import Any, Dict, Iterable, List, Optional

import geopandas as gpd
import pandas as pd
import pyproj
from shapely.geometry import LineString, Point, shape
from shapely.ops import substring, transform

from .toolkit import generate_random_name


def generate_meter_projected_chunks(
        route_shape: LineString,
        custom_stops: Optional[List[List[float]]] = None,
        stop_distance_distribution: float | None = None,
        from_proj='EPSG:4326',
        to_proj='EPSG:2163',
        existing_graph_nodes: Optional[gpd.GeoDataFrame] = None) -> List[LineString]:
    """Split a route along its measured arc length in a meter-based CRS."""
    source = pyproj.CRS.from_user_input(from_proj)
    target = pyproj.CRS.from_user_input(to_proj)
    if not target.is_projected or any(axis.unit_conversion_factor != 1 for axis in target.axis_info[:2]):
        raise ValueError('Stop spacing requires a projected CRS with meter units.')
    project = pyproj.Transformer.from_crs(source, target, always_xy=True).transform
    route = transform(project, route_shape)
    if route.is_empty or not isfinite(route.length) or route.length <= 0:
        raise ValueError('The route must have a finite, positive projected length.')
    length = route.length
    if custom_stops is not None:
        offsets = [route.project(transform(project, Point(stop))) for stop in custom_stops]
    else:
        if stop_distance_distribution is None or stop_distance_distribution <= 0:
            raise ValueError('stop_distance_distribution must be positive.')
        segments = max(1, round(length / stop_distance_distribution))
        offsets = [length * i / segments for i in range(1, segments)]
        if existing_graph_nodes is not None and not existing_graph_nodes.empty and offsets:
            nearby = existing_graph_nodes.to_crs(target)
            near_indices = nearby.sindex.query(route.buffer(10), predicate='intersects')
            nearby = nearby.geometry.iloc[near_indices]
            if not nearby.empty:
                for i, offset in enumerate(offsets):
                    distances = nearby.distance(route.interpolate(offset))
                    if distances.min() <= stop_distance_distribution / 2:
                        closest = nearby.iloc[distances.to_numpy().argmin()]
                        offsets[i] = route.project(closest)

    # Endpoints are always stops. Collapse duplicate projected locations.
    boundaries = [0.0]
    for offset in sorted(offsets):
        if offset - boundaries[-1] > 1e-6 and length - offset > 1e-6:
            boundaries.append(offset)
    boundaries.append(length)
    return [substring(route, start, end) for start, end in zip(boundaries, boundaries[1:])]


def generate_stop_points(chunks: List[LineString], from_proj='EPSG:2163') -> List[Point]:
    transform_xy = pyproj.Transformer.from_crs(from_proj, 'EPSG:4326', always_xy=True).transform
    coords = [chunks[0].coords[0], *(chunk.coords[-1] for chunk in chunks)]
    return [Point(transform_xy(*xy)) for xy in coords]


def generate_stop_ids(stops_count: int) -> List[str]:
    shape_name = generate_random_name(5)
    stop_names = []
    for i in range(stops_count):
        stop_names.append('_'.join([shape_name, str(i)]))
    return stop_names


def generate_nodes_df(
        stop_ids: List[str],
        all_points: List[Point],
        headway: float,
        wait_time_cost_method: Any,
        mode: Optional[str]) -> pd.DataFrame:
    avg_costs = []
    stop_lats = []
    stop_lons = []
    mode_col = []

    default_avg_cost = float(wait_time_cost_method(headway))
    if not isfinite(default_avg_cost) or default_avg_cost < 0:
        raise ValueError('Synthetic boarding cost must be finite and nonnegative.')

    for point in all_points:
        avg_costs.append(default_avg_cost)
        stop_lats.append(point.y)
        stop_lons.append(point.x)

        # TODO: Improve addition of the mode list to the
        #       nodes dataframe
        if mode:
            mode_col.append([mode])
        else:
            # When no mode is provided just pass through empty list
            mode_col.append([])

    nodes_df = pd.DataFrame({
        'stop_id': stop_ids,
        'avg_cost': avg_costs,
        'stop_lat': stop_lats,
        'stop_lon': stop_lons,
        'modes': mode_col,
    })

    return nodes_df


def generate_edges_df(
        stop_ids: List[str],
        chunks: List[LineString],
        avg_speed: float) -> pd.DataFrame:
    from_stop_ids = []
    to_stop_ids = []
    edge_costs = []

    paired_nodes = list(zip(stop_ids[:-1], stop_ids[1:]))

    # Sanity check
    if not len(chunks) == len(paired_nodes):
        raise Exception('Chunking operation did not result '
                        'correct route shape subdivisions. '
                        '\nChunk len: {} \nPaired len: {}'.format(
                            str(len(chunks)),
                            str(len(paired_nodes))))

    for i, nodes in enumerate(paired_nodes):
        point_a = nodes[0]
        point_b = nodes[1]
        from_stop_ids.append(point_a)
        to_stop_ids.append(point_b)

        # Estimate the amount of time it would
        # take to traverse this portion of the
        # route path given the default speed
        l_km = chunks[i].length / 1000  # distance in km

        # Note: Average speed is to be supplied in kmph
        in_hours = l_km / avg_speed
        # Convert to seconds
        in_seconds = in_hours * 60 * 60
        edge_costs.append(in_seconds)

    edges_df = pd.DataFrame({
        'from_stop_id': from_stop_ids,
        'to_stop_id': to_stop_ids,
        'edge_cost': edge_costs,
    })

    return edges_df


def _coordinates(value, label):
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or any(type(v) not in (int, float) or not isfinite(v) for v in value)
            or not -180 <= value[0] <= 180 or not -90 <= value[1] <= 90):
        raise ValueError(f'{label} must be [longitude, latitude] in WGS84.')


def _validate_feature_properties(props: Dict) -> Dict:
    if not isinstance(props, dict):
        raise ValueError('Synthetic route properties must be a JSON object.')
    checked = {}
    for key, output in [('headway', 'headway'), ('average_speed', 'average_speed'),
                        ('stop_distance_distribution', 'stop_dist')]:
        if key in props:
            value = props[key]
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be a positive finite number.')
            checked[output] = float(value)
    if 'bidirectional' in props:
        if type(props['bidirectional']) is not bool:
            raise ValueError('bidirectional must be a JSON Boolean.')
        checked['bidirectional'] = props['bidirectional']
    if 'mode' in props:
        checked['mode'] = str(props['mode'])
    else:
        warnings.warn('No mode id supplied for synthetic route, leaving blank.', stacklevel=2)
    if 'stops' in props:
        if not isinstance(props['stops'], list):
            raise ValueError('stops must be an array of [longitude, latitude] coordinates.')
        for stop in props['stops']:
            _coordinates(stop, 'Synthetic stop')
        checked['custom_stops'] = props['stops']
    if 'custom_stops' not in checked and 'stop_dist' not in checked:
        raise ValueError('Supply stops or stop_distance_distribution for every synthetic route.')
    return checked


class SyntheticTransitLine(abc.ABC):
    """
    Represents a single synthetic transit lines custom attributes and shape.

    Derived from a single Feature in a TransitJSON GeoJSON FeatureCollection.
    """

    def __init__(
            self,
            feature: Dict[str, Any],
            wait_time_cost_method: Any,
            existing_graph_nodes: Optional[pd.DataFrame]=None):
        # All values have defaults built in; which are overridden when the
        # user supplies, through the TransitJSON, custom values for those
        # properties.
        if not isinstance(feature, dict) or feature.get('type') != 'Feature':
            raise ValueError('Synthetic routes must be GeoJSON Features.')
        geometry = feature.get('geometry')
        if not isinstance(geometry, dict) or geometry.get('type') != 'LineString':
            raise ValueError('Synthetic route geometry must be a GeoJSON LineString.')
        coordinates = geometry.get('coordinates')
        if not isinstance(coordinates, (list, tuple)) or len(coordinates) < 2:
            raise ValueError('Synthetic route requires at least two coordinates.')
        for coord in coordinates:
            _coordinates(coord, 'Synthetic route coordinate')
        props = _validate_feature_properties(feature.get('properties'))

        self._mode = props.get('mode', None)

        # Headway measured in seconds (30 minutes to seconds)
        self._headway = props.get('headway', 30 * 60)
        self._wait_time_cost_method = wait_time_cost_method

        # Speed is measured in kilometers per hour
        self._average_speed = props.get('average_speed', 8)

        self._bidirectional = props.get('bidirectional', False)

        # Via the validation step; one of these two will be set
        custom_stops = props.get('custom_stops', None)
        self.used_custom_stops = custom_stops is not None

        # Note that stops distances are set in meters (e.g. 402 meters
        # is the equivalent of every 1/4 of a mile)
        stop_distance = props.get('stop_dist', 402)

        # We require this GeoJSON coordinate component to be valid format
        self._route_path = shape(geometry)
        longitude, latitude = coordinates[0]
        # The local projection keeps stop spacing in meters without assuming
        # the route is in the continental United States.
        projected = pyproj.CRS.from_proj4(
            f'+proj=aeqd +lat_0={latitude} +lon_0={longitude} +datum=WGS84 +units=m')

        # Generate reference geometry data, note (and this is confusing) but
        # chunks is in meter projection and all_pts is in web mercator
        # this is because we only need (from chunks) the length value
        # and do not actually preserve the geometry beyond these operations
        chunks = generate_meter_projected_chunks(
            route_shape=self._route_path,
            custom_stops=custom_stops,
            stop_distance_distribution=stop_distance,
            to_proj=projected,
            existing_graph_nodes=existing_graph_nodes)

        # Generate stops from each chunk and assign each a unique id
        all_pts = generate_stop_points(chunks, from_proj=projected)
        stop_ids = generate_stop_ids(len(all_pts))

        # Produce key graph components
        self._nodes = generate_nodes_df(
            stop_ids,
            all_pts,
            self._headway,
            self._wait_time_cost_method,
            self._mode)
        self._edges = generate_edges_df(
            stop_ids,
            chunks,
            self._average_speed)

    def get_nodes(self) -> pd.DataFrame:
        # Do this to prevent upstream mutation of the reference DataFrame
        return self._nodes.copy()

    def get_edges(self) -> pd.DataFrame:
        # Do this to prevent upstream mutation of the reference DataFrame
        return self._edges.copy()

    def get_bidrectional(self) -> bool:
        # Always attempt to avoid mutation
        return bool(self._bidirectional)

    nodes = property(get_nodes)
    edges = property(get_edges)
    bidirectional = property(get_bidrectional)


class SyntheticTransitNetwork(abc.ABC):
    """
    Holds a list of SyntheticTransitLine

    Below is an example of the most basic TransitJSON that could/should be \
    provided to peartree for modeling out a new transit line:

    {
        "type": "FeatureCollection",
        "features": [
            {
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [-82.7, 39.5], [-82.8, 39.6], [-82.9, 39.7] ]
                }, "properties": {
                        "average_speed": 16,
                        "headway": 600,
                        "stops": [ [-82.8, 39.6] ],
                }, "type": "Feature"
            }
        ],
    }
    """

    def __init__(
            self,
            feature_collection: Dict[str, Any],
            wait_time_cost_method: Any,
            existing_graph_nodes: Optional[pd.DataFrame]=None):
        if (not isinstance(feature_collection, dict)
                or feature_collection.get('type') != 'FeatureCollection'
                or not isinstance(feature_collection.get('features'), list)):
            raise ValueError('Synthetic input must be a GeoJSON FeatureCollection.')
        self._lines = []

        # For each Feature in the FeatureCollection group; add an additional
        # instantiated SyntheticTransitLine object
        for feature in feature_collection['features']:
            new_line = SyntheticTransitLine(
                feature,
                wait_time_cost_method,
                existing_graph_nodes)
            self._lines.append(new_line)

    def _create_all_lines_generator(self):
        for line in self._lines:
            yield line

    def get_all_lines(self) -> Iterable[SyntheticTransitLine]:
        return self._create_all_lines_generator()

    lines = property(get_all_lines)
