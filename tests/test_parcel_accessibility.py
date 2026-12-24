from types import SimpleNamespace

import geopandas as gpd
import networkx as nx
import pandas as pd
import pytest
from shapely.geometry import Point

from examples.parcel_accessibility import _boardable, apply_pedestrian_direction, parcel_accessibility


def test_boardable_stops_require_a_later_stop_and_permitted_pickup():
    feed = SimpleNamespace(
        trips=pd.DataFrame({"trip_id": ["trip"], "route_id": ["route"]}),
        stop_times=pd.DataFrame({
            "trip_id": ["trip"] * 4,
            "stop_id": ["before-window", "board", "no-pickup", "terminal"],
            "stop_sequence": [1, 2, 3, 4],
            "departure_time": [100, 200, 300, 400],
            "pickup_type": [0, None, 1, 0],
        }),
    )
    assert _boardable(feed, 200, 500)[["stop_id", "route_id"]].values.tolist() == [["board", "route"]]


def test_access_counts_only_directed_paths_within_cutoff():
    pytest.importorskip("scipy")
    street = nx.MultiDiGraph(crs="EPSG:32610")
    points = [Point(568000 + x, 4181000 + y) for x, y in [(0, 0), (100, 0), (50, 15), (500, 0)]]
    for node, point in enumerate(points[:3]):
        street.add_node(node, x=point.x, y=point.y)
    street.add_edge(0, 1, length=100, reversed=False, **{"oneway:foot": "yes"})
    street.add_edge(1, 0, length=100, reversed=True, **{"oneway:foot": "yes"})
    apply_pedestrian_direction(street)
    assert set(street.edges()) == {(0, 1)}
    parcels = gpd.GeoDataFrame({"apn": ["a", "b", "barrier", "unsnapped"]},
                               geometry=points, crs=street.graph["crs"])
    stops = gpd.GeoDataFrame(
        {"agency": ["AC Transit", "AC Transit", "BART"], "service_id": ["1", "2", "station"],
         "kind": ["stop", "stop", "entrance"]},
        geometry=[points[1], points[0], points[1]], crs=street.graph["crs"])
    coverage, pairs, _ = parcel_accessibility(
        street, parcels, stops, parcel_id="apn", speed_kmph=3.6, cutoff_seconds=100,
        max_snap_meters=10)
    assert dict(zip(coverage.parcel_id, coverage.status)) == {
        "a": "covered", "b": "covered", "barrier": "unreachable", "unsnapped": "unsnapped",
    }
    assert dict(zip(zip(pairs.parcel_id, pairs.service_id), pairs.walk_seconds)) == {
        ("a", "1"): 100.0, ("a", "2"): 0.0, ("b", "1"): 0.0,
        ("a", "station"): 100.0, ("b", "station"): 0.0,
    }
