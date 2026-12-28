import json
import os
from types import SimpleNamespace

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import partridge as ptg
import pytest
from peartree.archive import graph_from_zip, save_graph_to_zip
from peartree.graph import InsufficientSummaryResults
from peartree.paths import (InvalidGTFS, InvalidTimeBracket,
                            get_representative_feed, load_feed_as_graph,
                            load_synthetic_network_as_graph)
from peartree.toolkit import generate_random_name, great_circle_vec
from peartree.utilities import config

# Make sure the we set logger on to test logging utilites
# as well, related to each test
config(log_console=True)


def fixture(filename):
    return os.path.join(os.path.dirname(__file__), 'fixtures', filename)


def _check_unreasonable_lengths(G, threshold):
    # Take the edges of the graph and evaluate the impedance
    # calculations
    edges_with_geom = []
    for u, v, key, data in G.edges(keys=True, data=True):
        if 'length' in data:
            edges_with_geom.append({'u': u,
                                    'v': v,
                                    'key': key,
                                    'length': data['length']})
    gdf_edges = gpd.GeoDataFrame(edges_with_geom)
    mask = gdf_edges['length'] > threshold
    assert len(gdf_edges[mask]) == 0


def test_generate_name():
    name = generate_random_name(10)
    assert len(name) == 10

    name = generate_random_name(12)
    assert len(name) == 12

    name = generate_random_name()
    assert isinstance(name, str)


def test_empty_feed():
    path = fixture('empty.zip')
    with pytest.raises(InvalidGTFS):
        get_representative_feed(path)


def test_extract_valid_feed():
    # Read in without name, or any
    # other optional arguments
    path = fixture('caltrain-2017-07-24.zip')
    feed = get_representative_feed(path)
    assert isinstance(feed, ptg.gtfs.Feed)


def test_loading_in_too_small_timeframes():
    path_1 = fixture('caltrain-2017-07-24.zip')
    feed_1 = get_representative_feed(path_1)

    # Loading in a time frame that will result
    # in no valid results
    start = 0
    end = 1
    with pytest.raises(InsufficientSummaryResults):
        load_feed_as_graph(feed_1, start, end)


def test_loading_in_invalid_timeframes():
    path_1 = fixture('caltrain-2017-07-24.zip')
    feed_1 = get_representative_feed(path_1)

    # Loading in a timeframe where the
    # start comes before the end
    start = 500
    end = 100
    with pytest.raises(InvalidTimeBracket):
        load_feed_as_graph(feed_1, start, end)

    # Loading in a timeframe is of length 0
    start = 0
    end = 0
    with pytest.raises(InvalidTimeBracket):
        load_feed_as_graph(feed_1, start, end)

    start = 1000
    end = 1000
    with pytest.raises(InvalidTimeBracket):
        load_feed_as_graph(feed_1, start, end)


def test_parsing_when_just_on_trip_during_target_window():
    path = fixture('highdesertpointorus-2018-03-20.zip')
    feed = get_representative_feed(path)

    start = 7 * 60 * 60  # 7:00 AM
    end = 8 * 60 * 60  # 10:00 AM
    G = load_feed_as_graph(feed, start, end, name='high-desert')
    costs = {(u, v): data['length'] for u, v, data in G.edges(data=True)}
    assert costs == {
        ('high-desert_9717', 'high-desert_9716'): 1500,
        ('high-desert_9716', 'high-desert_758943'): 900,
        ('high-desert_758943', 'high-desert_22291'): 2100,
    }


def test_synthetic_network():
    # Load in the GeoJSON as a JSON and convert to a dictionary
    geojson_path = fixture('synthetic_east_bay.geojson')
    with open(geojson_path, 'r') as gjf:
        reference_geojson = json.load(gjf)

    G1 = load_synthetic_network_as_graph(reference_geojson)

    # This fixture gets broken into 15 chunks, so 15 + 1 = 16
    nodes = list(G1.nodes())
    assert len(nodes) == 16

    # And since it is one-directional, it gets the same edges as chunks
    edges = list(G1.edges())
    assert len(edges) == 15

    # Since this is a one-way graph, with no other context, the
    # graph will be weakly connected
    assert nx.is_strongly_connected(G1) is False

    # Go back to the GeoJSON and set optional bidirectional flag
    for i in range(len(reference_geojson['features'])):
        reference_geojson['features'][i]['properties']['bidirectional'] = True

    G2 = load_synthetic_network_as_graph(reference_geojson)

    # We re-use the same stop nodes for both directions
    nodes = list(G2.nodes())
    assert len(nodes) == 16

    # Double the number of edges as before
    edges = list(G2.edges())
    assert len(edges) == 15 * 2

    # But now, by asking for a bidirectional graph, we can assert strong
    assert nx.is_strongly_connected(G2)


def test_synthetic_network_with_custom_stops():
    # Load in the GeoJSON as a JSON and convert to a dictionary
    geojson_path = fixture('synthetic_east_bay.geojson')
    with open(geojson_path, 'r') as gjf:
        reference_geojson = json.load(gjf)

    # Add in specific, custom stops under new properties key
    custom_stops = [[-122.29225158691406, 37.80876678753658],
                    [-122.28886127471924, 37.82341261847038],
                    [-122.2701072692871, 37.83005652796547]]
    reference_geojson['features'][0]['properties']['stops'] = custom_stops

    G1 = load_synthetic_network_as_graph(reference_geojson)

    # Sanity check the outputs against the custom stops input
    assert len(list(G1.nodes())) == (len(custom_stops) + 2)
    assert len(list(G1.edges())) == (len(custom_stops) + 1)

    # Go back to the GeoJSON and set optional bidirectional flag
    reference_geojson['features'][0]['properties']['bidirectional'] = True

    G2 = load_synthetic_network_as_graph(reference_geojson)

    # We re-use the same stop nodes for both directions
    nodes = list(G2.nodes())
    assert len(nodes) == (len(custom_stops) + 2)

    # Double the number of edges as before
    edges = list(G2.edges())
    assert len(edges) == (len(custom_stops) + 1) * 2

    # But now, by asking for a bidirectional graph, we can assert strong
    assert nx.is_strongly_connected(G2)


def test_feed_edge_types():
    path = fixture('samtrans-2017-11-28.zip')
    feed = get_representative_feed(path)

    start = 7 * 60 * 60
    end = 10 * 60 * 60
    G1 = load_feed_as_graph(feed, start, end)

    # In the base case, all should be transit
    for _, _, e in G1.edges(data=True):
        assert e['mode'] == 'transit'

    # Now perform a second check where we impute walk edges
    G2 = load_feed_as_graph(
        feed, start, end, impute_walk_transfers=True)

    # Count the number of edge types by mode, which should now
    # include walk edges as well
    transit_count = 0
    walk_count = 0
    for _, _, e in G2.edges(data=True):
        if e['mode'] == 'transit':
            transit_count += 1
        if e['mode'] == 'walk':
            walk_count += 1

    # And make sure the correct number were made
    assert transit_count == 1938
    assert walk_count == 864


def test_optional_trip_counts_use_distinct_trips_per_directed_pair(tmp_path):
    scheduled = {
        '001': [('a', 90), ('b', 110), ('a', 120), ('b', 150)],
        '002': [('a', 160), ('b', 170)],
        'ends-at-start': [('a', 80), ('b', 100)],
        'starts-at-end': [('a', 200), ('b', 210)],
    }
    feed = SimpleNamespace(
        frequencies=pd.DataFrame(),
        routes=pd.DataFrame({'route_id': ['r'], 'route_type': [3]}),
        trips=pd.DataFrame({'trip_id': list(scheduled), 'route_id': 'r'}),
        stops=pd.DataFrame({
            'stop_id': ['a', 'b'],
            'stop_lat': [37.80, 37.81],
            'stop_lon': [-122.27, -122.27],
        }),
        stop_times=pd.DataFrame(
            [(trip, stop, sequence, time, time)
             for trip, visits in scheduled.items()
             for sequence, (stop, time) in enumerate(visits, start=1)],
            columns=['trip_id', 'stop_id', 'stop_sequence', 'arrival_time', 'departure_time'],
        ),
    )

    base = load_feed_as_graph(feed, 100, 200, name='first')
    assert all('trip_count' not in data for _, _, data in base.edges(data=True))
    graph = load_feed_as_graph(feed, 100, 200, name='first', include_trip_counts=True)
    assert graph.edges['first_a', 'first_b', 0] == {
        'length': 20.0, 'mode': 'transit', 'trip_count': 2,
    }
    assert graph.edges['first_b', 'first_a', 0]['trip_count'] == 1
    for source, target, key, data in base.edges(keys=True, data=True):
        assert graph.edges[source, target, key]['length'] == data['length']

    load_feed_as_graph(feed, 100, 200, name='second', existing_graph=graph,
                       include_trip_counts=True)
    assert graph.edges['first_a', 'first_b', 0]['trip_count'] == 2
    assert graph.edges['second_a', 'second_b', 0]['trip_count'] == 2
    transfers = [data for _, _, data in graph.edges(data=True) if data.get('transfer')]
    assert transfers
    assert all('trip_count' not in data for data in transfers)

    archive = tmp_path / 'counted.zip'
    save_graph_to_zip(graph, archive)
    count = graph_from_zip(archive).edges['first_a', 'first_b', 0]['trip_count']
    assert type(count) is int and count == 2


def test_feed_to_graph_path():
    path_1 = fixture('caltrain-2017-07-24.zip')
    feed_1 = get_representative_feed(path_1)

    start = 7 * 60 * 60
    end = 10 * 60 * 60

    G = load_feed_as_graph(feed_1, start, end, 'foo')

    # We should assume all routes do not have segments that exceed some
    # given length (measured in seconds)
    max_reasonable_segment_length = 60 * 60
    _check_unreasonable_lengths(G, max_reasonable_segment_length)

    # Sanity check that the number of nodes and edges go up
    orig_node_len = len(G.nodes())
    orig_edge_len = len(G.edges())
    orig_node_list = list(G.nodes())

    path_2 = fixture('samtrans-2017-11-28.zip')
    feed_2 = get_representative_feed(path_2)
    G = load_feed_as_graph(feed_2, start, end, 'bar', G)

    assert isinstance(G, nx.MultiDiGraph)
    _check_unreasonable_lengths(G, max_reasonable_segment_length)

    # Part 2 of sanity check that the number of nodes and edges go up
    node_len_2 = len(G.nodes())
    edge_len_2 = len(G.edges())
    assert node_len_2 > orig_node_len
    assert edge_len_2 > orig_edge_len

    connector_edge_count = 0
    for from_node, to_node, edge in G.edges(data=True):
        # Make sure that a length measure has been calculated for each
        # edge in the resulting graph, also sanity check that all are
        # positive values
        assert 'length' in edge.keys()
        assert isinstance(edge['length'], float)
        assert edge['length'] >= 0

        # Also, we should also make sure that edges were also created that
        # connect the two feeds
        from_orig_a = from_node in orig_node_list
        from_orig_b = to_node in orig_node_list
        one_valid_fr = from_orig_a and (not from_orig_b)
        one_valid_to = (not from_orig_a) and from_orig_b
        if one_valid_fr or one_valid_to:
            connector_edge_count += 1

    # Nine nearby stop pairs produce two directed links each.
    assert connector_edge_count == 18

    # Now reload in the synthetic graph geojson
    geojson_path = fixture('synthetic_san_bruno.geojson')
    with open(geojson_path, 'r') as gjf:
        reference_geojson = json.load(gjf)

    # Then load it onto the graph, as well
    G = load_synthetic_network_as_graph(reference_geojson, existing_graph=G)

    # And make sure it connected correctly
    node_len_3 = len(G.nodes())
    edge_len_3 = len(G.edges())
    assert node_len_3 - node_len_2 == 73
    assert edge_len_3 - edge_len_2 == 98


def test_synthetic_stop_assignment_adjustment():
    target_stop_dist_override = 50  # meters

    # First load original San Bruno line
    geojson_path_1 = fixture('synthetic_san_bruno.geojson')
    with open(geojson_path_1, 'r') as gjf:
        reference_geojson_sb1 = json.load(gjf)

    # We want there to be a lot of stops along
    # both of the routes
    (reference_geojson_sb1['features'][0]['properties']
        ['stop_distance_distribution']) = target_stop_dist_override

    G1 = load_synthetic_network_as_graph(reference_geojson_sb1, name='initial')
    with open(fixture('synthetic_san_bruno_addition.geojson')) as source:
        addition = json.load(source)
    addition['features'][0]['properties']['stop_distance_distribution'] = target_stop_dist_override
    G2 = load_synthetic_network_as_graph(addition, name='extension', existing_graph=G1.copy())
    added = [data for _, data in G2.nodes(data=True) if data['feed'] == 'extension']
    assert len(added) > 190
    # The routes overlap near San Bruno and several of the new stops snap
    # within the configured ten-meter route buffer.
    assert sum(any(great_circle_vec(node['y'], node['x'], old['y'], old['x']) <= 10
                   for _, old in G1.nodes(data=True)) for node in added) >= 5


def test_feeds_with_no_direction_id():
    path = fixture('samtrans-2017-11-28.zip')
    feed = get_representative_feed(path)

    # Overwrite the direction id columns in trips df to be nan
    feed.trips['direction_id'] = np.nan

    start = 7 * 60 * 60
    end = 10 * 60 * 60
    G = load_feed_as_graph(feed, start, end)

    # Make sure each node has numeric boarding cost
    for i, node in G.nodes(data=True):
        assert not np.isnan(node['boarding_cost'])

        # Also check type of the modes list
        assert type(node['modes']) == list


def test_synthetic_projected_spacing_and_short_route_dateline():
    from shapely.geometry import LineString

    from peartree.synthetic import generate_meter_projected_chunks

    chunks = generate_meter_projected_chunks(LineString([(0, 0), (1000, 0)]),
                                            stop_distance_distribution=250,
                                            from_proj='EPSG:3857', to_proj='EPSG:3857')
    assert [part.length for part in chunks] == [250] * 4
    props = {'stop_distance_distribution': 100000, 'average_speed': 36, 'mode': '3'}
    feature = {
        'type': 'Feature',
        'geometry': {'type': 'LineString', 'coordinates': [[179.9, 0], [-179.9, 0]]},
        'properties': props,
    }
    source = {'type': 'FeatureCollection', 'features': [feature]}
    graph = load_synthetic_network_as_graph(source, wait_time_cost_method=lambda _: 75)
    assert graph.number_of_nodes() == 2 and graph.number_of_edges() == 1
    edge, = list(graph.edges(data=True))
    assert edge[2]['length'] == pytest.approx(2226.39, abs=0.1)
    assert {attrs['boarding_cost'] for _, attrs in graph.nodes(data=True)} == {75.0}
    props['bidirectional'] = 'false'
    with pytest.raises(ValueError, match='Boolean'):
        load_synthetic_network_as_graph(source)
