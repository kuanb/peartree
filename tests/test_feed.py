from datetime import date
from pathlib import Path
from zipfile import ZipFile

import pytest

from peartree import get_representative_feed, load_feed_as_graph
from peartree.feed import InvalidGTFS, load_service_day


TINY_FEED = Path(__file__).parent / 'fixtures' / 'tiny_gtfs.zip'


def unpack_fixture(tmp_path):
    with ZipFile(TINY_FEED) as archive:
        archive.extractall(tmp_path)
    return tmp_path


def test_busiest_service_day_and_id_types():
    feed, day, trip_count = load_service_day(TINY_FEED)
    assert day == date(2025, 1, 6)
    assert trip_count == 2
    assert set(feed.trips.service_id) == {'01'}
    assert set(feed.trips.trip_id) == {'001', '002'}
    assert set(feed.routes.route_id) == {'01'}
    assert set(feed.stop_times.stop_id) == {'001', '002', '003'}
    assert feed.stop_times.departure_time.iloc[0] == 6 * 3600 + 55 * 60


def test_service_exception_beyond_midnight():
    feed = get_representative_feed(TINY_FEED, service_date='2025-01-08')
    assert set(feed.trips.service_id) == {'02'}
    assert feed.stop_times.departure_time.tolist() == [86460, 86550]
    graph = load_feed_as_graph(feed, 86400, 86600, name='tiny')
    assert set(graph.edges()) == {('tiny_004', 'tiny_003')}
    assert graph['tiny_004']['tiny_003'][0]['length'] == 90
    assert graph.nodes['tiny_004']['boarding_cost'] == 1800


def test_calendar_dates_only(tmp_path):
    folder = unpack_fixture(tmp_path)
    (folder / 'calendar.txt').unlink()
    assert set(get_representative_feed(folder).trips.service_id) == {'02'}
    with pytest.raises(InvalidGTFS, match='2025-01-06'):
        get_representative_feed(folder, service_date=date(2025, 1, 6))


def test_missing_table(tmp_path):
    folder = unpack_fixture(tmp_path)
    (folder / 'stop_times.txt').unlink()
    feed = get_representative_feed(folder)
    with pytest.raises(InvalidGTFS, match='stop_times.txt'):
        load_feed_as_graph(feed, 7 * 3600, 8 * 3600)


def test_frequency_for_selected_services_only(tmp_path):
    folder = unpack_fixture(tmp_path)
    (folder / 'frequencies.txt').write_text(
        'trip_id,start_time,end_time,headway_secs\n'
        '003,24:00:00,25:00:00,600\n',
        encoding='utf-8',
    )
    assert get_representative_feed(folder).frequencies.empty
    exception = get_representative_feed(folder, service_date='2025-01-08')
    with pytest.raises(InvalidGTFS, match='frequencies.txt'):
        load_feed_as_graph(exception, 86400, 86600)


def test_crossing_trip_is_interpolated_before_timing_edges():
    feed = get_representative_feed(TINY_FEED)
    graph = load_feed_as_graph(feed, 7 * 3600, 7 * 3600 + 600, name='tiny')
    assert {
        (source, target): edge['length'] for source, target, edge in graph.edges(data=True)
    } == {('tiny_001', 'tiny_002'): 600, ('tiny_002', 'tiny_003'): 600}
    assert all(data['boarding_cost'] == 1800 for _, data in graph.nodes(data=True))
    no_interpolation = load_feed_as_graph(
        feed, 7 * 3600, 7 * 3600 + 600, name='tiny', interpolate_times=False)
    assert set(no_interpolation.edges()) == {('tiny_001', 'tiny_002')}


def test_walk_transfers_are_symmetric_and_order_independent():
    import networkx as nx

    def combine(names):
        graph = nx.MultiDiGraph(crs='EPSG:3857')
        for name in names:
            returned = load_feed_as_graph(get_representative_feed(TINY_FEED),
                                          25200, 25800, name=name, existing_graph=graph)
            assert graph is returned
        return graph

    a = combine(['a', 'b'])
    b = combine(['b', 'a'])
    def walks(graph):
        return {(u, v): data['length'] for u, v, data in graph.edges(data=True) if data.get('transfer')}

    assert walks(a) == pytest.approx(walks(b))
    assert len(walks(a)) == 6
    assert all(walks(a)[u, v] == pytest.approx(walks(a)[v, u]) for u, v in walks(a))
    assert a.nodes['a_001']['feed'] == 'a'
    assert a.nodes['a_001']['stop_id'] == '001'
    assert abs(a.nodes['a_001']['x']) > 13_000_000


def test_walk_index_matches_wrapped_and_coincident_distances():
    import networkx as nx
    import pandas as pd

    from peartree.graph import generate_cross_feed_edges
    from peartree.toolkit import great_circle_vec

    graph = nx.MultiDiGraph(crs='EPSG:4326')
    for node, lon in [('same', 179.9995), ('across', -179.9995), ('far', -170), ('exempt', 179.9995)]:
        graph.add_node(node, x=lon, y=0)
    stops = pd.DataFrame([('a', 0, 179.9995)], columns=['stop_id', 'stop_lat', 'stop_lon'])
    distance = great_circle_vec(0, 179.9995, 0, -179.9995)
    result = generate_cross_feed_edges(graph, 'tiny', stops, ['exempt'], distance + 1e-8)
    assert dict(zip(result.to_node, result.distance)) == pytest.approx({'same': 0, 'across': distance})
    boundary = generate_cross_feed_edges(graph, 'tiny', stops, ['exempt'], distance)
    assert boundary.to_node.tolist() == ['same']
    empty = generate_cross_feed_edges(nx.MultiDiGraph(), 'a', stops, [], 10)
    assert list(empty) == list(result)


def test_ids_that_look_like_pandas_missing_values_are_preserved(tmp_path):
    folder = unpack_fixture(tmp_path)
    for table in ('calendar.txt', 'calendar_dates.txt'):
        source = folder / table
        source.write_text(source.read_text().replace('01,', 'NA,'), encoding='utf-8')
    trips = folder / 'trips.txt'
    trips.write_text(trips.read_text().replace('01,01,', '01,NA,'), encoding='utf-8')
    feed = get_representative_feed(folder)
    assert set(feed.trips.service_id) == {'NA'}
    assert set(feed.stop_times.stop_id) == {'001', '002', '003'}
