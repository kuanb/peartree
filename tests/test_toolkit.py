import os

import networkx as nx
import pytest
from peartree.paths import get_representative_feed, load_feed_as_graph
from peartree.toolkit import coalesce, reproject, simplify_graph


def fixture(filename):
    return os.path.join(os.path.dirname(__file__), 'fixtures', filename)


def _dict_equal(got, want):
    all_valid = True
    for key in want:
        if not got[key] == want[key]:
            all_valid = False

    return all_valid


def test_feed_to_graph_plot():
    # Create a simple graph
    G = nx.Graph(crs={'init': 'epsg:4326', 'no_defs': True})

    # And add two nodes to it
    G.add_node('a', x=-122.2729918, y=37.7688136)
    G.add_node('b', x=-122.2711039, y=37.7660709)

    # Now, reproject the graph to the default 2163 epsg
    G2 = reproject(G)

    # Now make sure the projection has been retained during simplification
    assert 'crs' in G.graph
    assert G.graph['crs']['init'] == 'epsg:4326'
    assert 'crs' in G2.graph
    assert G2.graph['crs'] == 'EPSG:2163'

    # Extract the x and y values of the reproject nodes
    xs = []
    ys = []
    for _, node in G2.nodes(data=True):
        xs.append(node['x'])
        ys.append(node['y'])

    # TODO: Can we improve how this is assessed? Seems like G.nodes()
    #       does not return nodes in same order in Py 3.6 as in 3.5
    expected_xs = [-1932968.345, -1932884.818]
    for x in xs:
        a = (x == pytest.approx(expected_xs[0], abs=0.01))
        b = (x == pytest.approx(expected_xs[1], abs=0.01))
        assert (a or b)

    expected_ys = [-543020.339, -543361.855]
    for y in ys:
        a = (y == pytest.approx(expected_ys[0], abs=0.01))
        b = (y == pytest.approx(expected_ys[1], abs=0.01))
        assert (a or b)


def test_coalesce_operation():
    def method_a(x):
        return x.mean()

    def method_b(x):
        return x.max()

    for method, val in [
        (method_a, (10 + 50 + 100) / 3),
        (method_b, 100),
    ]:
        # Create a simple graph
        G = nx.MultiDiGraph(
            crs={'init': 'epsg:4326', 'no_defs': True},
            name='foo')

        # And add two nodes to it
        G.add_node('a',
                   x=-122.2729918, y=37.7688136,
                   modes=['3'],
                   boarding_cost=10)
        G.add_node('b',
                   x=-122.2711039, y=37.7660709,
                   modes=['3'],
                   boarding_cost=15)
        G.add_node('c',
                   x=-122.2711038, y=37.7660708,
                   modes=['1', '3'],
                   boarding_cost=12)

        G.add_edge('a', 'b', length=10, mode='transit')
        G.add_edge('b', 'c', length=1, mode='walk')

        # Also add a node, and edge that is a more expensive variant
        # of effectively the same edge
        G.add_node('b_alt',
                   x=-122.2711039, y=37.7660709,
                   modes=['3'],
                   boarding_cost=13.5)

        G.add_edge('a', 'b_alt', length=100, mode='transit')

        # Both parallel edges contribute to the explicitly requested reducer.
        G.add_edge('a', 'b_alt', length=50, mode='transit')

        G2 = reproject(G)
        G2c = coalesce(G2, 200, edge_summary_method=method)

        # Same akward situation as before, where edges are returned in
        # different order between Py 3.5 and 3.6
        for _, node in G2c.nodes(data=True):
            ref_node_a = {
                'x': -1933000,
                'y': -543000,
                'modes': ['3'],
                'boarding_cost': 10.0}
            a = _dict_equal(node, ref_node_a)

            ref_node_b = {
                'x': -1932800,
                'y': -543400,
                'modes': ['1', '3'],
                'boarding_cost': 13.5}
            b = _dict_equal(node, ref_node_b)

            assert (a or b)

        all_edges = list(G2c.edges(data=True))
        assert len(all_edges) == 1

        # Make sure that the one edge came out as expected
        assert _dict_equal(
            all_edges[0][2],
            {'length': val, 'mode': 'transit'})


def test_simplify_graph():
    path = fixture('samtrans-2017-11-28.zip')
    feed = get_representative_feed(path)

    # Shorter amount of time to speed up the test
    start = 7 * 60 * 60
    end = 8 * 60 * 60
    G = load_feed_as_graph(feed, start, end, name='foobar')

    # Run simplification
    Gs = simplify_graph(G)

    assert len(Gs) < len(G)
    assert any('geometry' in data for _, _, data in Gs.edges(data=True))
    for origin in list(Gs)[:20]:
        before = nx.single_source_dijkstra_path_length(G, origin, weight='length')
        after = nx.single_source_dijkstra_path_length(Gs, origin, weight='length')
        assert after == pytest.approx({stop: cost for stop, cost in before.items() if stop in Gs})


def test_simplification_preserves_sparse_parallel_edges_and_cycles():
    from peartree.convert import convert_to_digraph

    graph = nx.MultiDiGraph()
    graph.add_edge('A', 'B', key=7, length=60, mode='transit')
    graph.add_edge('A', 'B', key=8, length=300, mode='transit')
    graph.add_edge('A', 'B', key=11, length=100, mode='walk')
    graph.add_edge('B', 'C', key='a', length=40, mode='transit')
    graph.add_edge('C', 'D', key='b', length=20, mode='transit')
    graph.add_edges_from((u, v, {'length': 100, 'mode': 'transit'})
                         for u, v in [('X', 'Y'), ('Y', 'Z'), ('Z', 'X')])
    graph.add_node('isolated')
    simplified = simplify_graph(graph)
    assert set(simplified['A']['B']) == {7, 8, 11}
    assert simplified['B']['D'][0]['length'] == 60
    assert not nx.has_path(simplified, 'D', 'B')
    assert {'X', 'Y', 'Z', 'isolated'} <= set(simplified)
    assert convert_to_digraph(graph)['A']['B']['length'] == 60
