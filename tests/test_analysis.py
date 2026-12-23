import networkx as nx
import numpy as np
import pytest

from peartree.analysis import compile_graph


@pytest.fixture
def graph():
    result = nx.MultiDiGraph(name="directed")
    result.add_nodes_from(["001", "002", "003", "unused"])
    result.add_edge("001", "002", key="walk", length=0, mode="walk")
    result.add_edge("001", "002", key="bus", length=15, mode="transit")
    result.add_edge("002", "003", length=600)
    return result


@pytest.mark.parametrize("backend", ["networkx", "scipy"])
def test_matrices_follow_direction_costs_and_requested_labels(graph, backend):
    if backend == "scipy":
        pytest.importorskip("scipy")
    compiled = compile_graph(graph, backend=backend)
    graph.remove_node("002")
    sources = ["003", "001", "unused", "001"]
    targets = ["003", "002", "unused", "001"]
    matrix = compiled.distance_matrix(sources=sources, targets=targets, cutoff=600, batch_size=2)
    assert matrix.sources == tuple(sources)
    assert matrix.targets == tuple(targets)
    np.testing.assert_array_equal(matrix.seconds, [
        [0, np.inf, np.inf, np.inf],
        [600, 0, np.inf, 0],
        [np.inf, np.inf, 0, np.inf],
        [600, 0, np.inf, 0],
    ])
    blocks = list(compiled.iter_distance_matrices(
        sources=sources, targets=targets, cutoff=600, batch_size=3))
    assert [block.sources for block in blocks] == [tuple(sources[:3]), tuple(sources[3:])]
    np.testing.assert_array_equal(np.vstack([block.seconds for block in blocks]), matrix.seconds)
    assert compiled.nearest_distances(["001", "unused"], cutoff=599) == {
        "001": 0.0, "002": 0.0, "unused": 0.0,
    }
    assert compiled.nearest_distances(["001", "002"], targets=["003"], cutoff=600) == {"003": 600.0}
    assert compiled.distance_matrix(sources=[]).seconds.shape == (0, 4)
    assert compiled.distance_matrix(targets=[]).seconds.shape == (4, 0)
    with pytest.raises(KeyError):
        compiled.distance_matrix(sources=["unknown"])


def test_centrality_matches_directed_networkx(graph):
    pytest.importorskip("scipy")
    compiled = compile_graph(graph, backend="scipy")
    assert compiled.closeness_centrality(batch_size=1) == pytest.approx(
        nx.closeness_centrality(graph, distance="length"))


def test_rustworkx_copy_preserves_attributes_and_matches_betweenness(graph):
    pytest.importorskip("rustworkx")
    graph.nodes["001"]["feed"] = "AC"
    compiled = compile_graph(graph, backend="networkx")
    native = compiled.to_rustworkx()
    assert native.attrs["name"] == "directed"
    assert native[0] == ("001", {"feed": "AC"})
    assert native.get_all_edge_data(0, 1) == [
        ("bus", {"length": 15.0, "mode": "transit"}),
        ("walk", {"length": 0.0, "mode": "walk"}),
    ]
    for endpoints in (False, True):
        assert compiled.betweenness_centrality(backend="rustworkx", endpoints=endpoints) == pytest.approx(
            nx.betweenness_centrality(graph, endpoints=endpoints))


@pytest.mark.parametrize("cost", [None, np.nan, np.inf, -1])
def test_invalid_costs_raise_before_running_algorithms(graph, cost):
    graph["001"]["002"]["walk"]["length"] = cost
    with pytest.raises(ValueError, match="cost"):
        compile_graph(graph)
