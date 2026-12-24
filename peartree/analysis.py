"""Optional acceleration for static NetworkX graph analysis."""

from dataclasses import dataclass
from importlib import import_module
from math import isfinite
from operator import index

import networkx as nx
import numpy as np


def _optional_library(name, extra, *, required):
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        if required:
            raise ImportError(f"Install peartree[{extra}] to use {name} graph analysis.") from exc
        return None


def _cutoff_seconds(cutoff):
    if cutoff is None:
        return np.inf
    limit = float(cutoff)
    if not isfinite(limit) or limit < 0:
        raise ValueError("cutoff must be a finite nonnegative number of seconds.")
    return limit


def _batch_rows(batch_size):
    size = index(batch_size)
    if size < 1:
        raise ValueError("batch_size must be positive.")
    return size


@dataclass(frozen=True)
class DistanceMatrix:
    """Seconds indexed by source rows and target columns. Unreachable entries are inf."""

    sources: tuple
    targets: tuple
    seconds: np.ndarray


class CompiledGraph:
    """A structural snapshot of a graph with finite nonnegative edge costs.

    Topology and scalar weights are copied on construction. Other attributes
    use standard NetworkX shallow-copy semantics.
    """

    def __init__(self, graph, *, weight="length", backend="auto"):
        if backend not in ("auto", "scipy", "networkx"):
            raise ValueError("backend must be 'auto', 'scipy', or 'networkx'.")
        if not graph.is_directed():
            raise TypeError("Graph analysis requires a directed graph.")
        self._graph = nx.MultiDiGraph(graph)
        self._nodes = tuple(self._graph)
        self._positions = {node: i for i, node in enumerate(self._nodes)}
        self._weight = weight
        self._topology = None
        for u, v, key, data in self._graph.edges(keys=True, data=True):
            try:
                cost = float(data[weight])
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Edge {(u, v, key)!r} needs a numeric {weight!r} cost.") from exc
            if not isfinite(cost) or cost < 0:
                raise ValueError(f"Edge {(u, v, key)!r} needs a finite nonnegative cost.")
            data[weight] = cost

        scipy = None if backend == "networkx" else _optional_library(
            "scipy", "analysis", required=backend == "scipy")
        self._csr = self._adjacency() if scipy is not None else None

    @property
    def nodes(self):
        """Original node IDs in matrix order."""
        return self._nodes

    @property
    def backend(self):
        """The backend used for weighted distances."""
        return "scipy" if self._csr is not None else "networkx"

    def _adjacency(self):
        from scipy.sparse import csr_matrix

        costs = {}
        for u, v, data in self._graph.edges(data=True):
            pair = self._positions[u], self._positions[v]
            costs[pair] = min(costs.get(pair, np.inf), data[self._weight])
        rows, columns = zip(*costs) if costs else ((), ())
        shape = (len(self.nodes), len(self.nodes))
        return csr_matrix((list(costs.values()), (rows, columns)), shape=shape, dtype=float)

    def _select(self, nodes):
        labels = self.nodes if nodes is None else tuple(nodes)
        return labels, np.fromiter((self._positions[node] for node in labels), dtype=np.intp)

    def _blocks(self, sources, source_indices, target_indices, limit, batch_size):
        if self._csr is not None:
            from scipy.sparse.csgraph import dijkstra

        for first in range(0, len(sources), batch_size):
            last = first + batch_size
            if not len(target_indices):
                yield np.empty((len(sources[first:last]), 0))
            elif self._csr is not None:
                block = dijkstra(self._csr, indices=source_indices[first:last], limit=limit)
                yield block[:, target_indices]
            else:
                targets = tuple(self.nodes[i] for i in target_indices)
                rows = []
                for source in sources[first:last]:
                    lengths = nx.single_source_dijkstra_path_length(
                        self._graph, source, cutoff=limit, weight=self._weight)
                    rows.append([lengths.get(target, np.inf) for target in targets])
                yield np.asarray(rows)

    def iter_distance_matrices(self, *, sources=None, targets=None, cutoff=None, batch_size=128):
        """Yield source batches with ordered IDs and bounded working memory."""
        sources, source_indices = self._select(sources)
        targets, target_indices = self._select(targets)
        limit = _cutoff_seconds(cutoff)
        batch_size = _batch_rows(batch_size)
        blocks = self._blocks(sources, source_indices, target_indices, limit, batch_size)
        for first, block in zip(range(0, len(sources), batch_size), blocks):
            yield DistanceMatrix(sources[first:first + batch_size], targets, block)

    def distance_matrix(self, *, sources=None, targets=None, cutoff=None, batch_size=128):
        """Materialize distances and original node IDs for selected sources and targets."""
        sources, source_indices = self._select(sources)
        targets, target_indices = self._select(targets)
        limit = _cutoff_seconds(cutoff)
        batch_size = _batch_rows(batch_size)
        seconds = np.empty((len(sources), len(targets)))
        blocks = self._blocks(sources, source_indices, target_indices, limit, batch_size)
        for first, block in zip(range(0, len(sources), batch_size), blocks):
            seconds[first:first + batch_size] = block
        return DistanceMatrix(sources, targets, seconds)

    def nearest_distances(self, sources, *, targets=None, cutoff=None):
        """Return the minimum distance from any source to each reachable target."""
        sources, source_indices = self._select(sources)
        targets, target_indices = self._select(targets)
        limit = _cutoff_seconds(cutoff)
        if not sources or not targets:
            return {}
        if self._csr is None:
            lengths = nx.multi_source_dijkstra_path_length(
                self._graph, sources, cutoff=limit, weight=self._weight)
            return {node: lengths[node] for node in targets if node in lengths}

        from scipy.sparse.csgraph import dijkstra

        lengths = dijkstra(self._csr, indices=source_indices, limit=limit, min_only=True)
        selected = lengths[target_indices]
        return {targets[i]: float(selected[i]) for i in np.flatnonzero(np.isfinite(selected))}

    def closeness_centrality(self, *, batch_size=128):
        """Travel-time-weighted inbound closeness with the NetworkX reachability correction."""
        batch_size = _batch_rows(batch_size)
        size = len(self.nodes)
        if size < 2:
            return dict.fromkeys(self.nodes, 0.0)
        if self._csr is None:
            return nx.closeness_centrality(self._graph, distance=self._weight, wf_improved=True)

        from scipy.sparse.csgraph import dijkstra

        reverse = self._csr.T.tocsr()
        scores = np.zeros(size)
        for first in range(0, size, batch_size):
            last = min(first + batch_size, size)
            distances = dijkstra(reverse, indices=np.arange(first, last))
            reachable = np.isfinite(distances)
            others = reachable.sum(axis=1) - 1
            totals = distances.sum(axis=1, where=reachable)
            np.divide(others ** 2, (size - 1) * totals, out=scores[first:last], where=totals > 0)
        return dict(zip(self.nodes, scores.tolist()))

    def betweenness_centrality(self, *, backend="auto", normalized=True, endpoints=False):
        """Exact unweighted node betweenness with NetworkX's neighbor semantics."""
        if backend not in ("auto", "rustworkx", "networkx"):
            raise ValueError("backend must be 'auto', 'rustworkx', or 'networkx'.")
        rustworkx = None if backend == "networkx" else _optional_library(
            "rustworkx", "analysis-rust", required=backend == "rustworkx")
        if rustworkx is None:
            return nx.betweenness_centrality(
                self._graph, normalized=normalized, endpoints=endpoints)
        if self._topology is None:
            topology = rustworkx.PyDiGraph(multigraph=False)
            topology.add_nodes_from(self.nodes)
            topology.add_edges_from_no_data(
                [(self._positions[u], self._positions[v]) for u, v in self._graph.edges()])
            self._topology = topology
        scores = rustworkx.digraph_betweenness_centrality(
            self._topology, normalized=normalized, endpoints=endpoints)
        return {node: scores[i] for i, node in enumerate(self.nodes)}

    def to_rustworkx(self):
        """Copy into a directed multigraph with (node ID, attrs) and (edge key, attrs) payloads."""
        rustworkx = _optional_library("rustworkx", "analysis-rust", required=True)
        native = rustworkx.PyDiGraph(multigraph=True, attrs=dict(self._graph.graph))
        native.add_nodes_from([(node, dict(self._graph.nodes[node])) for node in self.nodes])
        native.add_edges_from([
            (self._positions[u], self._positions[v], (key, dict(data)))
            for u, v, key, data in self._graph.edges(keys=True, data=True)
        ])
        return native


def compile_graph(graph, *, weight="length", backend="auto"):
    """Snapshot a Peartree graph once and reuse it for static graph analysis."""
    return CompiledGraph(graph, weight=weight, backend=backend)
