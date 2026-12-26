import numpy as np
import pytest

from graph_analysis import EdgeDirection, Graph
from graph_analysis.algorithms import (
    ComponentFinder,
    ConnectionType,
    GraphTraverser,
    TopologicalSorter,
    TraversalOrder,
)


def test_breadth_and_depth_first() -> None:
    graph = Graph.from_edges(6, [0, 0, 1, 2, 3], [1, 2, 3, 3, 4])
    breadth = GraphTraverser(TraversalOrder.BREADTH_FIRST).traverse(graph, 0)
    np.testing.assert_array_equal(breadth.order, [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(breadth.path(4), [0, 1, 3, 4])
    assert breadth.path(5).size == 0
    depth = GraphTraverser(TraversalOrder.DEPTH_FIRST).traverse(graph, 0)
    np.testing.assert_array_equal(depth.order, [0, 1, 3, 4, 2])


def test_topological_order_respects_every_edge() -> None:
    rng = np.random.default_rng(0)
    sources = rng.integers(0, 200, 800)
    targets = rng.integers(0, 200, 800)
    forward = sources < targets
    graph = Graph.from_edges(200, sources[forward], targets[forward])
    order = TopologicalSorter().sort(graph)
    position = np.empty(200, dtype=np.intp)
    position[order] = np.arange(200)
    edges = graph.edges()
    assert np.all(position[edges.sources] < position[edges.targets])
    levels = TopologicalSorter().levels(graph)
    assert np.all(levels[edges.sources] < levels[edges.targets])


def test_topological_sort_rejects_cycles_and_undirected() -> None:
    with pytest.raises(ValueError, match="cycle"):
        TopologicalSorter().sort(Graph.from_edges(2, [0, 1], [1, 0]))
    with pytest.raises(ValueError, match="directed"):
        TopologicalSorter().sort(Graph.from_edges(2, [0], [1], direction=EdgeDirection.UNDIRECTED))


def test_components() -> None:
    graph = Graph.from_edges(6, [0, 1, 2, 3], [1, 2, 0, 4])
    strong = ComponentFinder(ConnectionType.STRONG).find(graph)
    assert strong.count == 4
    assert strong.labels[0] == strong.labels[1] == strong.labels[2]
    weak = ComponentFinder(ConnectionType.WEAK).find(graph)
    assert weak.count == 3
    np.testing.assert_array_equal(sorted(weak.sizes), [1, 2, 3])
    np.testing.assert_array_equal(weak.largest(), [0, 1, 2])
    assert not weak.is_connected
