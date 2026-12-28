import numpy as np
import pytest

from graph_analysis import (
    AdjacencyMatrix,
    EdgeDirection,
)
from graph_analysis.algorithms import (
    BiconnectivityFinder,
    BiconnectivityMethod,
    ComponentFinder,
    ConnectionType,
    GraphTraverser,
    TopologicalSorter,
    TraversalOrder,
)

from .conftest import random_graph
from .networkx_reference import NetworkxReference


def test_breadth_and_depth_first() -> None:
    graph = AdjacencyMatrix.from_edges(6, [0, 0, 1, 2, 3], [1, 2, 3, 3, 4])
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
    graph = AdjacencyMatrix.from_edges(200, sources[forward], targets[forward])
    order = TopologicalSorter().sort(graph)
    position = np.empty(200, dtype=np.intp)
    position[order] = np.arange(200)
    edges = graph.edges()
    assert np.all(position[edges.sources] < position[edges.targets])
    levels = TopologicalSorter().levels(graph)
    assert np.all(levels[edges.sources] < levels[edges.targets])


@pytest.mark.parametrize("batch", [1, 8, 1_000_000])
def test_topological_levels_with_any_batch_size(batch: int) -> None:
    rng = np.random.default_rng(1)
    sources = rng.integers(0, 300, 900)
    targets = rng.integers(0, 300, 900)
    forward = sources < targets
    permutation = rng.permutation(300)
    graph = AdjacencyMatrix.from_edges(
        300, permutation[sources[forward]], permutation[targets[forward]]
    )
    levels = TopologicalSorter(minimum_batch_size=batch).levels(graph)
    np.testing.assert_array_equal(levels, NetworkxReference(graph).topological_levels())
    with pytest.raises(ValueError, match="cycle"):
        TopologicalSorter(minimum_batch_size=batch).levels(
            AdjacencyMatrix.from_edges(4, [0, 1, 2, 3], [1, 2, 3, 1])
        )


def test_topological_levels_of_a_long_path_are_fast() -> None:
    size = 200_000
    nodes = np.arange(size - 1)
    levels = TopologicalSorter().levels(AdjacencyMatrix.from_edges(size, nodes, nodes + 1))
    np.testing.assert_array_equal(levels, np.arange(size))


def test_topological_sort_rejects_cycles() -> None:
    with pytest.raises(ValueError, match="cycle"):
        TopologicalSorter().sort(AdjacencyMatrix.from_edges(2, [0, 1], [1, 0]))
    with pytest.raises(ValueError, match="cycle"):
        TopologicalSorter().sort(
            AdjacencyMatrix.from_edges(2, [0], [1], direction=EdgeDirection.UNDIRECTED)
        )


def test_components() -> None:
    graph = AdjacencyMatrix.from_edges(6, [0, 1, 2, 3], [1, 2, 0, 4])
    strong = ComponentFinder(ConnectionType.STRONG).find(graph)
    assert strong.count == 4
    assert strong.labels[0] == strong.labels[1] == strong.labels[2]
    weak = ComponentFinder(ConnectionType.WEAK).find(graph)
    assert weak.count == 3
    np.testing.assert_array_equal(sorted(weak.sizes), [1, 2, 3])
    np.testing.assert_array_equal(weak.largest(), [0, 1, 2])
    assert not weak.is_connected


@pytest.mark.parametrize("seed", [35, 36, 37])
def test_bridges_and_articulation_points_match_networkx(seed: int) -> None:
    graph = random_graph(120, 150, EdgeDirection.UNDIRECTED, seed=seed)
    reference = NetworkxReference(graph)
    result = BiconnectivityFinder().find(graph)
    found = list(zip(result.bridges.sources.tolist(), result.bridges.targets.tolist(), strict=True))
    assert found == reference.bridges()
    other = BiconnectivityFinder(BiconnectivityMethod.IGRAPH).find(graph)
    np.testing.assert_array_equal(other.articulation_points, result.articulation_points)
    np.testing.assert_array_equal(other.bridges.sources, result.bridges.sources)
    np.testing.assert_array_equal(other.bridges.targets, result.bridges.targets)
    np.testing.assert_array_equal(other.bridges.weights, result.bridges.weights)
    assert result.articulation_points.tolist() == reference.articulation_points()


def test_biconnectivity_refuses_directed_graphs() -> None:
    with pytest.raises(ValueError, match="undirected"):
        BiconnectivityFinder().find(AdjacencyMatrix.from_edges(3, [0, 1], [1, 2]))


def test_biconnectivity_on_empty_graph() -> None:
    graph = AdjacencyMatrix.from_edges(0, [], [], direction=EdgeDirection.UNDIRECTED)
    assert BiconnectivityFinder().find(graph).articulation_points.shape == (0,)
