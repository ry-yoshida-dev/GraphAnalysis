import numpy as np
import pytest

from graph_analysis import (
    AdjacencyMatrix,
    EdgeDirection,
)
from graph_analysis.metrics import ClusteringCoefficient, CoreNumber, TriangleCount

from .conftest import random_graph
from .networkx_reference import NetworkxReference


@pytest.mark.parametrize("budget", [1, 50, 10_000_000])
def test_triangles_match_networkx(budget: int) -> None:
    graph = random_graph(80, 500, EdgeDirection.UNDIRECTED, seed=30)
    counts = TriangleCount(max_block_wedge_count=budget).compute(graph)
    np.testing.assert_array_equal(counts, NetworkxReference(graph).triangles())


def test_clustering_matches_networkx() -> None:
    graph = random_graph(80, 400, EdgeDirection.UNDIRECTED, seed=31)
    local, average, transitivity = NetworkxReference(graph).clustering()
    coefficient = ClusteringCoefficient()
    np.testing.assert_allclose(coefficient.compute(graph), local, atol=1e-12)
    assert coefficient.average(graph) == pytest.approx(average, abs=1e-12)
    assert coefficient.transitivity(graph) == pytest.approx(transitivity, abs=1e-12)


@pytest.mark.parametrize("seed", [32, 33, 34])
def test_core_numbers_match_networkx(seed: int) -> None:
    graph = random_graph(150, 600, EdgeDirection.UNDIRECTED, seed=seed)
    np.testing.assert_array_equal(
        CoreNumber().compute(graph), NetworkxReference(graph).core_numbers()
    )


def test_structure_refuses_directed_graphs() -> None:
    graph = AdjacencyMatrix.from_edges(3, [0, 1], [1, 2])
    with pytest.raises(ValueError, match="undirected"):
        TriangleCount().compute(graph)
    with pytest.raises(ValueError, match="undirected"):
        CoreNumber().compute(graph)


def test_structure_on_empty_graph() -> None:
    graph = AdjacencyMatrix.from_edges(0, [], [], direction=EdgeDirection.UNDIRECTED)
    assert TriangleCount().compute(graph).shape == (0,)
    assert CoreNumber().compute(graph).shape == (0,)
    assert ClusteringCoefficient().average(graph) == 0.0


def test_triangles_of_a_star_are_fast_and_zero() -> None:
    node_count = 200_000
    hub = np.zeros(node_count - 1, dtype=np.intp)
    star = AdjacencyMatrix.from_edges(
        node_count, hub, np.arange(1, node_count), direction=EdgeDirection.UNDIRECTED
    )
    assert TriangleCount().total(star) == 0


def test_triangles_of_a_complete_graph() -> None:
    nodes = np.arange(30)
    sources, targets = np.triu_indices(30, 1)
    complete = AdjacencyMatrix.from_edges(30, sources, targets, direction=EdgeDirection.UNDIRECTED)
    np.testing.assert_array_equal(TriangleCount().compute(complete), np.full(30, 29 * 28 // 2))
    assert nodes.size == 30


@pytest.mark.parametrize("batch", [1, 8, 1_000_000])
def test_core_numbers_with_any_batch_size_match_networkx(batch: int) -> None:
    graph = random_graph(300, 1200, EdgeDirection.UNDIRECTED, seed=35)
    np.testing.assert_array_equal(
        CoreNumber(minimum_batch_size=batch).compute(graph), NetworkxReference(graph).core_numbers()
    )


def test_core_numbers_of_a_long_path_are_fast() -> None:
    size = 200_000
    nodes = np.arange(size - 1)
    path = AdjacencyMatrix.from_edges(size, nodes, nodes + 1, direction=EdgeDirection.UNDIRECTED)
    np.testing.assert_array_equal(CoreNumber().compute(path), np.ones(size))
    with pytest.raises(ValueError, match="minimum_batch_size"):
        CoreNumber(minimum_batch_size=0)
