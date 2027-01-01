import math

import numpy as np
import pytest
from scipy.sparse.csgraph import NegativeCycleError

from graph_analysis import (
    AdjacencyMatrix,
    EdgeDirection,
    WeightMatrix,
)
from graph_analysis.algorithms import (
    KShortestPathFinder,
    LongestPathFinder,
    NearestSourceFinder,
    ShortestPathFinder,
    ShortestPathMethod,
)

from .conftest import random_graph
from .networkx_reference import NetworkxReference


@pytest.mark.parametrize("method", list(ShortestPathMethod), ids=lambda method: method.name)
def test_methods_match_networkx(method: ShortestPathMethod, direction: EdgeDirection) -> None:
    graph = random_graph(60, 240, direction, seed=1)
    reference = NetworkxReference(graph)
    result = ShortestPathFinder(method).find(graph, [0, 5])
    for row, source in enumerate((0, 5)):
        expected = reference.distances(source)
        np.testing.assert_allclose(result.distances[row], expected)
        for target in np.flatnonzero(np.isfinite(expected)).tolist():
            path = result.path(source, target)
            assert path[0] == source and path[-1] == target
            length = float(graph.entries(path[:-1], path[1:]).sum())
            assert math.isclose(length, expected[target], abs_tol=1e-12)


def test_zero_weight_edges_are_paths() -> None:
    graph = WeightMatrix.from_edges(3, [0, 1], [1, 2], [0.0, 0.0])
    np.testing.assert_array_equal(ShortestPathFinder().find(graph, 0).distances, [[0, 0, 0]])


def test_unweighted_counts_edges() -> None:
    graph = WeightMatrix.from_edges(3, [0, 0, 1], [2, 1, 2], [10.0, 1.0, 1.0])
    result = ShortestPathFinder(is_weighted=False).find(graph, 0)
    np.testing.assert_array_equal(result.distances, [[0, 1, 1]])


def test_negative_weights() -> None:
    graph = WeightMatrix.from_edges(3, [0, 0, 1], [1, 2, 2], [2.0, 1.0, -2.0])
    result = ShortestPathFinder(ShortestPathMethod.JOHNSON).find(graph, 0)
    np.testing.assert_array_equal(result.distances, [[0.0, 2.0, 0.0]])
    with pytest.raises(ValueError, match="non-negative"):
        ShortestPathFinder(ShortestPathMethod.DIJKSTRA).find(graph, 0)
    cyclic = WeightMatrix.from_edges(2, [0, 1], [1, 0], [1.0, -2.0])
    with pytest.raises(NegativeCycleError):
        ShortestPathFinder(ShortestPathMethod.BELLMAN_FORD).find(cyclic, 0)


def test_distance_limit() -> None:
    graph = WeightMatrix.from_edges(3, [0, 1], [1, 2], [1.0, 1.0])
    result = ShortestPathFinder(distance_limit=1.5).find(graph, 0)
    np.testing.assert_array_equal(result.distances, [[0.0, 1.0, np.inf]])
    assert result.path(0, 2).size == 0
    with pytest.raises(ValueError, match="Dijkstra"):
        ShortestPathFinder(ShortestPathMethod.JOHNSON, distance_limit=1.0)


def test_nearest_sources() -> None:
    graph = AdjacencyMatrix.from_edges(
        5, [0, 1, 2, 3], [1, 2, 3, 4], direction=EdgeDirection.UNDIRECTED
    )
    result = NearestSourceFinder().find(graph, [0, 4])
    np.testing.assert_array_equal(result.distances, [0, 1, 2, 1, 0])
    assert result.nearest_sources[1] == 0 and result.nearest_sources[3] == 4
    np.testing.assert_array_equal(result.path(1), [0, 1])


def test_nearest_sources_by_edge_count_ignore_the_weights() -> None:
    # Warnings are errors in this suite, so that a warning about the negative weight fails.
    graph = WeightMatrix.from_edges(4, [0, 1, 0], [1, 2, 2], [-1.0, 0.0, 5.0])
    result = NearestSourceFinder(is_weighted=False).find(graph, [0])
    np.testing.assert_array_equal(result.distances, [0.0, 1.0, 1.0, np.inf])
    np.testing.assert_array_equal(result.path(2), [0, 2])
    with pytest.raises(ValueError, match="non-negative weights"):
        NearestSourceFinder().find(graph, [0])


def test_k_shortest_paths_match_networkx() -> None:
    graph = random_graph(30, 120, EdgeDirection.DIRECTED, seed=4)
    result = KShortestPathFinder().find(graph, 0, 7, 5)
    expected = NetworkxReference(graph).k_shortest_lengths(0, 7, 5)
    np.testing.assert_allclose(result.lengths, expected)
    assert result.path_count == len(expected)


def test_k_shortest_paths_with_negative_weights() -> None:
    graph = WeightMatrix.from_edges(4, [0, 0, 1, 2], [1, 2, 3, 3], [1.0, 4.0, -2.0, 1.0])
    paths = KShortestPathFinder().find(graph, 0, 3, 3)
    np.testing.assert_allclose(paths.lengths, [-1.0, 5.0])


def test_shortest_paths_without_sources() -> None:
    empty = ShortestPathFinder().find(AdjacencyMatrix.from_edges(0, [], []))
    assert empty.distances.shape == (0, 0)
    graph = random_graph(10, 20, EdgeDirection.DIRECTED, seed=13)
    assert ShortestPathFinder().find(graph, []).distances.shape == (0, 10)


def test_longest_paths_match_networkx() -> None:
    rng = np.random.default_rng(6)
    ends = np.sort(rng.integers(0, 200, (2, 800)), axis=0)
    is_edge = ends[0] < ends[1]
    names = rng.permutation(200)
    graph = WeightMatrix.from_edges(
        200, names[ends[0, is_edge]], names[ends[1, is_edge]], rng.uniform(1.0, 5.0, is_edge.sum())
    )
    paths = LongestPathFinder().find(graph)
    critical = paths.path()
    assert paths.length == pytest.approx(NetworkxReference(graph).longest_path_length())
    assert graph.entries(critical[:-1], critical[1:]).sum() == pytest.approx(paths.length)


def test_longest_paths_from_chosen_sources() -> None:
    graph = WeightMatrix.from_edges(4, [0, 0, 1, 3], [1, 2, 2, 2], [-1.0, 2.0, 5.0, 9.0])
    paths = LongestPathFinder().find(graph, [0])
    np.testing.assert_array_equal(paths.distances, [0.0, -1.0, 4.0, -np.inf])
    np.testing.assert_array_equal(paths.path(2), [0, 1, 2])
    assert paths.path(3).size == 0
    assert LongestPathFinder(is_weighted=False).find(graph).length == 2.0
    with pytest.raises(ValueError, match="cycle"):
        LongestPathFinder().find(WeightMatrix.from_edges(2, [0, 1], [1, 0], [1.0, 2.0]))
