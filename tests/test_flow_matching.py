import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from graph_analysis import (
    AdjacencyMatrix,
    BiadjacencyMatrix,
    EdgeDirection,
    WeightMatrix,
)
from graph_analysis.algorithms import (
    BipartiteMatcher,
    BipartiteMatchingObjective,
    MaximumFlowMethod,
    MaximumFlowSolver,
)

from .networkx_reference import NetworkxReference


@pytest.mark.parametrize("method", list(MaximumFlowMethod), ids=lambda method: method.name)
def test_maximum_flow_matches_networkx(method: MaximumFlowMethod, direction: EdgeDirection) -> None:
    rng = np.random.default_rng(5)
    graph = WeightMatrix.from_edges(
        120,
        rng.integers(0, 120, 900),
        rng.integers(0, 120, 900),
        rng.integers(0, 20, 900),
        direction,
    )
    expected = NetworkxReference(graph).maximum_flow(0, 1)
    result = MaximumFlowSolver(method).solve(graph, 0, 1)
    assert result.value == expected
    assert result.cut_edges.weights.sum() == expected
    assert result.is_source_side[0] and result.is_sink_side[1]
    flow = result.flow_matrix.toarray()
    outflow = flow.sum(axis=1) - flow.sum(axis=0)
    assert outflow[0] == expected
    assert np.all(result.flow_matrix.toarray() <= graph.to_dense() + 1e-12)


def test_maximum_flow_rejects_fractional_capacities() -> None:
    with pytest.raises(ValueError, match="integers"):
        MaximumFlowSolver().solve(WeightMatrix.from_edges(2, [0], [1], [0.5]), 0, 1)
    with pytest.raises(ValueError, match="differ"):
        MaximumFlowSolver().solve(AdjacencyMatrix.from_edges(2, [0], [1]), 0, 0)


def bipartite_case(
    seed: int,
) -> tuple[BiadjacencyMatrix, np.ndarray[tuple[int, int], np.dtype[np.float64]]]:
    rng = np.random.default_rng(seed)
    weights = np.round(rng.normal(size=(20, 30)), 2)
    weights[rng.random((20, 30)) < 0.6] = np.nan
    weights[0, 0] = 0.0
    lefts, rights = np.nonzero(~np.isnan(weights))
    graph = BiadjacencyMatrix.from_edges(20, 30, lefts, rights, weights[lefts, rights])
    return graph, weights


def test_full_matchings_match_linear_sum_assignment() -> None:
    graph, weights = bipartite_case(2)
    forbidden = 1e9
    for objective, sign in [
        (BipartiteMatchingObjective.MINIMUM_WEIGHT_FULL, 1.0),
        (BipartiteMatchingObjective.MAXIMUM_WEIGHT_FULL, -1.0),
    ]:
        rows, columns = linear_sum_assignment(
            np.where(np.isnan(weights), forbidden, sign * weights)
        )
        matching = BipartiteMatcher(objective).match(graph)
        assert matching.size == 20
        assert matching.total_weight == pytest.approx(weights[rows, columns].sum())
        lefts, rights = matching.pairs()
        np.testing.assert_array_equal(matching.right_matches[rights], lefts)


def test_maximum_weight_and_cardinality_match_networkx() -> None:
    graph, weights = bipartite_case(3)
    expected_weight, expected_size = NetworkxReference.bipartite_optima(weights)
    matching = BipartiteMatcher(BipartiteMatchingObjective.MAXIMUM_WEIGHT).match(graph)
    assert matching.total_weight == pytest.approx(expected_weight)
    cardinality = BipartiteMatcher(BipartiteMatchingObjective.MAXIMUM_CARDINALITY).match(graph)
    assert cardinality.size == expected_size


def test_maximum_weight_skips_negative_edges() -> None:
    graph = BiadjacencyMatrix.from_edges(2, 2, [0, 1], [0, 1], [3.0, -1.0])
    matching = BipartiteMatcher(BipartiteMatchingObjective.MAXIMUM_WEIGHT).match(graph)
    np.testing.assert_array_equal(matching.left_matches, [0, -1])
    assert matching.total_weight == 3.0


def test_full_matching_fails_when_impossible() -> None:
    graph = BiadjacencyMatrix.from_edges(2, 2, [0, 1], [0, 0])
    with pytest.raises(ValueError, match="full matching"):
        BipartiteMatcher(BipartiteMatchingObjective.MINIMUM_WEIGHT_FULL).match(graph)


def test_full_matching_keeps_weights_of_different_magnitudes() -> None:
    graph = BiadjacencyMatrix.from_edges(3, 2, [0, 1, 2], [1, 1, 0], [0.5, 0.2, -1e17])
    matching = BipartiteMatcher(BipartiteMatchingObjective.MINIMUM_WEIGHT_FULL).match(graph)
    np.testing.assert_array_equal(matching.left_matches, [-1, 1, 0])
    assert matching.total_weight == -1e17 + 0.2


def test_full_matching_keeps_zero_weight_edges() -> None:
    graph = BiadjacencyMatrix.from_edges(2, 2, [0, 1], [1, 0], [0.0, 0.0])
    matching = BipartiteMatcher(BipartiteMatchingObjective.MAXIMUM_WEIGHT_FULL).match(graph)
    np.testing.assert_array_equal(matching.left_matches, [1, 0])


def test_maximum_flow_rejects_paired_capacities_beyond_32_bits() -> None:
    capacity = 2.0**30 + 1.0
    graph = WeightMatrix.from_edges(
        3, [0, 1], [1, 2], [capacity, capacity], EdgeDirection.UNDIRECTED
    )
    with pytest.raises(ValueError, match="edge and its reverse"):
        MaximumFlowSolver().solve(graph, 0, 2)


@pytest.mark.parametrize(
    ("objective", "expected"),
    [
        (BipartiteMatchingObjective.MINIMUM_WEIGHT_FULL, [0, -1, -1]),
        (BipartiteMatchingObjective.MAXIMUM_WEIGHT_FULL, [-1, 0, -1]),
        (BipartiteMatchingObjective.MAXIMUM_WEIGHT, [-1, 0, -1]),
    ],
)
def test_one_right_node_is_matched(
    objective: BipartiteMatchingObjective, expected: list[int]
) -> None:
    graph = BiadjacencyMatrix.from_edges(3, 1, [0, 1, 2], [0, 0, 0], [2.0, 5.0, 3.0])
    matching = BipartiteMatcher(objective).match(graph)
    np.testing.assert_array_equal(matching.left_matches, expected)
