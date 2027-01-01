import re

import numpy as np
import pytest
from array_type import FloatArray

from graph_analysis import AdjacencyMatrix, EdgeDirection, WeightMatrix
from graph_analysis.algorithms import (
    AlphaExpansion,
    KMeansClusterAssigner,
    KShortestPathFinder,
    LabelCosts,
    LongestPathFinder,
    MinimumCostFlowSolver,
    NearestSourceFinder,
    NearestSources,
    NodePartition,
    RankedPaths,
    ShortestPathFinder,
    ShortestPaths,
    SpectralDecomposition,
    SteinerTreeSolver,
    TerminalCutSolver,
    Traversal,
)
from graph_analysis.metrics import CoreNumber, EigenvectorCentrality, PageRankCentrality

ZERO = np.zeros(1, dtype=np.intp)
TWO = np.zeros(2, dtype=np.intp)


def path_graph(weight: float = 1.0) -> WeightMatrix:
    """Return 0 -> 1 -> 2 with node 3 apart."""
    return WeightMatrix.from_edges(4, [0, 1], [1, 2], [weight, weight])


def test_paths_exist_only_between_connected_nodes_of_the_graph() -> None:
    paths = ShortestPathFinder().find(path_graph(), [0])
    np.testing.assert_array_equal(paths.is_reachable, [[True, True, True, False]])
    assert paths.path(0, 2).tolist() == [0, 1, 2]
    assert paths.path(0, 3).tolist() == []
    with pytest.raises(ValueError, match="node 1 is not one of the sources"):
        paths.path(1, 2)
    nearest = NearestSourceFinder().find(path_graph(), [0, 1])
    assert nearest.path(2).tolist() == [1, 2]
    assert nearest.path(3).tolist() == []
    longest = LongestPathFinder().find(path_graph(), [1])
    assert longest.path(2).tolist() == [1, 2]
    assert longest.path(0).tolist() == []
    for target in (-1, 4):
        message = re.escape(f"target must lie in [0, 4), got {target}")
        with pytest.raises(ValueError, match=message):
            paths.path(0, target)
        with pytest.raises(ValueError, match=message):
            nearest.path(target)
        with pytest.raises(ValueError, match=message):
            longest.path(target)
    assert (
        paths.path(0, 0).tolist() == nearest.path(0).tolist() == longest.path(1).tolist()[:0] + [0]
    )


def test_path_searches_refuse_weights_and_counts_without_a_meaning() -> None:
    negative = path_graph(-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        ShortestPathFinder(distance_limit=2.0).find(negative)
    with pytest.raises(ValueError, match="non-negative"):
        NearestSourceFinder().find(negative, [0])
    with pytest.raises(ValueError, match="at least one source"):
        NearestSourceFinder().find(path_graph(), [])
    with pytest.raises(ValueError, match="path_count"):
        KShortestPathFinder().find(path_graph(), 0, 2, 0)
    with pytest.raises(ValueError, match="non-negative"):
        SteinerTreeSolver().solve(negative.symmetrized(), [0, 2])


def test_path_results_need_arrays_of_matching_shapes() -> None:
    with pytest.raises(ValueError, match="two-dimensional"):
        ShortestPaths(ZERO, np.zeros(2), TWO)
    with pytest.raises(ValueError, match="one entry per row"):
        ShortestPaths(TWO, np.zeros((1, 2)), np.zeros((1, 2), dtype=np.intp))
    with pytest.raises(ValueError, match="same shape"):
        NearestSources(np.zeros(2), TWO, ZERO)
    with pytest.raises(ValueError, match="one entry per path"):
        RankedPaths(np.zeros(2), (ZERO,))
    with pytest.raises(ValueError, match="begin with the start"):
        Traversal(1, ZERO, TWO)
    with pytest.raises(ValueError, match="one-dimensional"):
        Traversal(0, ZERO, TWO.reshape(1, 2))


def test_predecessors_that_loop_lead_nowhere() -> None:
    looping = NearestSources(np.zeros(3), np.zeros(3, dtype=np.intp), np.array([-1, 2, 1]))
    with pytest.raises(ValueError, match="do not lead from 2 back to 0"):
        looping.path(2)


def test_partitions_need_labels_in_range() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        NodePartition(TWO.reshape(1, 2), 1)
    with pytest.raises(ValueError, match="one-dimensional"):
        NodePartition.from_labels([[0, 1]])
    for label in (-1, 2):
        with pytest.raises(ValueError, match="must lie in"):
            NodePartition(np.array([0, label]), 2)
        with pytest.raises(ValueError, match="must lie in"):
            NodePartition(np.array([0, 1]), 2).members(label)


def test_label_costs_need_matching_entries_in_range() -> None:
    cost = np.zeros(1)
    with pytest.raises(ValueError, match="same length"):
        LabelCosts(TWO, ZERO, cost, 2, 2)
    with pytest.raises(ValueError, match="nodes must be in"):
        LabelCosts(np.array([2]), ZERO, cost, 2, 2)
    with pytest.raises(ValueError, match="labels must be in"):
        LabelCosts(ZERO, np.array([2]), cost, 2, 2)
    with pytest.raises(ValueError, match="counts must be non-negative"):
        LabelCosts(ZERO, ZERO, cost, -1, 2)
    with pytest.raises(ValueError, match="shape"):
        LabelCosts.from_dense([1.0, 2.0])
    costs = LabelCosts.from_dense([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(ValueError, match="labels must have shape"):
        costs.costs_of(ZERO)
    with pytest.raises(ValueError, match="same nodes"):
        AlphaExpansion().solve(path_graph(), costs)
    negative = WeightMatrix.from_edges(2, [0], [1], [-1.0])
    with pytest.raises(ValueError, match="edge weights"):
        AlphaExpansion().solve(negative, costs)


def test_flows_need_finite_amounts() -> None:
    with pytest.raises(ValueError, match="supplies must be finite"):
        MinimumCostFlowSolver().solve(path_graph(), [np.inf, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="capacities must be finite"):
        TerminalCutSolver().solve(path_graph(), [np.inf, 0.0, 0.0, 0.0], np.ones(4))


def test_spectral_results_need_a_column_per_eigenvalue() -> None:
    with pytest.raises(ValueError, match="one column per eigenvalue"):
        SpectralDecomposition(np.zeros(2), np.zeros((4, 3)))
    with pytest.raises(ValueError, match="one-dimensional"):
        SpectralDecomposition(np.zeros((2, 2)), np.zeros((2, 2)))
    for cluster_count in (0, 4):
        with pytest.raises(ValueError, match="cluster_count"):
            KMeansClusterAssigner().assign(np.zeros((3, 2)), cluster_count)


@pytest.mark.parametrize(
    "personalization", [np.ones(3), np.zeros(4), np.array([1.0, 1.0, -1.0, 1.0])]
)
def test_page_rank_needs_a_weight_per_node(personalization: FloatArray) -> None:
    with pytest.raises(ValueError, match="personalization"):
        PageRankCentrality().compute(path_graph(), personalization)


def test_metrics_refuse_values_without_a_meaning() -> None:
    with pytest.raises(ValueError, match="non-negative weights"):
        EigenvectorCentrality().compute(path_graph(-1.0).symmetrized())
    triangle = AdjacencyMatrix.from_edges(4, [0, 1, 2, 2], [1, 2, 0, 3], EdgeDirection.UNDIRECTED)
    assert CoreNumber().core(triangle, 2).tolist() == [0, 1, 2]
    assert CoreNumber().core(triangle, 0).tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="k must"):
        CoreNumber().core(triangle, -1)
