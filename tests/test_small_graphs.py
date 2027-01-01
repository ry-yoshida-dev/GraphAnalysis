import math

import numpy as np
import pytest
from scipy.sparse import csr_array

from graph_analysis import (
    AdjacencyMatrix,
    BiadjacencyMatrix,
    EdgeDirection,
    NodeLabels,
    WeightMatrix,
)
from graph_analysis.algorithms import (
    AutomaticEigenSolver,
    BipartiteMatcher,
    BipartiteMatchingObjective,
    DenseEigenSolver,
    DiscretizationClusterAssigner,
    KMeansClusterAssigner,
    LocalSearchTourOptimizer,
    LongestPathFinder,
    MaximumCliqueFinder,
    MinimumCostFlowSolver,
    NodePartition,
    RouteInspectionSolver,
    SpectralAnalyzer,
    SpectralClustering,
    SpectrumEnd,
    TerminalCutSolver,
)
from graph_analysis.conversion import IgraphConverter
from graph_analysis.generators import EdgeWeighter, EdgeWeighting
from graph_analysis.layout import SpectralLayout
from graph_analysis.metrics import (
    CentralityScaling,
    EigenvectorCentrality,
    KatzCentrality,
    PageRankCentrality,
)

EMPTY = AdjacencyMatrix.from_edges(0, [], [], EdgeDirection.UNDIRECTED)
PATH = AdjacencyMatrix.from_edges(3, [0, 1], [1, 2], EdgeDirection.UNDIRECTED)


def test_graphs_without_nodes_or_edges_have_empty_results() -> None:
    assert MaximumCliqueFinder().find(EMPTY).tolist() == []
    assert PageRankCentrality().compute(EMPTY).tolist() == []
    assert LongestPathFinder().find(EMPTY).path().tolist() == []
    assert NodePartition.from_labels([]).largest().tolist() == []
    assert LocalSearchTourOptimizer().optimize(np.zeros((1, 1))).tolist() == [0]
    isolated = AdjacencyMatrix.from_edges(2, [], [], EdgeDirection.UNDIRECTED)
    route = RouteInspectionSolver().solve(isolated)
    assert route.length == 0.0
    flow = MinimumCostFlowSolver().solve(isolated, [0.0, 0.0])
    assert flow.total_cost == 0.0
    assert flow.flow_matrix.nnz == 0


@pytest.mark.parametrize(
    "objective",
    [BipartiteMatchingObjective.MINIMUM_WEIGHT_FULL, BipartiteMatchingObjective.MAXIMUM_WEIGHT],
)
def test_no_right_nodes_leave_every_left_node_unmatched(
    objective: BipartiteMatchingObjective,
) -> None:
    matching = BipartiteMatcher(objective).match(BiadjacencyMatrix(csr_array((3, 0))))
    assert matching.left_matches.tolist() == [-1, -1, -1]
    assert matching.right_matches.tolist() == []


@pytest.mark.parametrize(
    ("scaling", "expected"),
    [
        (CentralityScaling.UNIT_LENGTH, [0.5, math.sqrt(0.5), 0.5]),
        (CentralityScaling.UNIT_MAXIMUM, [math.sqrt(0.5), 1.0, math.sqrt(0.5)]),
        (
            CentralityScaling.UNIT_SUM,
            [1.0 / (2.0 + math.sqrt(2.0)), math.sqrt(2.0) - 1.0, 1.0 / (2.0 + math.sqrt(2.0))],
        ),
    ],
)
def test_eigenvector_centrality_of_a_path_of_three(
    scaling: CentralityScaling, expected: list[float]
) -> None:
    # The adjacency matrix has the dominant eigenvector (1, sqrt(2), 1).
    scores = EigenvectorCentrality(scaling=scaling).compute(PATH)
    np.testing.assert_allclose(scores, expected)


def test_katz_centrality_of_two_nodes_joined_by_a_negative_weight() -> None:
    graph = WeightMatrix.from_edges(2, [0], [1], [-2.0], EdgeDirection.UNDIRECTED)
    # x = 1 - 0.4 * 2 x, and the series converges below 1 / 2.
    scores = KatzCentrality(attenuation=0.4, scaling=None).compute(graph)
    np.testing.assert_allclose(scores, 1.0 / 1.8)
    with pytest.raises(ValueError, match="converge"):
        KatzCentrality(attenuation=0.5).compute(graph)
    chain = WeightMatrix.from_edges(2, [0], [1], [-2.0])
    scores = KatzCentrality(attenuation=5.0, scaling=None).compute(chain)
    np.testing.assert_allclose(scores, [1.0, -9.0])


def test_spectrum_of_two_nodes() -> None:
    graph = WeightMatrix.from_edges(2, [0], [1], [3.0], EdgeDirection.UNDIRECTED)
    analyzer = SpectralAnalyzer()
    assert analyzer.algebraic_connectivity(graph) == pytest.approx(6.0)
    vector = analyzer.fiedler_vector(graph)
    np.testing.assert_allclose(np.abs(vector), math.sqrt(0.5))
    assert vector[0] * vector[1] < 0.0
    with pytest.raises(ValueError, match="at least 2 nodes"):
        analyzer.algebraic_connectivity(
            AdjacencyMatrix.from_edges(1, [], [], EdgeDirection.UNDIRECTED)
        )
    positions = SpectralLayout().compute(graph)
    assert np.linalg.norm(positions[1] - positions[0]) == pytest.approx(1.0)


@pytest.mark.parametrize("dense_size_limit", [0, 29, 30])
def test_automatic_solver_agrees_with_the_spectrum_of_a_cycle(dense_size_limit: int) -> None:
    nodes = np.arange(30)
    cycle = AdjacencyMatrix.from_edges(30, nodes, np.roll(nodes, -1), EdgeDirection.UNDIRECTED)
    solver = AutomaticEigenSolver(dense_size_limit)
    cosines = 2.0 * np.cos(2.0 * np.pi * nodes / 30.0)
    largest = solver.solve(cycle.sparse, 1, SpectrumEnd.LARGEST)
    np.testing.assert_allclose(largest.eigenvalues, [2.0])
    np.testing.assert_allclose(largest.eigenvectors[:, 0], math.sqrt(1.0 / 30.0))
    smallest = solver.solve(cycle.sparse, 3, SpectrumEnd.SMALLEST)
    np.testing.assert_allclose(smallest.eigenvalues, np.sort(cosines)[:3])


def test_eigen_solvers_take_from_one_to_all_pairs_of_a_square_matrix() -> None:
    assert DenseEigenSolver().solve(PATH.sparse, 3, SpectrumEnd.SMALLEST).eigenvalues.size == 3
    for count in (0, 4):
        with pytest.raises(ValueError, match="count"):
            DenseEigenSolver().solve(PATH.sparse, count, SpectrumEnd.SMALLEST)
    rectangular = BiadjacencyMatrix(csr_array(np.ones((2, 3)))).sparse
    with pytest.raises(ValueError, match="square"):
        DenseEigenSolver().solve(rectangular, 1, SpectrumEnd.SMALLEST)


def test_cluster_assigners_on_degenerate_points() -> None:
    same = KMeansClusterAssigner().assign(np.ones((4, 2)), 2)
    assert len(set(same.tolist())) == 1
    indicators = np.eye(3)[[0, 0, 2, 1, 2]]
    labels = DiscretizationClusterAssigner().assign(indicators, 3)
    assert NodePartition.from_labels(labels).labels.tolist() == [0, 0, 1, 2, 1]
    with pytest.raises(ValueError, match="one embedding column per cluster"):
        DiscretizationClusterAssigner().assign(indicators, 2)
    with pytest.raises(ValueError, match="4 clusters from 3 nodes"):
        SpectralClustering(4).fit(PATH)


def test_edge_weights_from_distances() -> None:
    distances = np.array([1.0, 2.0, 4.0])
    np.testing.assert_array_equal(EdgeWeighter(EdgeWeighting.UNIT).weights(distances), 1.0)
    gaussian = EdgeWeighter(EdgeWeighting.GAUSSIAN)
    # Without a bandwidth, the median distance takes its place.
    np.testing.assert_allclose(gaussian.weights(distances), np.exp([-0.125, -0.5, -2.0]))
    np.testing.assert_array_equal(gaussian.weights(np.zeros(2)), 1.0)
    fixed = EdgeWeighter(EdgeWeighting.GAUSSIAN, bandwidth=1.0)
    np.testing.assert_allclose(fixed.weights(distances), np.exp([-0.5, -2.0, -8.0]))


def test_igraph_edges_without_weights_take_the_default() -> None:
    converted = IgraphConverter().to_igraph(PATH)
    restored = IgraphConverter("missing", default_weight=2.5).from_igraph(converted)
    np.testing.assert_array_equal(restored.to_dense(), 2.5 * PATH.to_dense())


def test_terminal_cut_names_both_sides() -> None:
    graph = WeightMatrix.from_edges(3, [0, 1], [1, 2], [5.0, 1.0])
    cut = TerminalCutSolver().solve(graph, [9.0, 0.0, 0.0], [0.0, 0.0, 9.0])
    assert cut.value == pytest.approx(1.0)
    assert cut.source_side_nodes.tolist() == [0, 1]
    assert cut.is_sink_side.tolist() == [False, False, True]


def test_node_labels_behave_as_a_collection() -> None:
    labels = NodeLabels("abc")
    assert len(labels) == 3
    assert list(labels) == ["a", "b", "c"]
    assert "b" in labels
    assert "d" not in labels
    assert labels.label(2) == "c"
    assert repr(labels) == "NodeLabels(node_count=3)"
    assert repr(PATH) == "AdjacencyMatrix(shape=(3, 3), stored_count=4)"
    with pytest.raises(ValueError, match="no node is labeled 'd'"):
        labels.index("d")
    for index in (-1, 3):
        with pytest.raises(ValueError, match="must lie in"):
            labels.label(index)
        with pytest.raises(ValueError, match="must lie in"):
            labels.labels_of([0, index])
    with pytest.raises(ValueError, match="values must have shape"):
        labels.to_dict(np.zeros(2))
