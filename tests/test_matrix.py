from collections.abc import Callable

import numpy as np
import pytest
from array_type import Float64Array
from scipy.sparse import coo_array, csr_array

from graph_analysis import (
    AdjacencyMatrix,
    BiadjacencyMatrix,
    DegreeDirection,
    DegreeMatrix,
    EdgeDirection,
    EdgeMergeRule,
    IncidenceMatrix,
    LaplacianMatrix,
    LaplacianNormalization,
    TransitionMatrix,
    WeightMatrix,
)


def test_weight_matrix_is_canonical_and_read_only() -> None:
    entries = coo_array(
        (np.array([1.0, 2.0, 0.0]), (np.array([0, 0, 1]), np.array([1, 1, 0]))), shape=(2, 2)
    )
    weights = WeightMatrix(entries)
    assert weights.stored_count == 2
    np.testing.assert_array_equal(weights.entries([0, 1], [1, 0]), [3.0, 0.0])
    with pytest.raises(ValueError, match="read-only"):
        weights.sparse.data[0] = 5.0


def test_weight_matrix_validation() -> None:
    with pytest.raises(ValueError, match="square"):
        WeightMatrix(csr_array(np.ones((2, 3))))
    with pytest.raises(ValueError, match="finite"):
        WeightMatrix(csr_array(np.array([[0.0, np.inf], [0.0, 0.0]])))


def test_weight_matrix_properties() -> None:
    weights = WeightMatrix.from_edges(3, [0, 1, 2], [1, 0, 2], [2.0, 2.0, -1.0])
    assert weights.is_symmetric
    assert not weights.is_nonnegative
    assert weights.self_loop_count == 1
    np.testing.assert_array_equal(weights.restricted([2, 0]).to_dense(), [[-1.0, 0.0], [0.0, 0.0]])


def test_adjacency_keeps_zero_weight_edges() -> None:
    weights = WeightMatrix.from_edges(2, [0], [1], [0.0])
    adjacency = weights.to_adjacency()
    np.testing.assert_array_equal(adjacency.to_dense(), [[0.0, 1.0], [0.0, 0.0]])


def test_degree_matrix() -> None:
    weights = WeightMatrix.from_edges(3, [0, 0, 1], [1, 2, 2], [1.0, 2.0, 4.0])
    degrees = DegreeMatrix.from_adjacency(weights, DegreeDirection.IN, is_weighted=True)
    np.testing.assert_array_equal(degrees.degrees, [0.0, 1.0, 6.0])
    np.testing.assert_array_equal(degrees.to_dense(), np.diag([0.0, 1.0, 6.0]))
    np.testing.assert_array_equal(degrees.inverse_power(-1.0), [0.0, 1.0, 1.0 / 6.0])


def test_incidence_self_loops() -> None:
    oriented = IncidenceMatrix.from_edges(2, [0, 1], [1, 1], is_oriented=True)
    np.testing.assert_array_equal(oriented.to_dense(), [[-1.0, 0.0], [1.0, 0.0]])
    unoriented = IncidenceMatrix.from_edges(2, [0, 1], [1, 1], is_oriented=False)
    np.testing.assert_array_equal(unoriented.to_dense(), [[1.0, 0.0], [1.0, 2.0]])


def test_biadjacency_matrix() -> None:
    matrix = BiadjacencyMatrix.from_edges(2, 3, [0, 1], [2, 0], [1.5, 0.0])
    assert (matrix.left_count, matrix.right_count) == (2, 3)
    np.testing.assert_array_equal(matrix.entries([1], [0]), [0.0])


def test_from_edges_keeps_zero_weight_edges() -> None:
    graph = WeightMatrix.from_edges(3, [0, 1], [1, 2], [0.0, 2.0])
    assert graph.edge_count == 2
    np.testing.assert_array_equal(graph.to_dense(np.inf)[0], [np.inf, 0.0, np.inf])


def test_undirected_edges_are_stored_symmetrically() -> None:
    graph = WeightMatrix.from_edges(3, [0, 2], [1, 1], [1.5, 2.0], EdgeDirection.UNDIRECTED)
    assert graph.is_symmetric
    assert graph.edge_count == 2
    edges = graph.edges()
    assert np.all(edges.sources <= edges.targets)


def test_undirected_self_loop_counts_once() -> None:
    graph = AdjacencyMatrix.from_edges(2, [0, 1], [0, 0], direction=EdgeDirection.UNDIRECTED)
    assert graph.edge_count == 2


@pytest.mark.parametrize(
    ("rule", "expected"),
    [
        (EdgeMergeRule.SUM, 6.0),
        (EdgeMergeRule.MINIMUM, 1.0),
        (EdgeMergeRule.MAXIMUM, 3.0),
        (EdgeMergeRule.MEAN, 2.0),
    ],
)
def test_repeated_edges_merge(rule: EdgeMergeRule, expected: float) -> None:
    graph = WeightMatrix.from_edges(2, [0, 0, 0], [1, 1, 1], [1.0, 2.0, 3.0], merge_rule=rule)
    np.testing.assert_array_equal(graph.entries([0], [1]), [expected])


@pytest.mark.parametrize(
    ("rule", "combined"),
    [
        (EdgeMergeRule.SUM, np.sum),
        (EdgeMergeRule.MINIMUM, np.min),
        (EdgeMergeRule.MAXIMUM, np.max),
        (EdgeMergeRule.MEAN, np.mean),
    ],
)
def test_merged_matrix_combines_each_coordinate(
    rule: EdgeMergeRule, combined: Callable[[Float64Array], float]
) -> None:
    rng = np.random.default_rng(7)
    rows = rng.integers(0, 30, 2000)
    columns = rng.integers(0, 40, 2000)
    weights = rng.choice(np.array([0.0, 1.0, 2.5, -3.0]), 2000)
    matrix = rule.merged_matrix(weights, rows, columns, (35, 40))
    entry_keys = rows * 40 + columns
    keys = np.unique(entry_keys)
    expected = [combined(weights[entry_keys == key]) for key in keys]
    assert matrix.has_canonical_format
    np.testing.assert_array_equal(matrix.indptr, np.searchsorted(keys, np.arange(36) * 40))
    np.testing.assert_array_equal(matrix.indices, keys % 40)
    np.testing.assert_allclose(matrix.data, expected)


def test_undirected_merge_keeps_zero_weight_edges_symmetric() -> None:
    graph = WeightMatrix.from_edges(
        3,
        [0, 1, 2, 2],
        [1, 0, 2, 1],
        [0.0, 0.0, 5.0, 1.0],
        EdgeDirection.UNDIRECTED,
        EdgeMergeRule.MAXIMUM,
    )
    assert graph.edge_count == 3
    np.testing.assert_array_equal(
        graph.to_dense(), [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 5.0]]
    )
    np.testing.assert_array_equal(graph.entries([0, 1], [1, 0]), [0.0, 0.0])


def test_symmetrized_merges_both_directions() -> None:
    graph = WeightMatrix.from_edges(3, [0, 1, 1], [1, 0, 2], [1.0, 4.0, 2.0])
    undirected = graph.symmetrized(EdgeMergeRule.MINIMUM)
    np.testing.assert_array_equal(
        undirected.to_dense(), [[0.0, 1.0, 0.0], [1.0, 0.0, 2.0], [0.0, 2.0, 0.0]]
    )


def test_from_edges_validates_nodes() -> None:
    with pytest.raises(ValueError, match="lie in"):
        AdjacencyMatrix.from_edges(2, [0], [2])
    with pytest.raises(ValueError, match="integer"):
        AdjacencyMatrix.from_edges(2, [0.5], [1])


def test_from_dense_with_infinite_non_edges() -> None:
    dense = np.array([[np.inf, 0.0], [3.0, np.inf]])
    graph = WeightMatrix.from_dense(dense, non_edge_value=np.inf)
    assert graph.edge_count == 2
    np.testing.assert_array_equal(graph.to_dense(np.inf), dense)


def test_degrees_by_direction() -> None:
    graph = WeightMatrix.from_edges(3, [0, 0, 1], [1, 2, 2], [1.0, 2.0, 4.0])
    np.testing.assert_array_equal(
        DegreeMatrix.from_adjacency(graph, DegreeDirection.OUT).degrees, [2, 1, 0]
    )
    np.testing.assert_array_equal(
        DegreeMatrix.from_adjacency(graph, DegreeDirection.IN).degrees, [0, 1, 2]
    )
    np.testing.assert_array_equal(
        DegreeMatrix.from_adjacency(graph, DegreeDirection.TOTAL).degrees, [2, 2, 2]
    )
    np.testing.assert_array_equal(
        DegreeMatrix.from_adjacency(graph, is_weighted=True).degrees, [3.0, 4.0, 0.0]
    )
    undirected = graph.symmetrized()
    np.testing.assert_array_equal(
        DegreeMatrix.from_adjacency(undirected, DegreeDirection.TOTAL).degrees,
        DegreeMatrix.from_adjacency(undirected, DegreeDirection.OUT).degrees,
    )


def test_laplacian_matrix_kinds(direction: EdgeDirection) -> None:
    graph = WeightMatrix.from_edges(4, [0, 1, 2], [1, 2, 0], [1.0, 2.0, 3.0], direction)
    laplacian = LaplacianMatrix.from_adjacency(graph)
    assert isinstance(laplacian, LaplacianMatrix)
    assert laplacian.normalization is LaplacianNormalization.UNNORMALIZED
    assert laplacian.is_positive_semidefinite is graph.is_symmetric
    dense = laplacian.to_dense()
    np.testing.assert_allclose(dense.sum(axis=1), 0.0, atol=1e-12)
    degrees = DegreeMatrix.from_adjacency(graph, is_weighted=True).degrees
    scale = np.divide(1.0, np.sqrt(degrees), out=np.zeros_like(degrees), where=degrees > 0)
    symmetric = LaplacianMatrix.from_adjacency(graph, LaplacianNormalization.SYMMETRIC)
    np.testing.assert_allclose(symmetric.to_dense(), scale[:, None] * dense * scale[None, :])
    random_walk = LaplacianMatrix.from_adjacency(graph, LaplacianNormalization.RANDOM_WALK)
    np.testing.assert_allclose(random_walk.to_dense(), (scale**2)[:, None] * dense)
    assert not random_walk.is_positive_semidefinite


def test_directed_laplacian_refuses_total_degree() -> None:
    graph = AdjacencyMatrix.from_edges(2, [0], [1])
    with pytest.raises(ValueError, match="out-degrees or in-degrees"):
        LaplacianMatrix.from_adjacency(graph, direction=DegreeDirection.TOTAL)


def test_oriented_incidence_gives_laplacian() -> None:
    graph = AdjacencyMatrix.from_edges(
        4, [0, 1, 2, 0], [1, 2, 3, 2], direction=EdgeDirection.UNDIRECTED
    )
    incidence = IncidenceMatrix.from_adjacency(graph, is_oriented=True)
    assert incidence.shape == (4, 4) and incidence.is_oriented
    product = incidence.sparse @ incidence.sparse.T
    np.testing.assert_array_equal(
        product.toarray(), LaplacianMatrix.from_adjacency(graph).to_dense()
    )


def test_transition_matrix_marks_dangling_nodes() -> None:
    graph = WeightMatrix.from_edges(3, [0, 0, 1], [1, 2, 2], [1.0, 3.0, 2.0])
    transition = TransitionMatrix.from_adjacency(graph)
    np.testing.assert_array_equal(transition.is_dangling, [False, False, True])
    np.testing.assert_allclose(transition.to_dense()[0], [0.0, 0.25, 0.75])


def test_transposed_restricted_and_unweighted() -> None:
    graph = WeightMatrix.from_edges(3, [0, 1], [1, 2], [2.0, 5.0])
    np.testing.assert_array_equal(graph.transposed().to_dense(), graph.to_dense().T)
    np.testing.assert_array_equal(graph.restricted([2, 1]).to_dense(), [[0.0, 0.0], [5.0, 0.0]])
    np.testing.assert_array_equal(graph.to_adjacency().sparse.data, [1.0, 1.0])
    with pytest.raises(ValueError, match="distinct"):
        graph.restricted([1, 1])


def test_validate_nodes() -> None:
    graph = AdjacencyMatrix.from_edges(3, [0, 1], [1, 2])
    np.testing.assert_array_equal(graph.validate_nodes(2), [2])
    np.testing.assert_array_equal(graph.validate_nodes([2, 0]), [2, 0])
    np.testing.assert_array_equal(graph.validate_nodes(None), [0, 1, 2])
    assert graph.validate_nodes([]).shape == (0,)
    for out_of_range in (-1, 3):
        with pytest.raises(ValueError, match="out of range"):
            graph.validate_nodes([0, out_of_range])
    with pytest.raises(ValueError, match="integer"):
        graph.validate_nodes([0.5])


def test_entries_distinguish_zero_from_missing() -> None:
    graph = WeightMatrix.from_edges(3, [0, 1], [1, 2], [0.0, 4.0])
    np.testing.assert_array_equal(graph.entries([1, 0], [2, 1]), [4.0, 0.0])
    assert graph.entries([], []).shape == (0,)
    with pytest.raises(ValueError, match="not stored"):
        graph.entries([0], [2])


@pytest.mark.parametrize(
    "normalization", [LaplacianNormalization.SYMMETRIC, LaplacianNormalization.RANDOM_WALK]
)
def test_normalized_laplacian_refuses_negative_degrees(
    normalization: LaplacianNormalization,
) -> None:
    graph = WeightMatrix.from_edges(3, [0, 1], [1, 2], [1.0, -2.0], EdgeDirection.UNDIRECTED)
    with pytest.raises(ValueError, match="non-negative degrees"):
        LaplacianMatrix.from_adjacency(graph, normalization)


def test_symmetrized_keeps_a_symmetric_matrix() -> None:
    graph = WeightMatrix.from_edges(3, [0, 1], [1, 2], [1.0, 2.0], EdgeDirection.UNDIRECTED)
    assert graph.symmetrized() is graph


def test_symmetrized_adjacency_stays_unweighted() -> None:
    graph = AdjacencyMatrix.from_edges(3, [0, 1, 1], [1, 0, 2]).symmetrized(EdgeMergeRule.SUM)
    assert type(graph) is AdjacencyMatrix
    assert graph.edge_count == 2


def test_adjacency_matrix_refuses_weights() -> None:
    with pytest.raises(ValueError, match="must be one"):
        AdjacencyMatrix(csr_array(np.array([[0.0, 2.0], [0.0, 0.0]])))


def test_undirected_laplacian_ignores_the_degree_direction() -> None:
    graph = AdjacencyMatrix.from_edges(3, [0, 1], [1, 2], EdgeDirection.UNDIRECTED)
    total = LaplacianMatrix.from_adjacency(graph, direction=DegreeDirection.TOTAL)
    np.testing.assert_array_equal(
        total.to_dense(), LaplacianMatrix.from_adjacency(graph).to_dense()
    )


def test_incidence_is_signed_unless_symmetric(direction: EdgeDirection) -> None:
    graph = AdjacencyMatrix.from_edges(3, [0, 1], [1, 2], direction)
    assert IncidenceMatrix.from_adjacency(graph).is_oriented is direction.is_directed


def test_undirected_repeated_edges_sum_symmetrically() -> None:
    rng = np.random.default_rng(4)
    sources = rng.integers(0, 7, 14)
    targets = rng.integers(0, 7, 14)
    weights = rng.uniform(0.2, 1.5, 14)
    graph = WeightMatrix.from_edges(7, sources, targets, weights, EdgeDirection.UNDIRECTED)
    dense = graph.to_dense()
    np.testing.assert_array_equal(dense, dense.T)
    expected = np.zeros((7, 7))
    np.add.at(expected, (sources, targets), weights)
    is_off_diagonal = sources != targets
    np.add.at(
        expected, (targets[is_off_diagonal], sources[is_off_diagonal]), weights[is_off_diagonal]
    )
    np.testing.assert_allclose(dense, expected)
