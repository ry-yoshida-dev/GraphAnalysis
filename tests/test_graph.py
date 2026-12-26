import numpy as np
import pytest
from scipy.sparse import csr_array

from graph_analysis import (
    DegreeDirection,
    EdgeDirection,
    EdgeMergeRule,
    Graph,
    LaplacianMatrix,
    LaplacianNormalization,
    WeightMatrix,
)


def test_from_edges_keeps_zero_weight_edges() -> None:
    graph = Graph.from_edges(3, [0, 1], [1, 2], [0.0, 2.0])
    assert graph.edge_count == 2
    np.testing.assert_array_equal(graph.weight_matrix.to_dense(np.inf)[0], [np.inf, 0.0, np.inf])


def test_undirected_edges_are_stored_symmetrically() -> None:
    graph = Graph.from_edges(3, [0, 2], [1, 1], [1.5, 2.0], EdgeDirection.UNDIRECTED)
    assert graph.weight_matrix.is_symmetric
    assert graph.edge_count == 2
    edges = graph.edges()
    assert np.all(edges.sources <= edges.targets)


def test_undirected_self_loop_counts_once() -> None:
    graph = Graph.from_edges(2, [0, 1], [0, 0], direction=EdgeDirection.UNDIRECTED)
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
    graph = Graph.from_edges(2, [0, 0, 0], [1, 1, 1], [1.0, 2.0, 3.0], merge_rule=rule)
    np.testing.assert_array_equal(graph.edge_weights([0], [1]), [expected])


@pytest.mark.parametrize("rule", list(EdgeMergeRule), ids=lambda rule: rule.name)
def test_merged_matrix_matches_key_merge(rule: EdgeMergeRule) -> None:
    rng = np.random.default_rng(7)
    rows = rng.integers(0, 30, 2000)
    columns = rng.integers(0, 40, 2000)
    weights = rng.choice(np.array([0.0, 1.0, 2.5, -3.0]), 2000)
    matrix = rule.merged_matrix(weights, rows, columns, (35, 40))
    keys, expected = rule.merge(rows * 40 + columns, weights)
    assert matrix.has_canonical_format
    np.testing.assert_array_equal(matrix.indptr, np.searchsorted(keys, np.arange(36) * 40))
    np.testing.assert_array_equal(matrix.indices, keys % 40)
    np.testing.assert_allclose(matrix.data, expected)


def test_undirected_merge_keeps_zero_weight_edges_symmetric() -> None:
    graph = Graph.from_edges(
        3,
        [0, 1, 2, 2],
        [1, 0, 2, 1],
        [0.0, 0.0, 5.0, 1.0],
        EdgeDirection.UNDIRECTED,
        EdgeMergeRule.MAXIMUM,
    )
    assert graph.edge_count == 3
    np.testing.assert_array_equal(
        graph.weight_matrix.to_dense(), [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 5.0]]
    )
    np.testing.assert_array_equal(graph.edge_weights([0, 1], [1, 0]), [0.0, 0.0])


def test_to_undirected_merges_both_directions() -> None:
    graph = Graph.from_edges(3, [0, 1, 1], [1, 0, 2], [1.0, 4.0, 2.0])
    undirected = graph.to_undirected(EdgeMergeRule.MINIMUM)
    np.testing.assert_array_equal(
        undirected.weight_matrix.to_dense(), [[0.0, 1.0, 0.0], [1.0, 0.0, 2.0], [0.0, 2.0, 0.0]]
    )


def test_undirected_graph_needs_symmetric_weights() -> None:
    asymmetric = WeightMatrix(csr_array(np.array([[0.0, 1.0], [0.0, 0.0]])))
    with pytest.raises(ValueError, match="symmetric"):
        Graph(asymmetric, EdgeDirection.UNDIRECTED)


def test_from_edges_validates_nodes() -> None:
    with pytest.raises(ValueError, match="lie in"):
        Graph.from_edges(2, [0], [2])
    with pytest.raises(ValueError, match="integer"):
        Graph.from_edges(2, [0.5], [1])


def test_from_dense_with_infinite_non_edges() -> None:
    dense = np.array([[np.inf, 0.0], [3.0, np.inf]])
    graph = Graph.from_dense(dense, EdgeDirection.DIRECTED, non_edge_value=np.inf)
    assert graph.edge_count == 2
    np.testing.assert_array_equal(graph.weight_matrix.to_dense(np.inf), dense)


def test_degrees_by_direction() -> None:
    graph = Graph.from_edges(3, [0, 0, 1], [1, 2, 2], [1.0, 2.0, 4.0])
    np.testing.assert_array_equal(graph.degrees(DegreeDirection.OUT), [2, 1, 0])
    np.testing.assert_array_equal(graph.degrees(DegreeDirection.IN), [0, 1, 2])
    np.testing.assert_array_equal(graph.degrees(DegreeDirection.TOTAL), [2, 2, 2])
    np.testing.assert_array_equal(graph.degrees(is_weighted=True), [3.0, 4.0, 0.0])
    undirected = graph.to_undirected()
    np.testing.assert_array_equal(
        undirected.degrees(DegreeDirection.TOTAL), undirected.degrees(DegreeDirection.OUT)
    )


def test_laplacian_matrix_kinds(direction: EdgeDirection) -> None:
    graph = Graph.from_edges(4, [0, 1, 2], [1, 2, 0], [1.0, 2.0, 3.0], direction)
    laplacian = graph.laplacian_matrix()
    assert isinstance(laplacian, LaplacianMatrix)
    assert laplacian.normalization is LaplacianNormalization.UNNORMALIZED
    assert laplacian.is_positive_semidefinite is not graph.is_directed
    dense = laplacian.to_dense()
    np.testing.assert_allclose(dense.sum(axis=1), 0.0, atol=1e-12)
    degrees = graph.degrees(is_weighted=True)
    scale = np.divide(1.0, np.sqrt(degrees), out=np.zeros_like(degrees), where=degrees > 0)
    symmetric = graph.laplacian_matrix(LaplacianNormalization.SYMMETRIC)
    np.testing.assert_allclose(symmetric.to_dense(), scale[:, None] * dense * scale[None, :])
    random_walk = graph.laplacian_matrix(LaplacianNormalization.RANDOM_WALK)
    np.testing.assert_allclose(random_walk.to_dense(), (scale**2)[:, None] * dense)
    assert not random_walk.is_positive_semidefinite


def test_directed_laplacian_refuses_total_degree() -> None:
    graph = Graph.from_edges(2, [0], [1])
    with pytest.raises(ValueError, match="out-degrees or in-degrees"):
        graph.laplacian_matrix(direction=DegreeDirection.TOTAL)


def test_oriented_incidence_gives_laplacian() -> None:
    graph = Graph.from_edges(4, [0, 1, 2, 0], [1, 2, 3, 2], direction=EdgeDirection.UNDIRECTED)
    incidence = graph.incidence_matrix(is_oriented=True)
    assert incidence.shape == (4, 4) and incidence.is_oriented
    product = incidence.sparse @ incidence.sparse.T
    np.testing.assert_array_equal(product.toarray(), graph.laplacian_matrix().to_dense())


def test_transition_matrix_marks_dangling_nodes() -> None:
    graph = Graph.from_edges(3, [0, 0, 1], [1, 2, 2], [1.0, 3.0, 2.0])
    transition = graph.transition_matrix()
    np.testing.assert_array_equal(transition.is_dangling, [False, False, True])
    np.testing.assert_allclose(transition.to_dense()[0], [0.0, 0.25, 0.75])


def test_reversed_subgraph_unweighted() -> None:
    graph = Graph.from_edges(3, [0, 1], [1, 2], [2.0, 5.0])
    np.testing.assert_array_equal(
        graph.reversed().weight_matrix.to_dense(), graph.weight_matrix.to_dense().T
    )
    np.testing.assert_array_equal(
        graph.subgraph([2, 1]).weight_matrix.to_dense(), [[0.0, 0.0], [5.0, 0.0]]
    )
    np.testing.assert_array_equal(graph.unweighted().weight_matrix.sparse.data, [1.0, 1.0])
    with pytest.raises(ValueError, match="distinct"):
        graph.subgraph([1, 1])


def test_edge_weights_distinguish_zero_from_missing() -> None:
    graph = Graph.from_edges(3, [0, 1], [1, 2], [0.0, 4.0])
    np.testing.assert_array_equal(graph.edge_weights([1, 0], [2, 1]), [4.0, 0.0])
    assert graph.edge_weights([], []).shape == (0,)
    with pytest.raises(ValueError, match="not stored"):
        graph.edge_weights([0], [2])


@pytest.mark.parametrize(
    "normalization", [LaplacianNormalization.SYMMETRIC, LaplacianNormalization.RANDOM_WALK]
)
def test_normalized_laplacian_refuses_negative_degrees(
    normalization: LaplacianNormalization,
) -> None:
    graph = Graph.from_edges(3, [0, 1], [1, 2], [1.0, -2.0], EdgeDirection.UNDIRECTED)
    with pytest.raises(ValueError, match="non-negative degrees"):
        graph.laplacian_matrix(normalization)


def test_undirected_round_trip_keeps_weights() -> None:
    graph = Graph.from_edges(4, [0, 1, 2], [1, 2, 3], [1.0, 2.0, 3.0], EdgeDirection.UNDIRECTED)
    restored = graph.to_directed().to_undirected()
    np.testing.assert_array_equal(restored.weight_matrix.to_dense(), graph.weight_matrix.to_dense())


def test_undirected_repeated_edges_sum_symmetrically() -> None:
    rng = np.random.default_rng(4)
    sources = rng.integers(0, 7, 14)
    targets = rng.integers(0, 7, 14)
    weights = rng.uniform(0.2, 1.5, 14)
    graph = Graph.from_edges(7, sources, targets, weights, EdgeDirection.UNDIRECTED)
    dense = graph.weight_matrix.to_dense()
    np.testing.assert_array_equal(dense, dense.T)
    expected = np.zeros((7, 7))
    np.add.at(expected, (sources, targets), weights)
    is_off_diagonal = sources != targets
    np.add.at(
        expected, (targets[is_off_diagonal], sources[is_off_diagonal]), weights[is_off_diagonal]
    )
    np.testing.assert_allclose(dense, expected)
