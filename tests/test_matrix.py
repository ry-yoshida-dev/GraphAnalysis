import numpy as np
import pytest
from scipy.sparse import coo_array, csr_array

from graph_analysis import (
    AdjacencyMatrix,
    BiadjacencyMatrix,
    DegreeDirection,
    DegreeMatrix,
    IncidenceMatrix,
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
    weights = WeightMatrix.from_coordinates(3, [0, 1, 2], [1, 0, 2], [2.0, 2.0, -1.0])
    assert weights.is_symmetric
    assert not weights.is_nonnegative
    assert weights.self_loop_count == 1
    np.testing.assert_array_equal(weights.restricted([2, 0]).to_dense(), [[-1.0, 0.0], [0.0, 0.0]])


def test_adjacency_keeps_zero_weight_edges() -> None:
    weights = WeightMatrix.from_coordinates(2, [0], [1], [0.0])
    adjacency = AdjacencyMatrix.from_weight_matrix(weights)
    np.testing.assert_array_equal(adjacency.to_dense(), [[0.0, 1.0], [0.0, 0.0]])


def test_degree_matrix() -> None:
    weights = WeightMatrix.from_coordinates(3, [0, 0, 1], [1, 2, 2], [1.0, 2.0, 4.0])
    degrees = DegreeMatrix.from_weight_matrix(weights, DegreeDirection.IN, is_weighted=True)
    np.testing.assert_array_equal(degrees.degrees, [0.0, 1.0, 6.0])
    np.testing.assert_array_equal(degrees.to_dense(), np.diag([0.0, 1.0, 6.0]))
    np.testing.assert_array_equal(degrees.inverse_power(-1.0), [0.0, 1.0, 1.0 / 6.0])


def test_incidence_self_loops() -> None:
    oriented = IncidenceMatrix.from_edges(2, [0, 1], [1, 1], is_oriented=True)
    np.testing.assert_array_equal(oriented.to_dense(), [[-1.0, 0.0], [1.0, 0.0]])
    unoriented = IncidenceMatrix.from_edges(2, [0, 1], [1, 1], is_oriented=False)
    np.testing.assert_array_equal(unoriented.to_dense(), [[1.0, 0.0], [1.0, 2.0]])


def test_biadjacency_matrix() -> None:
    matrix = BiadjacencyMatrix.from_coordinates(2, 3, [0, 1], [2, 0], [1.5, 0.0])
    assert (matrix.left_count, matrix.right_count) == (2, 3)
    np.testing.assert_array_equal(matrix.entries([1], [0]), [0.0])
