from __future__ import annotations

import math

import numpy as np
from scipy.sparse import csgraph

from ......matrices.type_alias import SparseMatrix


def estimated_fill(matrix: SparseMatrix) -> int:
    """
    Bound the number of nonzeros in a sparse factorization of a symmetric matrix.

    The profile of the matrix under the reverse Cuthill-McKee ordering, the number of
    entries between each row's first nonzero and its diagonal, contains every fill-in of a
    factorization in that order. Costs ``O(N + M)``.

    Parameters
    ----------
    matrix : SparseMatrix
        Symmetric ``(N, N)`` matrix.

    Returns
    -------
    int
        The profile, which is at least ``N``.
    """
    order = csgraph.reverse_cuthill_mckee(matrix, symmetric_mode=True)
    position = np.empty_like(order)
    position[order] = np.arange(order.size, dtype=order.dtype)
    coordinates = matrix.tocoo()
    rows = position[coordinates.row]
    columns = position[coordinates.col]
    first = np.arange(order.size)
    np.minimum.at(first, rows, columns)
    return int(np.sum(np.arange(order.size) - first)) + order.size


def is_factorization_affordable(matrix: SparseMatrix, fill_ratio_limit: float) -> bool:
    """
    Whether the estimated fill of a factorization stays within a budget.

    The budget is ``fill_ratio_limit * nnz * sqrt(N)``: a two-dimensional mesh, whose
    profile grows as ``N^1.5``, stays within it at every size, while an expander, whose
    profile grows as ``N^2``, exceeds it once ``N`` is a few hundred.

    Parameters
    ----------
    matrix : SparseMatrix
        Symmetric ``(N, N)`` matrix.
    fill_ratio_limit : float
        Budget factor, positive.

    Returns
    -------
    bool
        Whether the factorization is affordable.
    """
    size = matrix.shape[0]
    budget = fill_ratio_limit * max(matrix.nnz, size) * math.sqrt(size)
    return estimated_fill(matrix) <= budget
