from __future__ import annotations

import numpy as np
from array_type import Float64Array, IndexArray
from numpy.typing import ArrayLike
from scipy.sparse import coo_array

from .type_alias import SparseMatrix

# Several SciPy routines, such as Johnson's algorithm behind Yen's k shortest paths, accept
# only 32-bit indices, so indices are 32-bit whenever they fit.
INT32_LIMIT = int(np.iinfo(np.int32).max)


def coordinate_matrix(
    values: ArrayLike, rows: ArrayLike, columns: ArrayLike, shape: tuple[int, int]
) -> SparseMatrix:
    """
    Build a canonical CSR matrix from coordinates.

    Parameters
    ----------
    values : ArrayLike
        Value of each entry, with shape ``(M,)``. Zeros are kept as stored entries.
    rows : ArrayLike
        Row of each entry, with shape ``(M,)``.
    columns : ArrayLike
        Column of each entry, with shape ``(M,)``.
    shape : tuple[int, int]
        Shape of the matrix.

    Returns
    -------
    SparseMatrix
        The matrix, with repeated coordinates added, indices sorted, and 32-bit indices
        when the shape and the number of entries allow them.
    """
    entry_values: Float64Array = np.asarray(values, dtype=np.float64).ravel()
    entry_rows: IndexArray = np.asarray(rows, dtype=np.intp).ravel()
    entry_columns: IndexArray = np.asarray(columns, dtype=np.intp).ravel()
    if max(*shape, entry_values.size) <= INT32_LIMIT:
        matrix = coo_array(
            (entry_values, (entry_rows.astype(np.int32), entry_columns.astype(np.int32))),
            shape=shape,
        ).tocsr()
    else:
        matrix = coo_array((entry_values, (entry_rows, entry_columns)), shape=shape).tocsr()
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix


def stored_coordinates(matrix: SparseMatrix) -> tuple[IndexArray, IndexArray]:
    """
    Row and column of every stored entry of a CSR matrix, in storage order.

    Parameters
    ----------
    matrix : SparseMatrix
        The matrix.

    Returns
    -------
    tuple[IndexArray, IndexArray]
        Rows and columns, each with shape ``(M,)``.
    """
    rows = np.repeat(np.arange(matrix.shape[0], dtype=np.intp), np.diff(matrix.indptr))
    return rows, matrix.indices.astype(np.intp)


def row_columns(matrix: SparseMatrix, rows: IndexArray) -> IndexArray:
    """
    Columns of the stored entries of several rows of a CSR matrix, gathered at once.

    Parameters
    ----------
    matrix : SparseMatrix
        The matrix.
    rows : IndexArray
        Rows to gather, with shape ``(R,)``; a repeated row is gathered repeatedly.

    Returns
    -------
    IndexArray
        Columns of the rows' entries, row by row in storage order.
    """
    starts = matrix.indptr[rows].astype(np.intp)
    counts = matrix.indptr[rows + 1].astype(np.intp) - starts
    offsets = np.repeat(starts - np.cumsum(counts) + counts, counts)
    return np.asarray(matrix.indices[offsets + np.arange(counts.sum())], dtype=np.intp)
