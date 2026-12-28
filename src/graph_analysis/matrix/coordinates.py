from __future__ import annotations

import numpy as np
from array_type import Float64Array, IndexArray
from numpy.typing import ArrayLike
from scipy.sparse import coo_array, csr_array

from .type_alias import SparseInput, SparseMatrix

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
    if index_dtype(shape, entry_values.size) == np.dtype(np.int32):
        matrix = coo_array(
            (entry_values, (entry_rows.astype(np.int32), entry_columns.astype(np.int32))),
            shape=shape,
        ).tocsr()
    else:
        matrix = coo_array((entry_values, (entry_rows, entry_columns)), shape=shape).tocsr()
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix


def index_dtype(shape: tuple[int, int], entry_count: int) -> np.dtype[np.signedinteger]:
    """
    Integer type of the indices of a CSR matrix.

    Parameters
    ----------
    shape : tuple[int, int]
        Shape of the matrix.
    entry_count : int
        Number of stored entries.

    Returns
    -------
    np.dtype[np.signedinteger]
        32-bit integers when the shape and the number of entries fit in them, else 64-bit.
    """
    if max(*shape, entry_count) <= INT32_LIMIT:
        return np.dtype(np.int32)
    return np.dtype(np.int64)


def canonical_matrix(matrix: SparseInput) -> SparseMatrix:
    """
    Copy a sparse matrix into a canonical CSR matrix.

    Parameters
    ----------
    matrix : SparseInput
        Two-dimensional sparse matrix. Repeated entries are added; stored zeros are kept.

    Returns
    -------
    SparseMatrix
        A new CSR matrix of float64 values with sorted indices, no repeated entries, and
        32-bit indices when the shape and the number of entries allow them.
    """
    # astype copies, so summing in place leaves the input untouched.
    converted = csr_array(matrix).astype(np.float64)
    converted.sum_duplicates()
    return compressed_matrix(
        np.asarray(converted.data, dtype=np.float64),
        converted.indices,
        converted.indptr,
        (int(converted.shape[0]), int(converted.shape[1])),
    )


def grouped_matrix(
    values: ArrayLike, rows: ArrayLike, columns: ArrayLike, shape: tuple[int, int]
) -> SparseMatrix:
    """
    Build a CSR matrix from coordinates, keeping repeated coordinates side by side.

    Entries are sorted by row and then by column, so the entries that share a coordinate
    are adjacent and can be combined by any rule; :func:`coordinate_matrix` adds them.

    Parameters
    ----------
    values : ArrayLike
        Value of each entry, with shape ``(M,)``.
    rows : ArrayLike
        Row of each entry, with shape ``(M,)``, in ``[0, shape[0])``.
    columns : ArrayLike
        Column of each entry, with shape ``(M,)``, in ``[0, shape[1])``.
    shape : tuple[int, int]
        Shape of the matrix.

    Returns
    -------
    SparseMatrix
        The matrix, with every entry stored, repeated ones included.
    """
    entry_values: Float64Array = np.asarray(values, dtype=np.float64).ravel()
    dtype = index_dtype(shape, entry_values.size)
    entry_rows = np.asarray(rows).ravel().astype(dtype, copy=False)
    entry_columns = np.asarray(columns).ravel().astype(dtype, copy=False)
    entries = coo_array((entry_values, (entry_rows, entry_columns)), shape=shape)
    # Declaring the entries canonical stops SciPy from adding repeated coordinates; the
    # conversion is then a counting sort by row that keeps every entry.
    entries.has_canonical_format = True
    converted = entries.tocsr()
    matrix = compressed_matrix(
        np.asarray(converted.data, dtype=np.float64), converted.indices, converted.indptr, shape
    )
    matrix.sort_indices()
    return matrix


def compressed_matrix(
    data: Float64Array, indices: ArrayLike, indptr: ArrayLike, shape: tuple[int, int]
) -> SparseMatrix:
    """
    Wrap CSR arrays in a matrix with the index type of :func:`index_dtype`.

    Parameters
    ----------
    data : Float64Array
        Stored values, with shape ``(M,)``.
    indices : ArrayLike
        Column of each stored value, with shape ``(M,)``.
    indptr : ArrayLike
        Where each row starts in ``data``, with shape ``(R + 1,)``.
    shape : tuple[int, int]
        Shape of the matrix.

    Returns
    -------
    SparseMatrix
        The matrix, sharing the arrays whose type already fits.
    """
    dtype = index_dtype(shape, data.size)
    index_array: IndexArray = np.asarray(indices).astype(dtype, copy=False)
    pointer_array: IndexArray = np.asarray(indptr).astype(dtype, copy=False)
    matrix: SparseMatrix = csr_array(
        (data, index_array, pointer_array), shape=shape, dtype=np.float64
    )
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
