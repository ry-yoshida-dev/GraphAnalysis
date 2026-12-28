from __future__ import annotations

import numpy as np
from array_type import Float64Array
from numpy.typing import ArrayLike

from .coordinates import stored_coordinates
from .type_alias import SparseMatrix


def stored_entries(matrix: SparseMatrix, rows: ArrayLike, columns: ArrayLike) -> Float64Array:
    """
    Look up stored entries of a canonical CSR matrix.

    A canonical CSR matrix stores its entries ordered by row, then column, so the key
    ``row * columns + column`` is sorted and every lookup is one binary search, ``O(log M)``.
    Unlike indexing, this tells a stored zero, such as an edge of weight zero, from a missing
    entry.

    Parameters
    ----------
    matrix : SparseMatrix
        Canonical CSR matrix, with sorted indices and no duplicates.
    rows : ArrayLike
        Row of each entry, with shape ``(K,)``.
    columns : ArrayLike
        Column of each entry, with shape ``(K,)``.

    Returns
    -------
    Float64Array
        Value of each entry, with shape ``(K,)``.

    Raises
    ------
    ValueError
        If the arrays differ in shape or an entry is not stored.
    """
    row_array = np.asarray(rows, dtype=np.int64).ravel()
    column_array = np.asarray(columns, dtype=np.int64).ravel()
    if row_array.shape != column_array.shape:
        raise ValueError(
            f"rows and columns must have the same shape, got {row_array.shape} and "
            f"{column_array.shape}"
        )
    width = max(int(matrix.shape[1]), 1)
    stored_rows, stored_columns = stored_coordinates(matrix)
    stored_keys = stored_rows.astype(np.int64) * width + stored_columns
    query_keys = row_array * width + column_array
    positions = np.searchsorted(stored_keys, query_keys)
    is_stored = positions < stored_keys.size
    is_stored[is_stored] = stored_keys[positions[is_stored]] == query_keys[is_stored]
    if not np.all(is_stored):
        raise ValueError("an entry asked for is not stored in the matrix")
    return matrix.data[positions].astype(np.float64)
