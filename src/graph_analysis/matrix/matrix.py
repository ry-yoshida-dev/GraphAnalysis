from __future__ import annotations

import numpy as np
from array_type import Float64Array, IndexArray
from numpy.typing import ArrayLike
from scipy.sparse import csr_array

from .coordinates import compressed_matrix, stored_coordinates
from .type_alias import SparseInput, SparseMatrix


class Matrix:
    """
    A matrix that describes a graph, held as a canonical, read-only CSR array.

    Canonical means float64 values, sorted indices and no repeated entries. A stored entry
    is meaningful even when it is zero: in a weight matrix it is an edge of weight zero.
    The arrays are read-only, so a matrix can be shared without copies. Subclasses name
    which matrix of the graph this is and carry what is known about it.

    Parameters
    ----------
    matrix : SparseInput
        Two-dimensional sparse matrix. It is copied; repeated entries of a COO matrix are
        added.

    Raises
    ------
    ValueError
        If an entry is not finite.
    """

    def __init__(self, matrix: SparseInput) -> None:
        canonical = self._canonical(matrix)
        if not np.all(np.isfinite(canonical.data)):
            raise ValueError(f"{type(self).__name__} entries must be finite")
        for array in (canonical.data, canonical.indices, canonical.indptr):
            array.flags.writeable = False
        self._sparse: SparseMatrix = canonical

    @property
    def sparse(self) -> SparseMatrix:
        """
        The matrix as a SciPy sparse array.

        Returns
        -------
        SparseMatrix
            Read-only canonical CSR array.
        """
        return self._sparse

    @property
    def shape(self) -> tuple[int, int]:
        """
        Number of rows and columns.

        Returns
        -------
        tuple[int, int]
            The shape.
        """
        return (int(self._sparse.shape[0]), int(self._sparse.shape[1]))

    @property
    def stored_count(self) -> int:
        """
        Number of stored entries.

        Returns
        -------
        int
            Stored entries, including stored zeros.
        """
        return int(self._sparse.nnz)

    def entries(self, rows: ArrayLike, columns: ArrayLike) -> Float64Array:
        """
        Values of stored entries.

        Unlike indexing the sparse array, a missing entry is an error rather than zero, so
        a stored zero is told from an absent one.

        Parameters
        ----------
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
        width = max(self.shape[1], 1)
        stored_rows, stored_columns = self.row_and_column_indices()
        # Entries are ordered by row, then column, so these keys are sorted and every lookup is one
        # binary search.
        stored_keys = stored_rows.astype(np.int64) * width + stored_columns
        query_keys = row_array * width + column_array
        positions = np.searchsorted(stored_keys, query_keys)
        is_stored = positions < stored_keys.size
        is_stored[is_stored] = stored_keys[positions[is_stored]] == query_keys[is_stored]
        if not np.all(is_stored):
            raise ValueError("an entry asked for is not stored in the matrix")
        return self._sparse.data[positions].astype(np.float64)

    def to_dense(self, fill_value: float = 0.0) -> Float64Array:
        """
        Convert to a dense array.

        Parameters
        ----------
        fill_value : float
            Value written where no entry is stored, such as ``0``, ``inf`` or ``nan``.

        Returns
        -------
        Float64Array
            Array with :attr:`shape`.
        """
        dense = np.full(self.shape, fill_value, dtype=np.float64)
        dense[self.row_and_column_indices()] = self._sparse.data
        return dense

    def row_and_column_indices(self) -> tuple[IndexArray, IndexArray]:
        """
        Row and column of every stored entry, in storage order.

        Returns
        -------
        tuple[IndexArray, IndexArray]
            Rows and columns, each with shape ``(M,)``.
        """
        return stored_coordinates(self._sparse)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(shape={self.shape}, stored_count={self.stored_count})"

    @staticmethod
    def _canonical(matrix: SparseInput) -> SparseMatrix:
        # astype copies, so summing in place leaves the input untouched.
        converted = csr_array(matrix).astype(np.float64)
        converted.sum_duplicates()
        return compressed_matrix(
            np.asarray(converted.data, dtype=np.float64),
            converted.indices,
            converted.indptr,
            (int(converted.shape[0]), int(converted.shape[1])),
        )
