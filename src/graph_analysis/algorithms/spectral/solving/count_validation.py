from __future__ import annotations

from ....matrices.type_alias import SparseMatrix


def validated_count(matrix: SparseMatrix, count: int, maximum_count: int) -> int:
    """
    Check a matrix is square and an eigenpair count is in range.

    Parameters
    ----------
    matrix : SparseMatrix
        Matrix to decompose.
    count : int
        Number of eigenpairs asked for.
    maximum_count : int
        Largest count the solver handles for this matrix, or ``count`` for no limit beyond
        the matrix size.

    Returns
    -------
    int
        Size of the matrix.

    Raises
    ------
    ValueError
        If the matrix is not square or the count is out of range.
    """
    rows, columns = matrix.shape
    if rows != columns:
        raise ValueError(f"matrix must be square, got shape {matrix.shape}")
    upper = min(rows, maximum_count)
    if not 1 <= count <= upper:
        raise ValueError(f"count must lie in [1, {upper}] for this solver, got {count}")
    return rows
