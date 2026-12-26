from __future__ import annotations

import numpy as np
from array_type import IndexArray
from scipy.sparse import csgraph, csr_array
from scipy.sparse.linalg import eigs

from ...matrices.type_alias import SparseMatrix

# ARPACK computes fewer eigenvalues than the matrix size minus one; smaller cores go dense.
MINIMUM_ARPACK_SIZE = 3

# Power steps that tighten the Collatz-Wielandt bounds of a nonnegative matrix.
BOUND_ITERATION_COUNT = 32


def cyclic_nodes(matrix: SparseMatrix) -> IndexArray:
    """
    Nodes that lie on a cycle of nonzero entries.

    These are the nodes of strongly connected components with more than one node, and the
    nodes with a nonzero self-loop. Ordering the components topologically makes the matrix
    block triangular, so every nonzero eigenvalue belongs to the block of these nodes; with
    none of them, as in a DAG, the matrix is nilpotent.

    Parameters
    ----------
    matrix : SparseMatrix
        Square ``(N, N)`` matrix. Explicitly stored zeros are not edges here.

    Returns
    -------
    IndexArray
        The nodes, ascending.
    """
    pattern = matrix.copy()
    pattern.eliminate_zeros()
    count, labels = csgraph.connected_components(pattern, directed=True, connection="strong")
    sizes = np.bincount(labels, minlength=count)
    is_looped = pattern.diagonal() != 0.0
    return np.flatnonzero((sizes[labels] > 1) | is_looped).astype(np.intp)


def spectral_radius(matrix: SparseMatrix) -> float:
    """
    Largest absolute eigenvalue of a sparse matrix.

    Computed with ARPACK on the block of :func:`cyclic_nodes` only, which has the same
    spectral radius; a nilpotent matrix, on which ARPACK cannot converge, gives zero at once.

    Parameters
    ----------
    matrix : SparseMatrix
        Square ``(N, N)`` matrix.

    Returns
    -------
    float
        The spectral radius.
    """
    nodes = cyclic_nodes(matrix)
    if nodes.size == 0:
        return 0.0
    core: SparseMatrix = matrix[nodes][:, nodes]
    if nodes.size < MINIMUM_ARPACK_SIZE:
        return float(np.max(np.abs(np.linalg.eigvals(core.toarray()))))
    start = np.ones(nodes.size, dtype=np.float64)
    values = eigs(core, k=1, which="LM", v0=start, return_eigenvectors=False)
    return float(np.abs(values[0]))


def perron_root_bounds(
    matrix: SparseMatrix, iteration_count: int = BOUND_ITERATION_COUNT
) -> tuple[float, float]:
    """
    Lower and upper bounds on the spectral radius of a nonnegative sparse matrix.

    Dropping the entries between strongly connected components leaves the spectral radius
    unchanged, and each remaining block is irreducible, so for any positive ``x`` its
    radius lies between the smallest and the largest ratio ``(B x)_i / x_i`` over its
    nodes (Collatz-Wielandt). Power steps with ``B + I``, which is primitive, tighten the
    bounds; a periodic graph, such as a cycle, gets valid but possibly loose ones.

    Parameters
    ----------
    matrix : SparseMatrix
        Square ``(N, N)`` matrix with nonnegative entries.
    iteration_count : int
        Power steps to take, nonnegative.

    Returns
    -------
    tuple[float, float]
        Bounds ``(lower, upper)`` with ``lower <= rho <= upper``; both zero for a
        nilpotent matrix.
    """
    if iteration_count < 0:
        raise ValueError(f"iteration_count must be non-negative, got {iteration_count}")
    nodes = cyclic_nodes(matrix)
    if nodes.size == 0:
        return 0.0, 0.0
    core: SparseMatrix = matrix[nodes][:, nodes]
    core.eliminate_zeros()
    count, labels = csgraph.connected_components(core, directed=True, connection="strong")
    entries = core.tocoo()
    is_internal = labels[entries.row] == labels[entries.col]
    block: SparseMatrix = csr_array(
        (entries.data[is_internal], (entries.row[is_internal], entries.col[is_internal])),
        shape=core.shape,
    )
    vector = np.ones(nodes.size, dtype=np.float64)
    lower, upper = 0.0, np.inf
    # The bounds hold at every step but need not tighten monotonically on periodic blocks,
    # so the best seen is kept.
    for step in range(iteration_count + 1):
        product = np.asarray(block @ vector, dtype=np.float64)
        ratios = product / vector
        lowest = np.full(count, np.inf)
        highest = np.zeros(count, dtype=np.float64)
        np.minimum.at(lowest, labels, ratios)
        np.maximum.at(highest, labels, ratios)
        lower, upper = max(lower, float(lowest.max())), min(upper, float(highest.max()))
        if step == iteration_count:
            break
        vector = vector + product
        largest = np.zeros(count, dtype=np.float64)
        np.maximum.at(largest, labels, vector)
        vector = vector / largest[labels]
    return lower, upper
