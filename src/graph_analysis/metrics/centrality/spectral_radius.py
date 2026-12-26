from __future__ import annotations

import numpy as np
from array_type import IndexArray
from scipy.sparse import csgraph
from scipy.sparse.linalg import eigs

from ...matrices.type_alias import SparseMatrix

# ARPACK computes fewer eigenvalues than the matrix size minus one; smaller cores go dense.
MINIMUM_ARPACK_SIZE = 3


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
