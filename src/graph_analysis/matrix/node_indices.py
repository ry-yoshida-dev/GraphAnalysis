from __future__ import annotations

import numpy as np
from array_type import IndexArray
from numpy.typing import ArrayLike


def validate_node_indices(nodes: ArrayLike | None, node_count: int) -> IndexArray:
    """
    Check that node indices are integers in range.

    Parameters
    ----------
    nodes : ArrayLike | None
        Node indices, or ``None`` for every node.
    node_count : int
        Number of nodes in the graph.

    Returns
    -------
    IndexArray
        The nodes as a one-dimensional array.

    Raises
    ------
    ValueError
        If a node is not an integer or out of range.
    """
    if nodes is None:
        return np.arange(node_count, dtype=np.intp)
    array = np.atleast_1d(np.asarray(nodes))
    if array.size > 0 and not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"nodes must be integer indices, got dtype {array.dtype}")
    indices = array.astype(np.intp, copy=False).ravel()
    if indices.size > 0 and (indices.min() < 0 or indices.max() >= node_count):
        raise ValueError(f"nodes must lie in [0, {node_count}), got a node out of range")
    return indices
