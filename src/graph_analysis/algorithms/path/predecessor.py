from __future__ import annotations

import numpy as np
from array_type import IndexArray, IntegerArray


def predecessor_path(predecessors: IntegerArray, source: int, target: int) -> IndexArray:
    """
    Follow a predecessor array back from a target to its source.

    Parameters
    ----------
    predecessors : IntegerArray
        Node before each node on its path from ``source``, with shape ``(N,)``.
    source : int
        Node the path starts at.
    target : int
        Node the path ends at, reachable from ``source``.

    Returns
    -------
    IndexArray
        Nodes from ``source`` to ``target``, both included.

    Raises
    ------
    ValueError
        If the predecessors do not lead from ``target`` back to ``source``.
    """
    nodes: list[int] = [target]
    node = target
    while node != source:
        node = int(predecessors[node])
        if node < 0 or len(nodes) > predecessors.shape[0]:
            raise ValueError(f"the predecessors do not lead from {target} back to {source}")
        nodes.append(node)
    return np.array(nodes[::-1], dtype=np.intp)
