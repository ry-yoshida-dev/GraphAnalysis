from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray

from ..path.predecessor import predecessor_path


@dataclass(frozen=True)
class Traversal:
    """
    The nodes a traversal reached, in visiting order, and the tree it grew.

    Attributes
    ----------
    start : int
        Node the traversal started from.
    order : IndexArray
        Reached nodes in the order visited, starting with ``start``.
    predecessors : IndexArray
        Parent of each node in the traversal tree, with shape ``(N,)``. Negative for the
        start and for unreached nodes.
    """

    start: int
    order: IndexArray
    predecessors: IndexArray

    def __post_init__(self) -> None:
        if self.order.ndim != 1 or self.predecessors.ndim != 1:
            raise ValueError("order and predecessors must be one-dimensional")
        if self.order.size == 0 or int(self.order[0]) != self.start:
            raise ValueError("order must begin with the start node")

    def path(self, target: int) -> IndexArray:
        """
        Nodes along the tree path from the start to a target.

        Parameters
        ----------
        target : int
            Node the path ends at.

        Returns
        -------
        IndexArray
            Nodes from the start to ``target``, both included. Empty when ``target`` was not
            reached.

        Raises
        ------
        ValueError
            If ``target`` is out of range.
        """
        node_count = self.predecessors.shape[0]
        if not 0 <= target < node_count:
            raise ValueError(f"target must lie in [0, {node_count}), got {target}")
        if target != self.start and self.predecessors[target] < 0:
            return np.empty(0, dtype=np.intp)
        return predecessor_path(self.predecessors, self.start, target)
