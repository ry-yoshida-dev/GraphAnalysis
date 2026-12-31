from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, IndexArray


@dataclass(frozen=True)
class LongestPaths:
    """
    For every node of a directed acyclic graph, the longest path that ends there.

    Attributes
    ----------
    distances : Float64Array
        Length of that path, with shape ``(N,)``: when tasks are edges, the earliest time the
        node can be reached. ``-inf`` where no path from the chosen sources ends.
    predecessors : IndexArray
        Node before each node on that path, with shape ``(N,)``. Negative where the path starts.
    """

    distances: Float64Array
    predecessors: IndexArray

    @property
    def length(self) -> float:
        """
        Length of the longest path of the graph, the critical path.

        Returns
        -------
        float
            Largest distance, ``-inf`` without nodes.
        """
        return float(self.distances.max(initial=-np.inf))

    def path(self, target: int | None = None) -> IndexArray:
        """
        Nodes along the longest path to a node.

        Parameters
        ----------
        target : int | None
            Node the path ends at. ``None`` takes the critical path, the longest of all.

        Returns
        -------
        IndexArray
            Nodes from the start of the path to its end, both included. Empty when no path ends
            at ``target``.

        Raises
        ------
        ValueError
            If ``target`` is out of range.
        """
        node_count = self.distances.shape[0]
        if target is None:
            if node_count == 0:
                return np.empty(0, dtype=np.intp)
            target = int(np.argmax(self.distances))
        if not 0 <= target < node_count:
            raise ValueError(f"target must lie in [0, {node_count}), got {target}")
        if np.isneginf(self.distances[target]):
            return np.empty(0, dtype=np.intp)
        nodes = [target]
        while self.predecessors[nodes[-1]] >= 0:
            nodes.append(int(self.predecessors[nodes[-1]]))
        return np.array(nodes[::-1], dtype=np.intp)
