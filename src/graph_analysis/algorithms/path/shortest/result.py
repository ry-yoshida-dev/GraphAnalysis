from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, IndexArray

from ..predecessor import predecessor_path


@dataclass(frozen=True)
class ShortestPaths:
    """
    Shortest path distances and trees from a set of source nodes.

    Attributes
    ----------
    sources : IndexArray
        Source nodes, with shape ``(S,)``.
    distances : Float64Array
        ``distances[i, v]`` is the length of a shortest path from ``sources[i]`` to node
        ``v``, with shape ``(S, N)``. ``inf`` where ``v`` is unreachable.
    predecessors : IndexArray
        ``predecessors[i, v]`` is the node before ``v`` on that path, with shape ``(S, N)``.
        Negative for the source itself and for unreachable nodes.
    """

    sources: IndexArray
    distances: Float64Array
    predecessors: IndexArray

    def __post_init__(self) -> None:
        if self.distances.ndim != 2 or self.distances.shape != self.predecessors.shape:
            raise ValueError(
                f"distances and predecessors must be two-dimensional with the same shape, got "
                f"{self.distances.shape} and {self.predecessors.shape}"
            )
        if self.sources.shape != (self.distances.shape[0],):
            raise ValueError(
                f"sources must have one entry per row, got {self.sources.shape} for "
                f"{self.distances.shape[0]} rows"
            )

    @property
    def is_reachable(self) -> BoolArray:
        """
        Which nodes each source reaches.

        Returns
        -------
        BoolArray
            ``(S, N)`` mask of finite distances.
        """
        return np.isfinite(self.distances)

    def path(self, source: int, target: int) -> IndexArray:
        """
        Nodes along a shortest path.

        Parameters
        ----------
        source : int
            One of :attr:`sources`.
        target : int
            Node the path ends at.

        Returns
        -------
        IndexArray
            Nodes from ``source`` to ``target``, both included. Empty when ``target`` is
            unreachable.

        Raises
        ------
        ValueError
            If ``source`` is not a source or ``target`` is out of range.
        """
        rows = np.flatnonzero(self.sources == source)
        if rows.size == 0:
            raise ValueError(f"node {source} is not one of the sources")
        node_count = self.distances.shape[1]
        if not 0 <= target < node_count:
            raise ValueError(f"target must lie in [0, {node_count}), got {target}")
        row = int(rows[0])
        if not np.isfinite(self.distances[row, target]):
            return np.empty(0, dtype=np.intp)
        return predecessor_path(self.predecessors[row], source, target)
