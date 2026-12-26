from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, IndexArray

from ..predecessor import predecessor_path


@dataclass(frozen=True)
class NearestSources:
    """
    For every node, the closest of several sources and the shortest path from it.

    Attributes
    ----------
    distances : Float64Array
        Distance from each node's nearest source, with shape ``(N,)``. ``inf`` where no
        source reaches the node.
    nearest_sources : IndexArray
        Source closest to each node, with shape ``(N,)``. Negative where no source reaches
        the node.
    predecessors : IndexArray
        Node before each node on its path from the nearest source, with shape ``(N,)``.
        Negative for the sources and for unreachable nodes.
    """

    distances: Float64Array
    nearest_sources: IndexArray
    predecessors: IndexArray

    def __post_init__(self) -> None:
        shapes = (self.distances.shape, self.nearest_sources.shape, self.predecessors.shape)
        if len(set(shapes)) != 1 or self.distances.ndim != 1:
            raise ValueError(f"arrays must be one-dimensional with the same shape, got {shapes}")

    def path(self, target: int) -> IndexArray:
        """
        Nodes along the shortest path from the nearest source to a target.

        Parameters
        ----------
        target : int
            Node the path ends at.

        Returns
        -------
        IndexArray
            Nodes from the nearest source to ``target``, both included. Empty when no source
            reaches ``target``.

        Raises
        ------
        ValueError
            If ``target`` is out of range.
        """
        node_count = self.distances.shape[0]
        if not 0 <= target < node_count:
            raise ValueError(f"target must lie in [0, {node_count}), got {target}")
        source = int(self.nearest_sources[target])
        if source < 0:
            return np.empty(0, dtype=np.intp)
        return predecessor_path(self.predecessors, source, target)
