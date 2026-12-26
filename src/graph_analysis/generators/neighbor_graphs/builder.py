from __future__ import annotations

from abc import ABC, abstractmethod

from numpy.typing import ArrayLike

from ...graphs.graph import Graph


class NeighborGraphBuilder(ABC):
    """Links nearby points of a point cloud into a graph, one node per point."""

    @abstractmethod
    def build(self, points: ArrayLike) -> Graph:
        """
        Build the graph.

        Parameters
        ----------
        points : ArrayLike
            Coordinates with shape ``(N, D)``.

        Returns
        -------
        Graph
            The graph, with node ``i`` for point ``i``.
        """
