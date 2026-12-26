from __future__ import annotations

from abc import ABC, abstractmethod

from ...graphs.graph import Graph


class GraphModel(ABC):
    """
    A random graph model.

    Each model takes a ``random_seed``: a seed makes every call return the same graph, and
    ``None`` draws a new graph on every call.
    """

    @abstractmethod
    def generate(self) -> Graph:
        """
        Draw a graph.

        Returns
        -------
        Graph
            The graph.
        """
