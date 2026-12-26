from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Float64Array

from ...graphs.graph import Graph


class Centrality(ABC):
    """Scores how central each node of a graph is."""

    @abstractmethod
    def compute(self, graph: Graph) -> Float64Array:
        """
        Score every node.

        Parameters
        ----------
        graph : Graph
            Graph to analyze.

        Returns
        -------
        Float64Array
            Centrality of each node, with shape ``(N,)``.
        """
