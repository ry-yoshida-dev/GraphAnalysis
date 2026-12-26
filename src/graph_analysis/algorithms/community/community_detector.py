from __future__ import annotations

from abc import ABC, abstractmethod

from ...graphs.graph import Graph
from ...graphs.nodes.partition import NodePartition


class CommunityDetector(ABC):
    """Splits the nodes of a graph into communities, densely connected groups."""

    @abstractmethod
    def detect(self, graph: Graph, is_weighted: bool) -> NodePartition:
        """
        Find communities.

        Parameters
        ----------
        graph : Graph
            Graph to analyze, with non-negative weights when they are used.
        is_weighted : bool
            Whether edges count by their weight, or each as one.

        Returns
        -------
        NodePartition
            The communities, numbered in the order their first node appears.
        """
