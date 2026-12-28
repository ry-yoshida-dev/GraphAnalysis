from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from ...matrix.matrices.adjacency import AdjacencyMatrix
from ...method_registry import MethodRegistry
from ..node_partition import NodePartition
from .method import CommunityDetectionMethod


class CommunityDetector(ABC):
    """
    Splits the nodes of a graph into communities, densely connected groups.

    Each concrete subclass names its method in the class statement, which registers it so
    that :class:`CommunityDetectionConfig` can build it from a config section.

    Attributes
    ----------
    method : CommunityDetectionMethod
        The method the detector implements.
    """

    method: ClassVar[CommunityDetectionMethod]
    implementations: ClassVar[MethodRegistry[CommunityDetectionMethod, CommunityDetector]] = (
        MethodRegistry()
    )

    def __init_subclass__(cls, *, method: CommunityDetectionMethod, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls.method = method
        CommunityDetector.implementations.register(method, cls)

    @abstractmethod
    def detect(self, adjacency: AdjacencyMatrix) -> NodePartition:
        """
        Find communities.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to analyze, with non-negative weights when they are used.

        Returns
        -------
        NodePartition
            The communities, numbered in the order their first node appears.
        """
