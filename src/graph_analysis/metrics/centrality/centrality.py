from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from array_type import Float64Array

from ...matrix.matrices.adjacency import AdjacencyMatrix
from ...method_registry import MethodRegistry
from .method import CentralityMethod


class Centrality(ABC):
    """
    Scores how central each node of a graph is.

    Each concrete subclass names its method in the class statement, which registers it so
    that :class:`CentralityConfig` can build it from a config section.

    Attributes
    ----------
    method : CentralityMethod
        The method the subclass implements.
    """

    method: ClassVar[CentralityMethod]
    implementations: ClassVar[MethodRegistry[CentralityMethod, Centrality]] = MethodRegistry()

    def __init_subclass__(cls, *, method: CentralityMethod, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls.method = method
        Centrality.implementations.register(method, cls)

    @abstractmethod
    def compute(self, adjacency: AdjacencyMatrix) -> Float64Array:
        """
        Score every node.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to analyze.

        Returns
        -------
        Float64Array
            Centrality of each node, with shape ``(N,)``.
        """
