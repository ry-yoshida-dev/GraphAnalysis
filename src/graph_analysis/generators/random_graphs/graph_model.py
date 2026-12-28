from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from ...matrix.matrices.adjacency import AdjacencyMatrix
from ...method_registry import MethodRegistry
from .method import GraphModelMethod


class GraphModel(ABC):
    """
    A random graph model.

    Each model takes a ``random_seed``: a seed makes every call return the same graph, and
    ``None`` draws a new graph on every call.

    Each concrete subclass names its method in the class statement, which registers it so
    that :class:`GraphModelConfig` can build it from a config section.

    Attributes
    ----------
    method : GraphModelMethod
        The method the subclass implements.
    """

    method: ClassVar[GraphModelMethod]
    implementations: ClassVar[MethodRegistry[GraphModelMethod, GraphModel]] = MethodRegistry()

    def __init_subclass__(cls, *, method: GraphModelMethod, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls.method = method
        GraphModel.implementations.register(method, cls)

    @abstractmethod
    def generate(self) -> AdjacencyMatrix:
        """
        Draw a graph.

        Returns
        -------
        AdjacencyMatrix
            The graph.
        """
