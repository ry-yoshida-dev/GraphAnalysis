from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from ...matrix.matrices.adjacency import AdjacencyMatrix
from ...method_registry import MethodRegistry
from .method import GraphModelMethod

# Offsets of node pairs reach 2 N^2, which must stay within 64-bit integers.
MAXIMUM_NODE_COUNT = 2_000_000_000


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

    @staticmethod
    def _validate_node_count(node_count: int) -> None:
        """
        Check a node count for sampling node pairs.

        Parameters
        ----------
        node_count : int
            Number of nodes.

        Raises
        ------
        ValueError
            If the count is negative or beyond ``MAXIMUM_NODE_COUNT``.
        """
        if not 0 <= node_count <= MAXIMUM_NODE_COUNT:
            raise ValueError(f"node counts must lie in [0, {MAXIMUM_NODE_COUNT}], got {node_count}")
