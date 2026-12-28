from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from array_type import Float64Array

from ..matrix.matrices.adjacency import AdjacencyMatrix
from ..method_registry import MethodRegistry
from .method import LayoutMethod


class Layout(ABC):
    """
    Places the nodes of a graph in the plane.

    Each concrete subclass names its method in the class statement, which registers it so
    that :class:`LayoutConfig` can build it from a config section.

    Attributes
    ----------
    method : LayoutMethod
        The method the subclass implements.
    """

    method: ClassVar[LayoutMethod]
    implementations: ClassVar[MethodRegistry[LayoutMethod, Layout]] = MethodRegistry()

    def __init_subclass__(cls, *, method: LayoutMethod, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls.method = method
        Layout.implementations.register(method, cls)

    @abstractmethod
    def compute(self, adjacency: AdjacencyMatrix) -> Float64Array:
        """
        Place every node.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to lay out.

        Returns
        -------
        Float64Array
            The x and y coordinates of each node, y pointing up, with shape ``(N, 2)``.
        """
