from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from numpy.typing import ArrayLike

from ...graphs.graph import Graph
from ...method_registry import MethodRegistry
from .method import NeighborGraphMethod


class NeighborGraphBuilder(ABC):
    """
    Links nearby points of a point cloud into a graph, one node per point.

    Each concrete subclass names its method in the class statement, which registers it so
    that :class:`NeighborGraphConfig` can build it from a config section.

    Attributes
    ----------
    method : NeighborGraphMethod
        The method the subclass implements.
    """

    method: ClassVar[NeighborGraphMethod]
    implementations: ClassVar[MethodRegistry[NeighborGraphMethod, NeighborGraphBuilder]] = (
        MethodRegistry()
    )

    def __init_subclass__(cls, *, method: NeighborGraphMethod, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls.method = method
        NeighborGraphBuilder.implementations.register(method, cls)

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
