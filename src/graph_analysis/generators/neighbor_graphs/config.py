from __future__ import annotations

from ...method_config import MethodConfig
from ...method_registry import MethodRegistry
from .builder import NeighborGraphBuilder
from .method import NeighborGraphMethod


class NeighborGraphConfig(MethodConfig[NeighborGraphMethod, NeighborGraphBuilder]):
    """
    A neighbor graph rule and its parameters.

    Written as ``{method: radius, parameters: {radius: 0.5}}``.
    """

    @staticmethod
    def implementations() -> MethodRegistry[NeighborGraphMethod, NeighborGraphBuilder]:
        """
        Get the registered implementations.

        Returns
        -------
        MethodRegistry[NeighborGraphMethod, NeighborGraphBuilder]
            The implementations by method.
        """
        return NeighborGraphBuilder.implementations
