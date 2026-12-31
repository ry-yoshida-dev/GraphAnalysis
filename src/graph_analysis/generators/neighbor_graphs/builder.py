from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from array_type import Float64Array
from numpy.typing import ArrayLike

from ...matrix.matrices.weight import WeightMatrix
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
    def build(self, points: ArrayLike) -> WeightMatrix:
        """
        Build the graph.

        Parameters
        ----------
        points : ArrayLike
            Coordinates with shape ``(N, D)``.

        Returns
        -------
        WeightMatrix
            The graph, with node ``i`` for point ``i``.
        """

    @staticmethod
    def _validate_points(points: ArrayLike) -> Float64Array:
        """
        Validate a point cloud.

        Parameters
        ----------
        points : ArrayLike
            Coordinates with shape ``(N, D)``, ``D`` at least one.

        Returns
        -------
        Float64Array
            The coordinates as a float array.

        Raises
        ------
        ValueError
            If the array is not two-dimensional, has no coordinates per point, or a coordinate
            is not finite.
        """
        array = np.asarray(points, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] == 0:
            raise ValueError(f"points must have shape (N, D) with D >= 1, got {array.shape}")
        if not np.all(np.isfinite(array)):
            raise ValueError("point coordinates must be finite")
        return array
