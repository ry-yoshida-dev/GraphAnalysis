from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from ...matrix.matrices.adjacency import AdjacencyMatrix
from ..layout import Layout
from ..method import LayoutMethod


@dataclass(frozen=True)
class CircularLayout(Layout, method=LayoutMethod.CIRCULAR):
    """
    Nodes evenly spaced on a circle, in index order, neighbors one unit of arc apart.

    Attributes
    ----------
    start_angle : float
        Angle of node 0 in degrees, counterclockwise from the positive x axis.
    is_clockwise : bool
        Whether the nodes run clockwise.
    """

    start_angle: float = 90.0
    is_clockwise: bool = True

    def __post_init__(self) -> None:
        ParameterValidator.require_finite_numbers(start_angle=self.start_angle)
        ParameterValidator.require_booleans(is_clockwise=self.is_clockwise)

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
            Coordinates with shape ``(N, 2)``, centered on the origin.
        """
        count = adjacency.node_count
        if count <= 1:
            return np.zeros((count, 2), dtype=np.float64)
        full_turn = -2.0 * math.pi if self.is_clockwise else 2.0 * math.pi
        angles = math.radians(self.start_angle) + full_turn * np.arange(count) / count
        radius = count / (2.0 * math.pi)
        x, y = radius * np.cos(angles), radius * np.sin(angles)
        return np.column_stack([x, y])
