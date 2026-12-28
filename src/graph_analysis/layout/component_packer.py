from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from ..algorithms.connectivity import ComponentFinder
from ..matrix.matrices.adjacency import AdjacencyMatrix


@dataclass(frozen=True)
class ComponentPacker:
    """
    Lays out each connected component on its own and packs the results side by side.

    Layouts based on distances or eigenvectors say nothing about where unconnected parts lie
    relative to each other. The bounding boxes go into rows, tallest first, filling roughly a
    square.

    Attributes
    ----------
    gap : float
        Space between neighboring components, positive, in units of the layout.
    """

    gap: float = 1.0

    def __post_init__(self) -> None:
        ParameterValidator.require_finite_numbers(gap=self.gap)
        if not self.gap > 0.0:
            raise ValueError(f"gap must be positive, got {self.gap}")

    def compute(
        self, adjacency: AdjacencyMatrix, place: Callable[[AdjacencyMatrix], Float64Array]
    ) -> Float64Array:
        """
        Place every node.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to lay out.
        place : Callable[[AdjacencyMatrix], Float64Array]
            Lays out one connected graph of at least two nodes, returning ``(N, 2)``
            coordinates.

        Returns
        -------
        Float64Array
            Coordinates with shape ``(N, 2)``.
        """
        positions = np.zeros((adjacency.node_count, 2), dtype=np.float64)
        if adjacency.node_count == 0:
            return positions
        partition = ComponentFinder().find(adjacency)
        components = partition.all_members()
        extents = np.zeros((partition.count, 2), dtype=np.float64)
        for label in np.flatnonzero(partition.sizes > 1).tolist():
            nodes = components[label]
            placed = place(
                adjacency if nodes.size == adjacency.node_count else adjacency.restricted(nodes)
            )
            placed = placed - placed.min(axis=0)
            positions[nodes] = placed
            extents[label] = placed.max(axis=0)
        return positions + self._offsets(extents)[partition.labels]

    def _offsets(self, extents: Float64Array) -> Float64Array:
        # Lower left corner of each box.
        padded = extents + self.gap
        row_width = max(float(padded[:, 0].max()), math.sqrt(float(padded.prod(axis=1).sum())))
        offsets = np.zeros_like(extents)
        x = y = row_height = 0.0
        for label in np.lexsort((-extents[:, 0], -extents[:, 1])).tolist():
            width, height = float(padded[label, 0]), float(padded[label, 1])
            # The tolerance keeps rounding from breaking a row that fits exactly.
            if x > 0.0 and x + width > row_width * (1.0 + 1e-9):
                x, y, row_height = 0.0, y - row_height, 0.0
            offsets[label] = x, y - height
            x += width
            row_height = max(row_height, height)
        return offsets
