from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array
from parameter_validator import ParameterValidator

from ...algorithms.connectivity import ComponentFinder
from ...algorithms.path import NearestSourceFinder
from ...matrix.matrices.adjacency import AdjacencyMatrix
from ...matrix.matrices.degree import DegreeMatrix
from ..layout import Layout
from ..method import LayoutMethod


@dataclass(frozen=True)
class BipartiteLayout(Layout, method=LayoutMethod.BIPARTITE):
    """
    The two sides of a bipartite graph in two columns, ordered to reduce edge crossings.

    The sides are found from the edges: the lowest node of every connected component is on
    the left, and so is every node without edges. Each pass orders one side by the mean
    height of its neighbors on the other.

    Attributes
    ----------
    aspect_ratio : float
        Distance between the columns over their height, positive.
    iteration_count : int
        Number of ordering passes over both sides; zero keeps the index order.
    """

    aspect_ratio: float = 1.0
    iteration_count: int = 20

    def __post_init__(self) -> None:
        ParameterValidator.require_finite_numbers(aspect_ratio=self.aspect_ratio)
        ParameterValidator.require_integers(iteration_count=self.iteration_count)
        if not self.aspect_ratio > 0.0:
            raise ValueError(f"aspect_ratio must be positive, got {self.aspect_ratio}")
        if self.iteration_count < 0:
            raise ValueError(f"iteration_count must be non-negative, got {self.iteration_count}")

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
            Coordinates with shape ``(N, 2)``.

        Raises
        ------
        ValueError
            If the graph has an odd cycle, so it is not bipartite.
        """
        if adjacency.node_count == 0:
            return np.zeros((0, 2), dtype=np.float64)
        undirected = adjacency.symmetrized()
        is_right = self._right_side(undirected)
        left, right = np.flatnonzero(~is_right), np.flatnonzero(is_right)
        height = float(max(left.size, right.size))
        y = np.empty(adjacency.node_count, dtype=np.float64)
        y[left], y[right] = self._heights(left.size, height), self._heights(right.size, height)
        neighbors = undirected.to_adjacency().sparse
        degrees = DegreeMatrix.from_adjacency(undirected).degrees
        for _ in range(self.iteration_count):
            for side in (right, left):
                totals = np.asarray(neighbors @ y, dtype=np.float64)
                means = np.divide(totals, degrees, out=y.copy(), where=degrees > 0.0)
                y[side[np.argsort(-means[side], kind="stable")]] = self._heights(side.size, height)
        x = np.where(is_right, height * self.aspect_ratio, 0.0)
        return np.column_stack([x, y])

    @staticmethod
    def _right_side(adjacency: AdjacencyMatrix) -> BoolArray:
        # Sides alternate with the number of edges from any one node of the component.
        labels = ComponentFinder().find(adjacency).labels
        first_nodes = np.unique(labels, return_index=True)[1]
        hops = NearestSourceFinder(is_weighted=False).find(adjacency, first_nodes).distances
        is_right = np.asarray(hops % 2 == 1, dtype=np.bool_)
        edges = adjacency.edges()
        if np.any(is_right[edges.sources] == is_right[edges.targets]):
            raise ValueError("the graph has an odd cycle, so it is not bipartite")
        return is_right

    @staticmethod
    def _heights(count: int, height: float) -> Float64Array:
        # Evenly spread from the top, with half a step free at both ends.
        return height * (1.0 - (np.arange(count) + 0.5) / max(count, 1))
