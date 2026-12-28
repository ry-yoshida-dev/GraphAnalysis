from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from ...conversion import IgraphConverter
from ...matrix.matrices.adjacency import AdjacencyMatrix
from ..layout import Layout
from ..method import LayoutMethod


@dataclass(frozen=True)
class LayeredLayout(Layout, method=LayoutMethod.LAYERED):
    """
    Nodes in layers that the edges run along, by Sugiyama's method, from python-igraph.

    Suited to directed acyclic graphs such as dependencies and pipelines. On a graph with
    cycles a few edges run backwards; an undirected graph is layered by distance from its
    node of highest degree.

    Attributes
    ----------
    layer_gap : float
        Distance between consecutive layers, positive.
    node_gap : float
        Smallest distance between nodes of one layer, positive.
    max_iterations : int
        Largest number of passes that reorder nodes to reduce edge crossings, positive.
    is_horizontal : bool
        Whether edges run from left to right instead of from top to bottom.
    converter : IgraphConverter
        Conversion to igraph.
    """

    layer_gap: float = 1.0
    node_gap: float = 1.0
    max_iterations: int = 100
    is_horizontal: bool = False
    converter: IgraphConverter = field(default_factory=IgraphConverter)

    def __post_init__(self) -> None:
        ParameterValidator.require_finite_numbers(layer_gap=self.layer_gap, node_gap=self.node_gap)
        ParameterValidator.require_integers(max_iterations=self.max_iterations)
        ParameterValidator.require_booleans(is_horizontal=self.is_horizontal)
        ParameterValidator.require_instances(IgraphConverter, converter=self.converter)
        if not self.layer_gap > 0.0:
            raise ValueError(f"layer_gap must be positive, got {self.layer_gap}")
        if not self.node_gap > 0.0:
            raise ValueError(f"node_gap must be positive, got {self.node_gap}")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be positive, got {self.max_iterations}")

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
        ModuleNotFoundError
            If python-igraph is not installed.
        """
        placed = self.converter.to_igraph(adjacency).layout_sugiyama(
            hgap=self.node_gap, vgap=self.layer_gap, maxiter=self.max_iterations
        )
        coordinates = np.asarray(placed.coords, dtype=np.float64).reshape(-1, 2)
        # Rows past the nodes are bends of edges that span several layers.
        across, along = coordinates[: adjacency.node_count].T
        if self.is_horizontal:
            return np.column_stack([along, -across])
        return np.column_stack([across, -along])
