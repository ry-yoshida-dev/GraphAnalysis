from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from parameter_validator import ParameterValidator

from ..igraph_api import IgraphGraph, import_igraph
from ..matrix.edges.direction import EdgeDirection
from ..matrix.matrices.adjacency import AdjacencyMatrix
from ..matrix.matrices.weight import WeightMatrix


@dataclass(frozen=True)
class IgraphConverter:
    """
    Converts graphs to and from python-igraph, which is an optional dependency.

    Install it with the ``igraph`` extra.

    Attributes
    ----------
    weight_attribute : str
        Edge attribute that carries the weights.
    default_weight : float
        Weight of every edge of a graph without ``weight_attribute``.
    """

    weight_attribute: str = "weight"
    default_weight: float = 1.0

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(str, weight_attribute=self.weight_attribute)
        ParameterValidator.require_finite_numbers(default_weight=self.default_weight)
        if not self.weight_attribute:
            raise ValueError("weight_attribute must not be empty")
        if not np.isfinite(self.default_weight):
            raise ValueError(f"default_weight must be finite, got {self.default_weight}")

    def to_igraph(self, adjacency: AdjacencyMatrix) -> IgraphGraph:
        """
        Convert a graph to igraph, by node index: its labels are left out.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to convert.

        Returns
        -------
        IgraphGraph
            The igraph graph, with edges in the order of :meth:`AdjacencyMatrix.edges` and their
            weights in ``weight_attribute``.

        Raises
        ------
        ModuleNotFoundError
            If python-igraph is not installed.
        """
        igraph = import_igraph()
        edges = adjacency.edges()
        return igraph.Graph(
            n=adjacency.node_count,
            edges=list(zip(edges.sources.tolist(), edges.targets.tolist(), strict=True)),
            directed=not adjacency.is_symmetric,
            edge_attrs={self.weight_attribute: edges.weights.tolist()},
        )

    def from_igraph(self, converted: IgraphGraph) -> WeightMatrix:
        """
        Convert an igraph graph.

        Parameters
        ----------
        converted : IgraphGraph
            Graph to convert. Repeated edges have their weights added.

        Returns
        -------
        WeightMatrix
            The graph, with igraph's vertex indices as nodes.
        """
        pairs = np.asarray(converted.get_edgelist(), dtype=np.intp).reshape(-1, 2)
        if self.weight_attribute in converted.es.attributes():
            weights = np.asarray(converted.es[self.weight_attribute], dtype=np.float64)
        else:
            weights = np.full(len(pairs), self.default_weight)
        direction = EdgeDirection.DIRECTED if converted.is_directed() else EdgeDirection.UNDIRECTED
        return WeightMatrix.from_edges(
            converted.vcount(), pairs[:, 0], pairs[:, 1], weights, direction
        )
