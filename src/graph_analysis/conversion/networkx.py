from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from parameter_validator import ParameterValidator

from ..matrix.edges.direction import EdgeDirection
from ..matrix.matrices.adjacency import AdjacencyMatrix
from ..matrix.matrices.weight import WeightMatrix
from ..matrix.node_labels import NodeLabels

if TYPE_CHECKING:
    import networkx


@dataclass(frozen=True)
class NetworkxConverter:
    """
    Converts graphs to and from NetworkX, which is an optional dependency.

    Install it with the ``networkx`` extra.

    Attributes
    ----------
    weight_attribute : str
        Edge attribute that carries the weights.
    default_weight : float
        Weight of an edge without ``weight_attribute``.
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

    def to_networkx(self, adjacency: AdjacencyMatrix) -> networkx.Graph[Any]:
        """
        Convert a graph to NetworkX.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to convert.

        Returns
        -------
        networkx.Graph[Any]
            A ``networkx.DiGraph`` for a directed graph, otherwise a ``networkx.Graph``,
            with every node, including isolated ones. The nodes are the labels of the matrix,
            or the integers ``0`` to ``N - 1`` when it has none.

        Raises
        ------
        ModuleNotFoundError
            If NetworkX is not installed.
        """
        import networkx

        nodes: Sequence[Any] = (
            range(adjacency.node_count) if adjacency.labels is None else adjacency.labels.labels
        )
        converted: networkx.Graph[Any] = (
            networkx.Graph() if adjacency.is_symmetric else networkx.DiGraph()
        )
        converted.add_nodes_from(nodes)
        edges = adjacency.edges()
        named_edges: list[tuple[Any, Any, dict[str, float]]] = [
            (nodes[source], nodes[target], {self.weight_attribute: weight})
            for source, target, weight in zip(
                edges.sources.tolist(), edges.targets.tolist(), edges.weights.tolist(), strict=True
            )
        ]
        converted.add_edges_from(named_edges)
        return converted

    def from_networkx[T: Hashable](self, converted: networkx.Graph[T]) -> WeightMatrix:
        """
        Convert a NetworkX graph.

        Parameters
        ----------
        converted : networkx.Graph[T]
            Graph to convert. Edges without ``weight_attribute`` weigh ``default_weight``.

        Returns
        -------
        WeightMatrix
            The graph. When NetworkX's nodes are the integers ``0`` to ``N - 1`` they are the
            nodes; otherwise they are the labels, and the nodes follow NetworkX's order.
        """
        node_count = converted.number_of_nodes()
        is_indexed = set(converted.nodes) == set(range(node_count))
        nodes = NodeLabels[Any](range(node_count) if is_indexed else converted.nodes)
        sources: list[T] = []
        targets: list[T] = []
        weights: list[float] = []
        for source, target, data in converted.edges(data=True):
            sources.append(source)
            targets.append(target)
            weights.append(float(data.get(self.weight_attribute, self.default_weight)))
        return WeightMatrix.from_edges(
            node_count,
            nodes.indices(sources),
            nodes.indices(targets),
            np.asarray(weights, dtype=np.float64),
            EdgeDirection.DIRECTED if converted.is_directed() else EdgeDirection.UNDIRECTED,
            labels=None if is_indexed else nodes,
        )
