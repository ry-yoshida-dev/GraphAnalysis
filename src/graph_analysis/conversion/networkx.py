from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from parameter_validator import ParameterValidator

from ..labels.labeled_matrix import LabeledMatrix
from ..labels.node_labels import NodeLabels
from ..matrix.edges.direction import EdgeDirection
from ..matrix.matrices.adjacency import AdjacencyMatrix
from ..matrix.matrices.weight import WeightMatrix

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

    def to_networkx(self, adjacency: AdjacencyMatrix) -> networkx.Graph[int]:
        """
        Convert a graph to NetworkX.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to convert.

        Returns
        -------
        networkx.Graph[int]
            A ``networkx.DiGraph`` for a directed graph, otherwise a ``networkx.Graph``,
            with every node, including isolated ones.

        Raises
        ------
        ModuleNotFoundError
            If NetworkX is not installed.
        """
        import networkx

        converted: networkx.Graph[int] = (
            networkx.DiGraph() if not adjacency.is_symmetric else networkx.Graph()
        )
        converted.add_nodes_from(range(adjacency.node_count))
        edges = adjacency.edges()
        weighted_edges: list[tuple[int, int, dict[str, float]]] = [
            (source, target, {self.weight_attribute: weight})
            for source, target, weight in zip(
                edges.sources.tolist(), edges.targets.tolist(), edges.weights.tolist(), strict=True
            )
        ]
        converted.add_edges_from(weighted_edges)
        return converted

    def from_networkx(self, converted: networkx.Graph[int]) -> WeightMatrix:
        """
        Convert a NetworkX graph whose nodes are the integers ``0`` to ``N - 1``.

        Parameters
        ----------
        converted : networkx.Graph[int]
            Graph to convert. Edges without ``weight_attribute`` weigh ``default_weight``.

        Returns
        -------
        WeightMatrix
            The graph.

        Raises
        ------
        ValueError
            If the nodes are not the integers ``0`` to ``N - 1``.
        """
        node_count = converted.number_of_nodes()
        if set(converted.nodes) != set(range(node_count)):
            raise ValueError("nodes must be the integers 0 to N - 1; relabel them first")
        return self._graph(converted, NodeLabels(range(node_count)))

    def to_labeled_networkx[T: Hashable](self, labeled: LabeledMatrix[T]) -> networkx.Graph[T]:
        """
        Convert a labeled graph to NetworkX, with the labels as nodes.

        Parameters
        ----------
        labeled : LabeledMatrix[T]
            Graph to convert.

        Returns
        -------
        networkx.Graph[T]
            A ``networkx.DiGraph`` for a directed graph, otherwise a ``networkx.Graph``,
            with every node, including isolated ones.

        Raises
        ------
        ModuleNotFoundError
            If NetworkX is not installed.
        """
        import networkx

        converted: networkx.Graph[T] = (
            networkx.DiGraph() if not labeled.adjacency.is_symmetric else networkx.Graph()
        )
        converted.add_nodes_from(labeled.labels)
        edges = labeled.adjacency.edges()
        sources = labeled.labels.labels_of(edges.sources)
        targets = labeled.labels.labels_of(edges.targets)
        converted.add_edges_from(
            (source, target, {self.weight_attribute: weight})
            for source, target, weight in zip(sources, targets, edges.weights.tolist(), strict=True)
        )
        return converted

    def from_labeled_networkx[T: Hashable](self, converted: networkx.Graph[T]) -> LabeledMatrix[T]:
        """
        Convert a NetworkX graph with any hashable nodes.

        Parameters
        ----------
        converted : networkx.Graph[T]
            Graph to convert. Edges without ``weight_attribute`` weigh ``default_weight``.

        Returns
        -------
        LabeledMatrix[T]
            The graph, with NetworkX's node order as node indices and the nodes as labels.
        """
        labels = NodeLabels(converted.nodes)
        return LabeledMatrix(self._graph(converted, labels), labels)

    def _graph[T: Hashable](
        self, converted: networkx.Graph[T], labels: NodeLabels[T]
    ) -> WeightMatrix:
        sources: list[T] = []
        targets: list[T] = []
        weights: list[float] = []
        for source, target, data in converted.edges(data=True):
            sources.append(source)
            targets.append(target)
            weights.append(float(data.get(self.weight_attribute, self.default_weight)))
        direction = EdgeDirection.DIRECTED if converted.is_directed() else EdgeDirection.UNDIRECTED
        return WeightMatrix.from_edges(
            labels.node_count,
            labels.indices(sources),
            labels.indices(targets),
            np.asarray(weights, dtype=np.float64),
            direction,
        )
