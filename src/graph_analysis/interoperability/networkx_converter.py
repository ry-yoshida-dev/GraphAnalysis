from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.edge_direction import EdgeDirection
from ..graphs.graph import Graph
from .optional_dependency import require_module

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
        if not self.weight_attribute:
            raise ValueError("weight_attribute must not be empty")
        if not np.isfinite(self.default_weight):
            raise ValueError(f"default_weight must be finite, got {self.default_weight}")

    def to_networkx(self, graph: Graph) -> networkx.Graph[int]:
        """
        Convert a graph to NetworkX.

        Parameters
        ----------
        graph : Graph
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
        require_module("networkx", "networkx")
        import networkx

        converted: networkx.Graph[int] = (
            networkx.DiGraph() if graph.is_directed else networkx.Graph()
        )
        converted.add_nodes_from(range(graph.node_count))
        edges = graph.edges()
        weighted_edges: list[tuple[int, int, dict[str, float]]] = [
            (source, target, {self.weight_attribute: weight})
            for source, target, weight in zip(
                edges.sources.tolist(), edges.targets.tolist(), edges.weights.tolist(), strict=True
            )
        ]
        converted.add_edges_from(weighted_edges)
        return converted

    def from_networkx(self, converted: networkx.Graph[int]) -> Graph:
        """
        Convert a NetworkX graph whose nodes are the integers ``0`` to ``N - 1``.

        Parameters
        ----------
        converted : networkx.Graph[int]
            Graph to convert. Edges without ``weight_attribute`` weigh ``default_weight``.

        Returns
        -------
        Graph
            The graph.

        Raises
        ------
        ValueError
            If the nodes are not the integers ``0`` to ``N - 1``.
        """
        node_count = converted.number_of_nodes()
        if set(converted.nodes) != set(range(node_count)):
            raise ValueError("nodes must be the integers 0 to N - 1; relabel them first")
        triples = [
            (int(u), int(v), float(data.get(self.weight_attribute, self.default_weight)))
            for u, v, data in converted.edges(data=True)
        ]
        array = np.asarray(triples, dtype=np.float64).reshape(-1, 3)
        direction = EdgeDirection.DIRECTED if converted.is_directed() else EdgeDirection.UNDIRECTED
        return Graph.from_edges(
            node_count,
            array[:, 0].astype(np.intp),
            array[:, 1].astype(np.intp),
            array[:, 2],
            direction,
        )
