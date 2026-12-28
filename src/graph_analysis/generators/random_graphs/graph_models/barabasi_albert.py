from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from parameter_validator import ParameterValidator

from ....matrix.edges.direction import EdgeDirection
from ....matrix.matrices.adjacency import AdjacencyMatrix
from ..graph_model import GraphModel
from ..method import GraphModelMethod


@dataclass(frozen=True)
class BarabasiAlbertGraphModel(GraphModel, method=GraphModelMethod.BARABASI_ALBERT):
    """
    Preferential attachment (Barabasi and Albert).

    Each new node links to existing nodes chosen in proportion to their degree, giving a
    power-law degree distribution. Starts, as NetworkX does, from a star of
    ``attachment_count + 1`` nodes. Attachment is sequential by nature, so the draw runs one
    node at a time in Python, ``O(N m)``. Undirected, edges weigh one.

    Attributes
    ----------
    node_count : int
        Number of nodes, more than ``attachment_count``.
    attachment_count : int
        Distinct existing nodes each new node links to, positive.
    random_seed : int | None
        Seed of the draws, for reproducible graphs. ``None`` draws a fresh graph each call.
    """

    node_count: int
    attachment_count: int
    random_seed: int | None = 0

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(
            node_count=self.node_count, attachment_count=self.attachment_count
        )
        ParameterValidator.require_seeds(random_seed=self.random_seed)
        if self.attachment_count < 1:
            raise ValueError(f"attachment_count must be positive, got {self.attachment_count}")
        if self.node_count <= self.attachment_count:
            raise ValueError(
                f"node_count must exceed attachment_count {self.attachment_count}, got "
                f"{self.node_count}"
            )

    def generate(self) -> AdjacencyMatrix:
        """
        Draw a graph.

        Returns
        -------
        AdjacencyMatrix
            The graph.
        """
        rng = np.random.default_rng(self.random_seed)
        count = self.attachment_count
        edge_total = count * (self.node_count - count)
        sources = np.empty(edge_total, dtype=np.int64)
        targets = np.empty(edge_total, dtype=np.int64)
        sources[:count] = 0
        targets[:count] = np.arange(1, count + 1)
        # Every node appears once per incident edge, so a uniform draw is degree-weighted.
        endpoints = np.empty(2 * edge_total, dtype=np.int64)
        endpoints[:count] = 0
        endpoints[count : 2 * count] = np.arange(1, count + 1)
        endpoint_count = 2 * count
        edge_index = count
        for node in range(count + 1, self.node_count):
            chosen: set[int] = set()
            while len(chosen) < count:
                draws = endpoints[rng.integers(0, endpoint_count, count - len(chosen))]
                chosen.update(draws.tolist())
            linked = np.fromiter(chosen, dtype=np.int64, count=count)
            sources[edge_index : edge_index + count] = node
            targets[edge_index : edge_index + count] = linked
            edge_index += count
            endpoints[endpoint_count : endpoint_count + count] = node
            endpoints[endpoint_count + count : endpoint_count + 2 * count] = linked
            endpoint_count += 2 * count
        return AdjacencyMatrix.from_edges(
            self.node_count, sources, targets, direction=EdgeDirection.UNDIRECTED
        )
