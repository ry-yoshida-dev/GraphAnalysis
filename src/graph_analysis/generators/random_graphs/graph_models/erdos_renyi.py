from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from parameter_validator import ParameterValidator

from ....matrix.edges.direction import EdgeDirection
from ....matrix.matrices.adjacency import AdjacencyMatrix
from ..graph_model import GraphModel
from ..method import GraphModelMethod
from ..node_pairs import NodePairs
from ..pair_sampler import PairSampler


@dataclass(frozen=True)
class ErdosRenyiGraphModel(GraphModel, method=GraphModelMethod.ERDOS_RENYI):
    """
    ``G(n, p)``: every pair of distinct nodes is an edge independently with one probability.

    Drawn exactly in ``O(N + M)`` by sampling the edge count and then the edges, so sparse
    graphs with millions of nodes are cheap. Edges weigh one; there are no self-loops.

    Attributes
    ----------
    node_count : int
        Number of nodes, non-negative and at most two billion.
    edge_probability : float
        Chance of each pair, in ``[0, 1]``. For a directed graph each ordered pair counts.
    direction : EdgeDirection
        Whether the graph is directed.
    random_seed : int | None
        Seed of the draws, for reproducible graphs. ``None`` draws a fresh graph each call.
    """

    node_count: int
    edge_probability: float
    direction: EdgeDirection = EdgeDirection.UNDIRECTED
    random_seed: int | None = 0

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(node_count=self.node_count)
        ParameterValidator.require_real_numbers(edge_probability=self.edge_probability)
        ParameterValidator.require_instances(EdgeDirection, direction=self.direction)
        ParameterValidator.require_seeds(random_seed=self.random_seed)
        self._validate_node_count(self.node_count)
        if not 0.0 <= self.edge_probability <= 1.0:
            raise ValueError(f"edge_probability must lie in [0, 1], got {self.edge_probability}")

    def generate(self) -> AdjacencyMatrix:
        """
        Draw a graph.

        Returns
        -------
        AdjacencyMatrix
            The graph.
        """
        sampler = PairSampler(np.random.default_rng(self.random_seed))
        pairs = NodePairs(self.node_count, self.direction.is_directed)
        rows, columns = pairs.locate(sampler.sample(pairs.count, self.edge_probability))
        return AdjacencyMatrix.from_edges(self.node_count, rows, columns, direction=self.direction)
