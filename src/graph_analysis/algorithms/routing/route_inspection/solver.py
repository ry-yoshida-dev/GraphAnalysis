from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray
from parameter_validator import ParameterValidator
from scipy.sparse import csgraph

from ....matrix.edges.direction import EdgeDirection
from ....matrix.matrices.adjacency import AdjacencyMatrix
from ....matrix.matrices.weight import WeightMatrix
from ...flow.minimum_cost import MinimumCostFlowSolver
from ...matching.general import GeneralMatcher, GeneralMatchingMethod, GeneralMatchingObjective
from ...path.shortest import ShortestPathFinder
from ..eulerian_trail.multigraph import Multigraph
from .result import InspectionRoute


@dataclass(frozen=True)
class RouteInspectionSolver:
    """
    Shortest closed walks that use every edge, known as the Chinese postman problem.

    Such as the round of a postman, a snow plow or an inspection of pipes. The edges to walk
    again are the cheapest that let every node be left as often as it is entered: paths between
    matched nodes of odd degree in an undirected graph, and a minimum cost flow in a directed
    one. The result is the shortest walk.

    Attributes
    ----------
    matching_method : GeneralMatchingMethod
        Algorithm that pairs the nodes of odd degree of an undirected graph.
    """

    matching_method: GeneralMatchingMethod = GeneralMatchingMethod.INTEGER_PROGRAM

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(
            GeneralMatchingMethod, matching_method=self.matching_method
        )

    def solve(self, adjacency: AdjacencyMatrix, start: int | None = None) -> InspectionRoute:
        """
        Find the shortest walk.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph with non-negative weights. An undirected edge is walked at least once, either
            way.
        start : int | None
            Node to start and end at, which has an edge. ``None`` takes the lowest one.

        Returns
        -------
        InspectionRoute
            The walk.

        Raises
        ------
        ValueError
            If a weight is negative, ``start`` is out of range or has no edge, or no closed walk
            uses every edge.
        """
        if not adjacency.is_nonnegative:
            raise ValueError("route inspection needs non-negative weights")
        if start is not None:
            _ = adjacency.validate_nodes([start])
        edges = adjacency.edges()
        if edges.edge_count == 0:
            return InspectionRoute(np.empty(0, dtype=np.intp), 0.0, 0.0)
        is_directed = not adjacency.is_symmetric
        _, components = csgraph.connected_components(
            adjacency.sparse, directed=is_directed, connection="strong"
        )
        with_edges = np.unique(np.concatenate([edges.sources, edges.targets]))
        if np.unique(components[with_edges]).size > 1:
            raise ValueError("no closed walk uses every edge: some do not lead back to others")
        if start is None:
            start = int(with_edges[0])
        elif start not in with_edges:
            raise ValueError(f"start must have an edge, got node {start}")
        sources, targets = (
            self._repeated_arcs(adjacency) if is_directed else self._repeated_edges(adjacency)
        )
        repeated_length = float(adjacency.entries(sources, targets).sum())
        route = Multigraph(
            adjacency.node_count,
            np.concatenate([edges.sources, sources]),
            np.concatenate([edges.targets, targets]),
            is_directed,
        ).walk(start)
        return InspectionRoute(route, float(edges.weights.sum()) + repeated_length, repeated_length)

    def _repeated_edges(self, adjacency: AdjacencyMatrix) -> tuple[IndexArray, IndexArray]:
        edges = adjacency.edges()
        degrees = np.bincount(
            np.concatenate([edges.sources, edges.targets]), minlength=adjacency.node_count
        )
        odd_nodes = np.flatnonzero(degrees % 2)
        if odd_nodes.size == 0:
            return odd_nodes, odd_nodes
        paths = ShortestPathFinder().find(adjacency, odd_nodes)
        lows, highs = np.triu_indices(odd_nodes.size, 1)
        distances = WeightMatrix.from_edges(
            odd_nodes.size,
            lows,
            highs,
            paths.distances[lows, odd_nodes[highs]],
            EdgeDirection.UNDIRECTED,
        )
        matcher = GeneralMatcher(
            GeneralMatchingObjective.MINIMUM_WEIGHT_PERFECT, self.matching_method
        )
        firsts, seconds = matcher.match(distances).pairs()
        walked = [
            paths.path(source, target)
            for source, target in zip(
                odd_nodes[firsts].tolist(), odd_nodes[seconds].tolist(), strict=True
            )
        ]
        return (
            np.concatenate([path[:-1] for path in walked]),
            np.concatenate([path[1:] for path in walked]),
        )

    @staticmethod
    def _repeated_arcs(adjacency: AdjacencyMatrix) -> tuple[IndexArray, IndexArray]:
        # A node entered more often than left must be left again, and so supplies walks to others.
        edges = adjacency.edges()
        entering = np.bincount(edges.targets, minlength=adjacency.node_count)
        leaving = np.bincount(edges.sources, minlength=adjacency.node_count)
        flow = MinimumCostFlowSolver().solve(adjacency, entering - leaving).flow_matrix.tocoo()
        counts = np.round(flow.data).astype(np.intp)
        return (
            np.repeat(flow.row.astype(np.intp), counts),
            np.repeat(flow.col.astype(np.intp), counts),
        )
