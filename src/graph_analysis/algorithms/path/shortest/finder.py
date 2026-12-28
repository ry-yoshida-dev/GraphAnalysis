from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator
from scipy.sparse import csgraph

from ....matrix.matrices.adjacency import AdjacencyMatrix
from ....node_selection import selected_nodes
from .method import ShortestPathMethod
from .result import ShortestPaths


@dataclass(frozen=True)
class ShortestPathFinder:
    """
    Shortest paths from chosen sources to every node.

    Attributes
    ----------
    method : ShortestPathMethod
        Algorithm that computes the distances.
    is_weighted : bool
        Whether a path's length is the sum of its edge weights, or its number of edges.
    distance_limit : float
        Paths longer than this are not followed, and their targets are reported as
        unreachable. Bounding the search saves time on large graphs. A finite limit needs
        ``DIJKSTRA`` or ``AUTO``, which then runs Dijkstra's algorithm.

    Raises
    ------
    ValueError
        If the distance limit is not positive, or is finite with a method other than
        ``DIJKSTRA`` or ``AUTO``.
    """

    method: ShortestPathMethod = ShortestPathMethod.AUTO
    is_weighted: bool = True
    distance_limit: float = math.inf

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(ShortestPathMethod, method=self.method)
        ParameterValidator.require_booleans(is_weighted=self.is_weighted)
        ParameterValidator.require_real_numbers(distance_limit=self.distance_limit)
        if not self.distance_limit > 0.0:
            raise ValueError(f"distance_limit must be positive, got {self.distance_limit}")
        is_limited = math.isfinite(self.distance_limit)
        if is_limited and self.method not in (ShortestPathMethod.AUTO, ShortestPathMethod.DIJKSTRA):
            raise ValueError(
                f"a finite distance_limit needs Dijkstra's algorithm, got {self.method.name}"
            )

    def find(self, adjacency: AdjacencyMatrix, sources: ArrayLike | None = None) -> ShortestPaths:
        """
        Compute shortest paths.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to search.
        sources : ArrayLike | None
            Nodes the paths start from. ``None`` takes every node, giving all pairs.

        Returns
        -------
        ShortestPaths
            Distances and predecessors from each source.

        Raises
        ------
        ValueError
            If a source is out of range, or Dijkstra's algorithm is asked for on a graph with
            a negative weight.
        scipy.sparse.csgraph.NegativeCycleError
            If a negative cycle is reachable, so that no shortest path exists.
        """
        source_nodes = selected_nodes(sources, adjacency.node_count)
        is_negative = self.is_weighted and not adjacency.is_nonnegative
        if is_negative and self.method is ShortestPathMethod.DIJKSTRA:
            raise ValueError("Dijkstra's algorithm needs non-negative weights")
        if math.isfinite(self.distance_limit):
            if is_negative:
                raise ValueError("a distance limit needs non-negative weights")
            distances, predecessors = csgraph.dijkstra(
                adjacency.sparse,
                directed=True,
                indices=source_nodes,
                return_predecessors=True,
                unweighted=not self.is_weighted,
                limit=self.distance_limit,
            )
        else:
            # Floyd-Warshall always solves every pair; SciPy refuses a subset of sources.
            is_all_pairs = self.method is ShortestPathMethod.FLOYD_WARSHALL
            distances, predecessors = csgraph.shortest_path(
                adjacency.sparse,
                method=self.method.scipy_code,
                directed=True,
                return_predecessors=True,
                unweighted=not self.is_weighted,
                indices=None if is_all_pairs else source_nodes,
            )
            if is_all_pairs:
                distances, predecessors = distances[source_nodes], predecessors[source_nodes]
        return ShortestPaths(
            sources=source_nodes,
            distances=np.asarray(distances, dtype=np.float64).reshape(
                source_nodes.size, adjacency.node_count
            ),
            predecessors=np.asarray(predecessors, dtype=np.intp).reshape(
                source_nodes.size, adjacency.node_count
            ),
        )
