from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator
from scipy.sparse import csgraph

from ....matrix.matrices.adjacency import AdjacencyMatrix
from .result import NearestSources


@dataclass(frozen=True)
class NearestSourceFinder:
    """
    Assigns every node to its closest source in one multi-source Dijkstra search.

    One search from all sources at once costs as much as a single-source search, instead of
    one search per source: suited to Voronoi partitions of a graph and to facility location.

    Attributes
    ----------
    is_weighted : bool
        Whether a path's length is the sum of its edge weights, or its number of edges.
    distance_limit : float
        Paths longer than this are not followed, and their targets are reported as
        unreachable.

    Raises
    ------
    ValueError
        If the distance limit is not positive.
    """

    is_weighted: bool = True
    distance_limit: float = math.inf

    def __post_init__(self) -> None:
        ParameterValidator.require_booleans(is_weighted=self.is_weighted)
        ParameterValidator.require_real_numbers(distance_limit=self.distance_limit)
        if not self.distance_limit > 0.0:
            raise ValueError(f"distance_limit must be positive, got {self.distance_limit}")

    def find(self, adjacency: AdjacencyMatrix, sources: ArrayLike) -> NearestSources:
        """
        Find the nearest source of every node.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to search. Weighted searches need non-negative weights.
        sources : ArrayLike
            At least one source node.

        Returns
        -------
        NearestSources
            Distances, nearest sources and predecessors of every node.

        Raises
        ------
        ValueError
            If there is no source, a source is out of range, or the search is weighted and a
            weight is negative.
        """
        source_nodes = adjacency.validate_nodes(sources)
        if source_nodes.size == 0:
            raise ValueError("at least one source is needed")
        if self.is_weighted and not adjacency.is_nonnegative:
            raise ValueError("Dijkstra's algorithm needs non-negative weights")
        # SciPy warns about negative weights also when it does not use them.
        graph = adjacency if self.is_weighted else adjacency.to_adjacency()
        distances, predecessors, nearest = csgraph.dijkstra(
            graph.sparse,
            directed=True,
            indices=source_nodes,
            return_predecessors=True,
            limit=self.distance_limit,
            min_only=True,
        )
        return NearestSources(
            distances=np.asarray(distances, dtype=np.float64),
            nearest_sources=np.asarray(nearest, dtype=np.intp),
            predecessors=np.asarray(predecessors, dtype=np.intp),
        )
