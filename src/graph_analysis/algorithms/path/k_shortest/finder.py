from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from parameter_validator import ParameterValidator
from scipy.sparse import csgraph

from ....matrix.matrices.adjacency import AdjacencyMatrix
from ....node_selection import selected_nodes
from ..predecessor import predecessor_path
from .result import RankedPaths


@dataclass(frozen=True)
class KShortestPathFinder:
    """
    The ``K`` shortest loopless paths between two nodes, by Yen's algorithm.

    Each path after the first is the shortest deviation from the earlier ones, found with
    one shortest path search per node of the previous path: ``O(K N (M + N log N))``.

    Attributes
    ----------
    is_weighted : bool
        Whether a path's length is the sum of its edge weights, or its number of edges.
    """

    is_weighted: bool = True

    def __post_init__(self) -> None:
        ParameterValidator.require_booleans(is_weighted=self.is_weighted)

    def find(
        self, adjacency: AdjacencyMatrix, source: int, target: int, path_count: int
    ) -> RankedPaths:
        """
        Find the shortest loopless paths from ``source`` to ``target``.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to search.
        source : int
            Node the paths start at.
        target : int
            Node the paths end at.
        path_count : int
            Number of paths wanted, at least one.

        Returns
        -------
        RankedPaths
            Up to ``path_count`` paths, shortest first.

        Raises
        ------
        ValueError
            If a node is out of range or ``path_count`` is not positive.
        """
        endpoints = selected_nodes([source, target], adjacency.node_count)
        if path_count < 1:
            raise ValueError(f"path_count must be positive, got {path_count}")
        lengths, predecessors = csgraph.yen(
            adjacency.sparse,
            int(endpoints[0]),
            int(endpoints[1]),
            path_count,
            directed=True,
            return_predecessors=True,
            unweighted=not self.is_weighted,
        )
        found = np.isfinite(lengths)
        paths = tuple(
            predecessor_path(row, source, target) for row in np.asarray(predecessors)[found]
        )
        return RankedPaths(lengths=np.asarray(lengths, dtype=np.float64)[found], paths=paths)
