from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array, IndexArray
from parameter_validator import ParameterValidator

from .....algorithms.path.shortest.finder import ShortestPathFinder
from .....matrix.matrices.adjacency import AdjacencyMatrix
from ...centrality import Centrality
from ...method import CentralityMethod
from .distance_direction import DistanceDirection
from .variant import ClosenessVariant


@dataclass(frozen=True)
class ClosenessCentrality(Centrality, method=CentralityMethod.CLOSENESS):
    """
    How near a node is to all others along shortest paths.

    Runs one shortest path search per node, ``O(N (M + N log N))``, in batches of sources so
    that memory stays ``O(batch_size N)`` instead of holding all ``N^2`` distances.

    Attributes
    ----------
    variant : ClosenessVariant
        How the distances combine.
    direction : DistanceDirection
        Which distances of a directed graph count.
    is_wasserman_faust_scaled : bool
        For ``CLASSIC``, whether to scale by the fraction of nodes reached.
    path_finder : ShortestPathFinder
        Shortest path settings, including whether paths are weighted.
    batch_size : int
        Number of sources searched together.
    """

    variant: ClosenessVariant = ClosenessVariant.CLASSIC
    direction: DistanceDirection = DistanceDirection.INCOMING
    is_wasserman_faust_scaled: bool = True
    path_finder: ShortestPathFinder = field(default_factory=ShortestPathFinder)
    batch_size: int = 512

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(ClosenessVariant, variant=self.variant)
        ParameterValidator.require_instances(DistanceDirection, direction=self.direction)
        ParameterValidator.require_booleans(
            is_wasserman_faust_scaled=self.is_wasserman_faust_scaled
        )
        ParameterValidator.require_instances(ShortestPathFinder, path_finder=self.path_finder)
        ParameterValidator.require_integers(batch_size=self.batch_size)
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")

    def compute(self, adjacency: AdjacencyMatrix) -> Float64Array:
        """
        Score every node.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to analyze.

        Returns
        -------
        Float64Array
            Closeness of each node, with shape ``(N,)``. Zero for a node that reaches no
            other node; ``inf`` where a zero-length path joins distinct nodes.
        """
        node_count = adjacency.node_count
        is_reversed = not adjacency.is_symmetric and self.direction is DistanceDirection.INCOMING
        searched = adjacency.transposed() if is_reversed else adjacency
        scores = np.zeros(node_count, dtype=np.float64)
        for start in range(0, node_count, self.batch_size):
            sources = np.arange(start, min(start + self.batch_size, node_count), dtype=np.intp)
            distances = self.path_finder.find(searched, sources).distances
            scores[sources] = self._combine(distances, sources, node_count)
        return scores

    def _combine(
        self, distances: Float64Array, sources: IndexArray, node_count: int
    ) -> Float64Array:
        others = node_count - 1
        if others == 0:
            return np.zeros(sources.shape[0], dtype=np.float64)
        rows: IndexArray = np.arange(sources.shape[0], dtype=np.intp)
        is_reached = np.isfinite(distances)
        is_reached[rows, sources] = False
        with np.errstate(divide="ignore", invalid="ignore"):
            match self.variant:
                case ClosenessVariant.CLASSIC:
                    reached = is_reached.sum(axis=1).astype(np.float64)
                    total = np.where(is_reached, distances, 0.0).sum(axis=1)
                    scores = np.where(reached > 0, reached / total, 0.0)
                    if self.is_wasserman_faust_scaled:
                        scores = scores * reached / others
                case ClosenessVariant.HARMONIC:
                    inverse = np.where(is_reached, 1.0 / distances, 0.0)
                    scores = inverse.sum(axis=1) / others
        return scores.astype(np.float64)
