from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator
from scipy.spatial import KDTree

from .....matrix.edges.merge_rule import EdgeMergeRule
from .....matrix.matrices.weight import WeightMatrix
from ...builder import NeighborGraphBuilder
from ...edge_weights.weighter import EdgeWeighter
from ...method import NeighborGraphMethod
from ...minkowski_distance import MinkowskiDistance
from ...point_array import point_array
from .relation import NeighborRelation


@dataclass(frozen=True)
class KNearestNeighborGraphBuilder(NeighborGraphBuilder, method=NeighborGraphMethod.K_NEAREST):
    """
    Links each point to its ``k`` nearest other points, found with a k-d tree.

    ``O(N log N)`` for low-dimensional points. A point never counts as its own neighbor,
    but coinciding points do count as each other's.

    Attributes
    ----------
    neighbor_count : int
        Neighbors per point ``k``, positive and below the number of points.
    relation : NeighborRelation
        Which neighbor relations become edges, and so whether the graph is directed.
    weighter : EdgeWeighter
        How distances become weights. The default keeps the distances, which suits shortest
        paths and spanning trees. Community detection, spectral clustering and centrality
        read a heavier edge as a stronger tie, so with distances the farthest points would
        bind most; give them ``EdgeWeighter(EdgeWeighting.GAUSSIAN)`` instead.
    distance : MinkowskiDistance
        Distance between points.
    """

    neighbor_count: int = 10
    relation: NeighborRelation = NeighborRelation.UNION
    weighter: EdgeWeighter = field(default_factory=EdgeWeighter)
    distance: MinkowskiDistance = field(default_factory=MinkowskiDistance)

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(neighbor_count=self.neighbor_count)
        ParameterValidator.require_instances(NeighborRelation, relation=self.relation)
        ParameterValidator.require_instances(EdgeWeighter, weighter=self.weighter)
        ParameterValidator.require_instances(MinkowskiDistance, distance=self.distance)
        if self.neighbor_count < 1:
            raise ValueError(f"neighbor_count must be positive, got {self.neighbor_count}")

    def build(self, points: ArrayLike) -> WeightMatrix:
        """
        Build the graph.

        Parameters
        ----------
        points : ArrayLike
            Coordinates with shape ``(N, D)``.

        Returns
        -------
        WeightMatrix
            The graph, with node ``i`` for point ``i``.

        Raises
        ------
        ValueError
            If the points are malformed or not more numerous than ``neighbor_count``.
        """
        array = point_array(points)
        node_count = int(array.shape[0])
        if self.neighbor_count >= node_count:
            raise ValueError(
                f"neighbor_count must be below the {node_count} points, got {self.neighbor_count}"
            )
        found_distances, found_indices = KDTree(array).query(
            array, k=self.neighbor_count + 1, p=self.distance.order
        )
        distances = np.asarray(found_distances, dtype=np.float64)
        indices = np.asarray(found_indices, dtype=np.int64)
        nodes = np.arange(node_count, dtype=np.int64)
        # Drop each point itself; where coinciding points crowd it out, drop the farthest.
        is_dropped = indices == nodes[:, np.newaxis]
        is_dropped[~is_dropped.any(axis=1), -1] = True
        is_kept = ~is_dropped
        sources = np.repeat(nodes, self.neighbor_count)
        targets = indices[is_kept]
        edge_distances = distances[is_kept]
        if self.relation.is_mutual:
            keys = sources * node_count + targets
            is_mutual = np.isin(keys, targets * node_count + sources)
            sources, targets = sources[is_mutual], targets[is_mutual]
            edge_distances = edge_distances[is_mutual]
        weights = self.weighter.weights(edge_distances)
        # Both directions of a pair carry the same distance, so the larger is either one.
        return WeightMatrix.from_edges(
            node_count, sources, targets, weights, self.relation.direction, EdgeMergeRule.MAXIMUM
        )
