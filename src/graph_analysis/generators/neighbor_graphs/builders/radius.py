from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator
from scipy.spatial import KDTree

from ....matrix.edges.direction import EdgeDirection
from ....matrix.matrices.weight import WeightMatrix
from ..builder import NeighborGraphBuilder
from ..edge_weights.weighter import EdgeWeighter
from ..method import NeighborGraphMethod
from ..minkowski_distance import MinkowskiDistance
from ..point_array import point_array


@dataclass(frozen=True)
class RadiusNeighborGraphBuilder(NeighborGraphBuilder, method=NeighborGraphMethod.RADIUS):
    """
    Links every pair of distinct points within a radius, found with a k-d tree.

    The graph is undirected, since the relation is symmetric; dense regions get many edges
    and sparse ones few, unlike a k-nearest-neighbor graph.

    Attributes
    ----------
    radius : float
        Largest distance that links two points, positive.
    weighter : EdgeWeighter
        How distances become weights. The default keeps the distances, which suits shortest
        paths and spanning trees. Community detection, spectral clustering and centrality
        read a heavier edge as a stronger tie, so with distances the farthest points would
        bind most; give them ``EdgeWeighter(EdgeWeighting.GAUSSIAN)`` instead.
    distance : MinkowskiDistance
        Distance between points.
    """

    radius: float
    weighter: EdgeWeighter = field(default_factory=EdgeWeighter)
    distance: MinkowskiDistance = field(default_factory=MinkowskiDistance)

    def __post_init__(self) -> None:
        ParameterValidator.require_real_numbers(radius=self.radius)
        ParameterValidator.require_instances(EdgeWeighter, weighter=self.weighter)
        ParameterValidator.require_instances(MinkowskiDistance, distance=self.distance)
        if not self.radius > 0.0:
            raise ValueError(f"radius must be positive, got {self.radius}")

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
            The undirected graph, with node ``i`` for point ``i``.

        Raises
        ------
        ValueError
            If the points are malformed.
        """
        array = point_array(points)
        pairs = KDTree(array).query_pairs(self.radius, p=self.distance.order, output_type="ndarray")
        pair_array = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        distances = self.distance.between(array[pair_array[:, 0]], array[pair_array[:, 1]])
        weights = self.weighter.weights(distances)
        return WeightMatrix.from_edges(
            array.shape[0], pair_array[:, 0], pair_array[:, 1], weights, EdgeDirection.UNDIRECTED
        )
