from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, IndexArray
from parameter_validator import ParameterValidator

from ..cluster_assigner import ClusterAssigner
from ..method import ClusterAssignmentMethod


@dataclass(frozen=True)
class KMeansClusterAssigner(ClusterAssigner, method=ClusterAssignmentMethod.KMEANS):
    """
    k-means with k-means++ seeding, keeping the best of several restarts.

    Lloyd iterations run as matrix products over all rows and centers at once.

    Attributes
    ----------
    restart_count : int
        Number of independent seedings; the clustering with the least within-cluster sum of
        squares wins.
    max_iterations : int
        Maximum number of Lloyd iterations per restart.
    tolerance : float
        A restart stops once no center moves farther than this.
    random_seed : int | None
        Seed of the seedings, for reproducible results. ``None`` draws a fresh one.
    """

    restart_count: int = 10
    max_iterations: int = 300
    tolerance: float = 1e-8
    random_seed: int | None = 0

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(
            restart_count=self.restart_count, max_iterations=self.max_iterations
        )
        ParameterValidator.require_real_numbers(tolerance=self.tolerance)
        ParameterValidator.require_seeds(random_seed=self.random_seed)
        if self.restart_count < 1:
            raise ValueError(f"restart_count must be positive, got {self.restart_count}")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be positive, got {self.max_iterations}")
        if self.tolerance < 0.0:
            raise ValueError(f"tolerance must be non-negative, got {self.tolerance}")

    def assign(self, embedding: Float64Array, cluster_count: int) -> IndexArray:
        """
        Assign each row to a cluster.

        Parameters
        ----------
        embedding : Float64Array
            One row per node, with shape ``(N, K)``.
        cluster_count : int
            Number of clusters, from one to ``N``.

        Returns
        -------
        IndexArray
            Cluster of each node, with shape ``(N,)``.

        Raises
        ------
        ValueError
            If ``cluster_count`` is out of range.
        """
        row_count = embedding.shape[0]
        if not 1 <= cluster_count <= row_count:
            raise ValueError(f"cluster_count must lie in [1, {row_count}], got {cluster_count}")
        rng = np.random.default_rng(self.random_seed)
        best_labels = np.zeros(row_count, dtype=np.intp)
        best_inertia = np.inf
        for _ in range(self.restart_count):
            labels, inertia = self._lloyd(embedding, self._seed(embedding, cluster_count, rng))
            if inertia < best_inertia:
                best_labels, best_inertia = labels, inertia
        return best_labels

    def _seed(
        self, points: Float64Array, cluster_count: int, rng: np.random.Generator
    ) -> Float64Array:
        centers = np.empty((cluster_count, points.shape[1]), dtype=np.float64)
        centers[0] = points[rng.integers(points.shape[0])]
        closest = self._squared_distances(points, centers[0])
        for index in range(1, cluster_count):
            total = float(closest.sum())
            # Every point already coincides with a center: any choice is as good.
            chosen = (
                int(rng.integers(points.shape[0]))
                if total <= 0.0
                else min(
                    int(np.searchsorted(np.cumsum(closest / total), rng.random(), side="right")),
                    points.shape[0] - 1,
                )
            )
            centers[index] = points[chosen]
            closest = np.minimum(closest, self._squared_distances(points, centers[index]))
        return centers

    def _lloyd(self, points: Float64Array, centers: Float64Array) -> tuple[IndexArray, float]:
        cluster_count = centers.shape[0]
        point_norms = np.sum(points**2, axis=1)
        labels = np.zeros(points.shape[0], dtype=np.intp)
        distances = np.zeros(points.shape[0], dtype=np.float64)
        for _ in range(self.max_iterations):
            squared = (
                point_norms[:, np.newaxis] - 2.0 * points @ centers.T + np.sum(centers**2, axis=1)
            )
            labels = np.argmin(squared, axis=1)
            distances = np.maximum(squared[np.arange(points.shape[0]), labels], 0.0)
            counts = np.bincount(labels, minlength=cluster_count)
            sums = np.zeros_like(centers)
            np.add.at(sums, labels, points)
            updated = centers.copy()
            is_filled = counts > 0
            updated[is_filled] = sums[is_filled] / counts[is_filled, np.newaxis]
            # An emptied cluster restarts at the point farthest from its center.
            for empty in np.flatnonzero(~is_filled):
                farthest = int(np.argmax(distances))
                updated[empty] = points[farthest]
                distances[farthest] = 0.0
            shift = float(np.max(np.linalg.norm(updated - centers, axis=1)))
            centers = updated
            if shift <= self.tolerance:
                break
        return labels.astype(np.intp), float(distances.sum())

    @staticmethod
    def _squared_distances(points: Float64Array, center: Float64Array) -> Float64Array:
        difference: Float64Array = points - center
        return np.asarray(np.einsum("ij,ij->i", difference, difference), dtype=np.float64)
