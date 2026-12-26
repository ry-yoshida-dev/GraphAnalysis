from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, IndexArray
from parameter_validator import ParameterValidator

from ..cluster_assigner import ClusterAssigner
from ..method import ClusterAssignmentMethod


@dataclass(frozen=True)
class DiscretizationClusterAssigner(ClusterAssigner, method=ClusterAssignmentMethod.DISCRETIZATION):
    """
    Multiclass spectral discretization (Yu and Shi, 2003).

    Searches for the rotation of the embedding that brings it closest to a partition
    matrix, alternating between assigning each row to its largest rotated coordinate and
    solving for the rotation by an SVD.

    Attributes
    ----------
    restart_count : int
        Number of random initial rotations; the one with the best objective wins.
    max_iterations : int
        Maximum number of alternations per restart.
    tolerance : float
        A restart stops once the objective changes by less than this.
    random_seed : int | None
        Seed of the initial rotations, for reproducible results. ``None`` draws a fresh one.
    """

    restart_count: int = 30
    max_iterations: int = 20
    tolerance: float = 1e-12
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
            One row per node, with shape ``(N, K)`` and ``K`` equal to ``cluster_count``.
        cluster_count : int
            Number of clusters, from one to ``N``.

        Returns
        -------
        IndexArray
            Cluster of each node, with shape ``(N,)``.

        Raises
        ------
        ValueError
            If ``cluster_count`` is out of range or differs from the embedding width.
        """
        row_count, width = embedding.shape
        if not 1 <= cluster_count <= row_count:
            raise ValueError(f"cluster_count must lie in [1, {row_count}], got {cluster_count}")
        if width != cluster_count:
            raise ValueError(
                f"discretization needs one embedding column per cluster, got {width} columns "
                f"for {cluster_count} clusters"
            )
        norms = np.linalg.norm(embedding, axis=1, keepdims=True)
        vectors = np.divide(embedding, norms, out=np.zeros_like(embedding), where=norms > 0.0)
        rng = np.random.default_rng(self.random_seed)
        rows: IndexArray = np.arange(row_count, dtype=np.intp)
        best_labels = np.zeros(row_count, dtype=np.intp)
        best_objective = -np.inf
        for _ in range(self.restart_count):
            rotation = self._initial_rotation(vectors, rng)
            previous = -np.inf
            labels = best_labels
            objective = -np.inf
            for _ in range(self.max_iterations):
                labels = np.argmax(vectors @ rotation, axis=1)
                indicator = np.zeros((row_count, cluster_count), dtype=np.float64)
                indicator[rows, labels] = 1.0
                left, singular_values, right = np.linalg.svd(indicator.T @ vectors)
                objective = float(singular_values.sum())
                if abs(objective - previous) < self.tolerance:
                    break
                previous = objective
                rotation = right.T @ left.T
            if objective > best_objective:
                best_labels, best_objective = labels.astype(np.intp), objective
        return best_labels

    def _initial_rotation(self, vectors: Float64Array, rng: np.random.Generator) -> Float64Array:
        # Columns are rows of the embedding chosen as mutually orthogonal as possible.
        row_count, width = vectors.shape
        rotation = np.zeros((width, width), dtype=np.float64)
        rotation[:, 0] = vectors[rng.integers(row_count)]
        accumulated = np.zeros(row_count, dtype=np.float64)
        for column in range(1, width):
            accumulated += np.abs(vectors @ rotation[:, column - 1])
            rotation[:, column] = vectors[int(np.argmin(accumulated))]
        return rotation
