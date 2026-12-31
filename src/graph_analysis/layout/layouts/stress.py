from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator
from scipy.linalg import cho_factor, cho_solve, eigh

from ...algorithms.path import ShortestPathFinder
from ...matrix.edges.merge_rule import EdgeMergeRule
from ...matrix.matrices.adjacency import AdjacencyMatrix
from ..component_packer import ComponentPacker
from ..layout import Layout
from ..method import LayoutMethod

# Relative size of the random offsets that separate nodes scaling puts on the same point.
JITTER = 1e-2


@dataclass(frozen=True)
class StressLayout(Layout, method=LayoutMethod.STRESS):
    """
    Distances in the plane as close as possible to shortest path lengths.

    Minimizes the stress ``sum_ij (|x_i - x_j| - d_ij)^2 / d_ij^2`` by majorization (Gansner,
    Koren and North, 2004), which lowers it in every iteration, from a classical scaling of
    the distances. Directed graphs are laid out without their directions, and unconnected
    components side by side.

    Every pair of nodes of a component takes part, so memory grows with the square and
    preparation with the cube of its size. Beyond a few thousand nodes use
    :class:`ForceDirectedLayout` or :class:`SpectralLayout`.

    Attributes
    ----------
    is_weighted : bool
        Whether edge weights are the lengths to draw, and must then be positive, or every
        edge has length one.
    max_iterations : int
        Largest number of iterations, positive.
    tolerance : float
        Stops once an iteration lowers the stress by less than this fraction, non-negative.
    random_seed : int | None
        Seed of the small offsets that separate coinciding starting points.
    packer : ComponentPacker
        Arranges the connected components.
    """

    is_weighted: bool = False
    max_iterations: int = 300
    tolerance: float = 1e-4
    random_seed: int | None = 0
    packer: ComponentPacker = field(default_factory=ComponentPacker)

    def __post_init__(self) -> None:
        ParameterValidator.require_booleans(is_weighted=self.is_weighted)
        ParameterValidator.require_integers(max_iterations=self.max_iterations)
        ParameterValidator.require_finite_numbers(tolerance=self.tolerance)
        ParameterValidator.require_seeds(random_seed=self.random_seed)
        ParameterValidator.require_instances(ComponentPacker, packer=self.packer)
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be positive, got {self.max_iterations}")
        if self.tolerance < 0.0:
            raise ValueError(f"tolerance must be non-negative, got {self.tolerance}")

    def compute(self, adjacency: AdjacencyMatrix) -> Float64Array:
        """
        Place every node.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to lay out.

        Returns
        -------
        Float64Array
            Coordinates with shape ``(N, 2)``.

        Raises
        ------
        ValueError
            If edges are weighted and a weight is not positive.
        """
        if self.is_weighted and np.any(adjacency.sparse.data <= 0.0):
            raise ValueError("edge lengths must be positive to lay out a graph by its weights")
        # Between two opposite edges, the shorter one is the distance.
        undirected = adjacency.symmetrized(EdgeMergeRule.MINIMUM)
        if not self.is_weighted:
            undirected = undirected.to_adjacency()
        return self.packer.compute(undirected, self._place_connected)

    def _place_connected(self, adjacency: AdjacencyMatrix) -> Float64Array:
        distances = ShortestPathFinder().find(adjacency).distances
        # The diagonal is never used; one avoids dividing by zero.
        inverse = 1.0 / (distances + np.eye(adjacency.node_count))
        np.fill_diagonal(inverse, 0.0)
        pair_weights = inverse**2
        laplacian = np.diag(pair_weights.sum(axis=1)) - pair_weights
        # The Laplacian leaves the mean free; adding a constant fixes it at the origin.
        factor = cho_factor(laplacian + pair_weights.mean())
        positions = self._initial_positions(distances)
        previous_stress = np.inf
        for _ in range(self.max_iterations):
            lengths = self._pairwise_lengths(positions)
            stress = float((pair_weights * (lengths - distances) ** 2).sum())
            if previous_stress - stress <= self.tolerance * stress:
                break
            previous_stress = stress
            # Coinciding nodes have no direction to move apart in, and contribute nothing.
            ratios = np.divide(inverse, lengths, out=np.zeros_like(lengths), where=lengths > 0.0)
            pulls = ratios.sum(axis=1)[:, np.newaxis] * positions - ratios @ positions
            positions = np.asarray(cho_solve(factor, pulls), dtype=np.float64)
        return self._along_principal_axes(positions)

    def _initial_positions(self, distances: Float64Array) -> Float64Array:
        node_count = distances.shape[0]
        squared = distances**2
        means = squared.mean(axis=0)
        gram = -0.5 * (squared - means - means[:, np.newaxis] + means.mean())
        values, vectors = eigh(gram, subset_by_index=(node_count - 2, node_count - 1))
        scaled = vectors * np.sqrt(np.maximum(values, 0.0))
        offsets = np.random.default_rng(self.random_seed).normal(size=(node_count, 2))
        return np.asarray(scaled + JITTER * distances.mean() * offsets, dtype=np.float64)

    @staticmethod
    def _pairwise_lengths(positions: Float64Array) -> Float64Array:
        x, y = positions[:, 0], positions[:, 1]
        return np.asarray(np.hypot(x[:, np.newaxis] - x, y[:, np.newaxis] - y), dtype=np.float64)

    @staticmethod
    def _along_principal_axes(positions: Float64Array) -> Float64Array:
        # Lay the longest extent along x, so that the result does not depend on an arbitrary
        # rotation.
        centered = positions - positions.mean(axis=0)
        _, axes = np.linalg.eigh(centered.T @ centered)
        return np.asarray(centered @ axes[:, ::-1], dtype=np.float64)
