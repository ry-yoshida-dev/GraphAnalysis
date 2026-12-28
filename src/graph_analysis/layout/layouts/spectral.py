from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from ...algorithms.spectral import SpectralAnalyzer
from ...matrix.laplacian_normalization import LaplacianNormalization
from ...matrix.matrices.adjacency import AdjacencyMatrix
from ..component_packer import ComponentPacker
from ..layout import Layout
from ..method import LayoutMethod


@dataclass(frozen=True)
class SpectralLayout(Layout, method=LayoutMethod.SPECTRAL):
    """
    Coordinates from the second and third smallest Laplacian eigenvectors.

    Shows clusters and the overall shape of large graphs quickly, but nodes with the same
    neighbors can land on the same point. A heavier edge pulls its nodes closer. Directed
    graphs are laid out without their directions, and unconnected components side by side,
    each scaled to a mean edge length of one.

    Attributes
    ----------
    analyzer : SpectralAnalyzer
        Laplacian and eigen solver. The random walk Laplacian keeps nodes of low degree from
        flying outwards.
    packer : ComponentPacker
        Arranges the connected components.
    """

    analyzer: SpectralAnalyzer = field(
        default_factory=lambda: SpectralAnalyzer(LaplacianNormalization.RANDOM_WALK)
    )
    packer: ComponentPacker = field(default_factory=ComponentPacker)

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(SpectralAnalyzer, analyzer=self.analyzer)
        ParameterValidator.require_instances(ComponentPacker, packer=self.packer)

    def compute(self, adjacency: AdjacencyMatrix) -> Float64Array:
        """
        Place every node.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to lay out, with non-negative weights when the analyzer uses them.

        Returns
        -------
        Float64Array
            Coordinates with shape ``(N, 2)``.

        Raises
        ------
        ValueError
            If the analyzer uses the weights and one is negative.
        """
        if self.analyzer.is_weighted and not adjacency.is_nonnegative:
            raise ValueError("a weighted spectral layout needs non-negative weights")
        return self.packer.compute(adjacency.symmetrized(), self._place_connected)

    def _place_connected(self, adjacency: AdjacencyMatrix) -> Float64Array:
        if adjacency.node_count == 2:
            return np.array([[0.0, 0.0], [1.0, 0.0]])
        positions = self.analyzer.embedding(adjacency, 2)
        edges = adjacency.edges()
        is_loop = edges.sources == edges.targets
        spans = positions[edges.sources[~is_loop]] - positions[edges.targets[~is_loop]]
        mean_length = float(np.linalg.norm(spans, axis=1).mean())
        return positions / mean_length if mean_length > 0.0 else positions
