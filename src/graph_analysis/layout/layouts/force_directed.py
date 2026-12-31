from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from ...conversion import IgraphConverter
from ...conversion.igraph import seeded_igraph
from ...matrix.matrices.adjacency import AdjacencyMatrix
from ..layout import Layout
from ..method import LayoutMethod


@dataclass(frozen=True)
class ForceDirectedLayout(Layout, method=LayoutMethod.FORCE_DIRECTED):
    """
    Fruchterman-Reingold forces, from python-igraph: edges attract, nodes repel.

    From 1,000 nodes on, igraph ignores the repulsion between distant nodes, which keeps
    large graphs feasible.

    Attributes
    ----------
    is_weighted : bool
        Whether a heavier edge pulls harder, in which case weights must be positive, or all
        edges pull alike.
    iteration_count : int
        Number of iterations, positive.
    random_seed : int | None
        Seed of the run, for reproducible results. ``None`` uses igraph's current generator.
    converter : IgraphConverter
        Conversion to igraph.

    Notes
    -----
    A seeded run replaces igraph's process-wide random number generator while it lasts and
    leaves igraph's default one behind, so seeded runs must not overlap across threads.
    """

    is_weighted: bool = True
    iteration_count: int = 500
    random_seed: int | None = 0
    converter: IgraphConverter = field(default_factory=IgraphConverter)

    def __post_init__(self) -> None:
        ParameterValidator.require_booleans(is_weighted=self.is_weighted)
        ParameterValidator.require_integers(iteration_count=self.iteration_count)
        ParameterValidator.require_seeds(random_seed=self.random_seed)
        ParameterValidator.require_instances(IgraphConverter, converter=self.converter)
        if self.iteration_count < 1:
            raise ValueError(f"iteration_count must be positive, got {self.iteration_count}")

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
        ModuleNotFoundError
            If python-igraph is not installed.
        """
        if self.is_weighted and np.any(adjacency.sparse.data <= 0.0):
            raise ValueError("a weighted force-directed layout needs positive weights")
        converted = self.converter.to_igraph(adjacency)
        with seeded_igraph(self.random_seed):
            placed = converted.layout_fruchterman_reingold(
                weights=self.converter.weight_attribute if self.is_weighted else None,
                niter=self.iteration_count,
            )
        return np.asarray(placed.coords, dtype=np.float64).reshape(-1, 2)
