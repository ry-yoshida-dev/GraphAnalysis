from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from ......conversion import IgraphConverter
from ......matrix.matrices.adjacency import AdjacencyMatrix
from ..method import BetweennessSolverMethod
from ..solver import BetweennessSolver


@dataclass(frozen=True)
class IgraphBetweennessSolver(BetweennessSolver, method=BetweennessSolverMethod.IGRAPH):
    """
    Betweenness from python-igraph.

    Attributes
    ----------
    path_length_cutoff : float | None
        Only paths up to this length count, which estimates betweenness locally at a
        fraction of the cost. ``None`` counts every path, giving exact betweenness.
    converter : IgraphConverter
        Conversion to igraph.
    """

    path_length_cutoff: float | None = None
    converter: IgraphConverter = field(default_factory=IgraphConverter)

    def __post_init__(self) -> None:
        if self.path_length_cutoff is not None:
            ParameterValidator.require_real_numbers(path_length_cutoff=self.path_length_cutoff)
        ParameterValidator.require_instances(IgraphConverter, converter=self.converter)
        if self.path_length_cutoff is not None and not self.path_length_cutoff > 0.0:
            raise ValueError(f"path_length_cutoff must be positive, got {self.path_length_cutoff}")

    def solve(self, adjacency: AdjacencyMatrix, is_weighted: bool) -> Float64Array:
        """
        Compute betweenness.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to analyze. Weighted paths need positive weights.
        is_weighted : bool
            Whether a path's length is the sum of its edge weights, or its number of edges.

        Returns
        -------
        Float64Array
            Unnormalized betweenness of each node, with shape ``(N,)``.
        """
        scores = self.converter.to_igraph(adjacency).betweenness(
            directed=not adjacency.is_symmetric,
            cutoff=self.path_length_cutoff,
            weights=self.converter.weight_attribute if is_weighted else None,
        )
        return np.asarray(scores, dtype=np.float64).reshape(adjacency.node_count)
