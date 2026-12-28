from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from ......conversion import NetworkxConverter
from ......matrix.matrices.adjacency import AdjacencyMatrix
from ..method import BetweennessSolverMethod
from ..solver import BetweennessSolver


@dataclass(frozen=True)
class NetworkxBetweennessSolver(BetweennessSolver, method=BetweennessSolverMethod.NETWORKX):
    """
    Betweenness from NetworkX.

    Attributes
    ----------
    sample_count : int | None
        Number of source nodes sampled to estimate betweenness, with the estimate scaled
        to all sources. ``None`` uses every source, giving exact betweenness.
    random_seed : int | None
        Seed of the source sample, for reproducible estimates.
    converter : NetworkxConverter
        Conversion to NetworkX.
    """

    sample_count: int | None = None
    random_seed: int | None = 0
    converter: NetworkxConverter = field(default_factory=NetworkxConverter)

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(sample_count=self.sample_count)
        ParameterValidator.require_seeds(random_seed=self.random_seed)
        ParameterValidator.require_instances(NetworkxConverter, converter=self.converter)
        if self.sample_count is not None and self.sample_count < 1:
            raise ValueError(f"sample_count must be positive, got {self.sample_count}")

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

        Raises
        ------
        ValueError
            If ``sample_count`` exceeds the number of nodes.
        """
        if self.sample_count is not None and self.sample_count > adjacency.node_count:
            raise ValueError(
                f"sample_count must not exceed the {adjacency.node_count} nodes, got "
                f"{self.sample_count}"
            )
        converted = self.converter.to_networkx(adjacency)
        import networkx

        scores = networkx.betweenness_centrality(
            converted,
            k=self.sample_count,
            normalized=False,
            weight=self.converter.weight_attribute if is_weighted else None,
            seed=self.random_seed,
        )
        result = np.zeros(adjacency.node_count, dtype=np.float64)
        result[np.fromiter(scores.keys(), dtype=np.intp)] = np.fromiter(
            scores.values(), dtype=np.float64
        )
        return result
