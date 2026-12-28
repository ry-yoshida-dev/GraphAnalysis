from __future__ import annotations

from dataclasses import dataclass, field

from array_type import Float64Array
from parameter_validator import ParameterValidator

from .....matrix.matrices.adjacency import AdjacencyMatrix
from ...centrality import Centrality
from ...method import CentralityMethod
from .config import BetweennessSolverConfig
from .method import BetweennessSolverMethod


@dataclass(frozen=True)
class BetweennessCentrality(Centrality, method=CentralityMethod.BETWEENNESS):
    """
    Share of shortest paths between other nodes that pass through a node (Freeman).

    SciPy has no betweenness, so this delegates Brandes' algorithm to python-igraph or
    NetworkX, both optional dependencies, as :attr:`solver` chooses. Normalization is applied
    here, the same for both.

    Attributes
    ----------
    is_weighted : bool
        Whether a path's length is the sum of its edge weights, which must then be positive,
        or its number of edges.
    is_normalized : bool
        Whether to divide by the number of pairs of other nodes, ``(N - 1)(N - 2)`` for a
        directed graph and half that for an undirected one, giving values in ``[0, 1]``.
    solver : BetweennessSolverConfig
        Library that runs the algorithm, and its parameters.
    """

    is_weighted: bool = False
    is_normalized: bool = True
    solver: BetweennessSolverConfig = field(
        default_factory=lambda: BetweennessSolverConfig(BetweennessSolverMethod.IGRAPH)
    )

    def __post_init__(self) -> None:
        ParameterValidator.require_booleans(
            is_weighted=self.is_weighted, is_normalized=self.is_normalized
        )
        ParameterValidator.require_instances(BetweennessSolverConfig, solver=self.solver)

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
            Betweenness of each node, with shape ``(N,)``.

        Raises
        ------
        ValueError
            If the paths are weighted and a weight is not positive.
        ModuleNotFoundError
            If the solver's library is not installed.
        """
        if self.is_weighted and adjacency.edge_count > 0 and adjacency.sparse.data.min() <= 0.0:
            raise ValueError("weighted betweenness needs positive weights")
        scores = self.solver.build().solve(adjacency, self.is_weighted)
        pair_count = (adjacency.node_count - 1) * (adjacency.node_count - 2)
        if not self.is_normalized or pair_count == 0:
            return scores
        if adjacency.is_symmetric:
            pair_count //= 2
        return scores / pair_count
