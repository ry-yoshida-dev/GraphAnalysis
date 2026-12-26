from __future__ import annotations

from dataclasses import dataclass, field

from array_type import Float64Array
from parameter_validator import ParameterValidator

from .....graphs.graph import Graph
from ...centrality import Centrality
from .method import BetweennessBackend
from .solver import BetweennessSolver
from .solvers import IgraphBetweennessSolver, NetworkxBetweennessSolver


@dataclass(frozen=True)
class BetweennessCentrality(Centrality):
    """
    Share of shortest paths between other nodes that pass through a node (Freeman).

    SciPy has no betweenness, so this delegates Brandes' algorithm to python-igraph or
    NetworkX, both optional dependencies. Normalization is applied here, the same for both
    backends.

    Attributes
    ----------
    backend : BetweennessBackend
        Library that runs the algorithm.
    is_weighted : bool
        Whether a path's length is the sum of its edge weights, which must then be positive,
        or its number of edges.
    is_normalized : bool
        Whether to divide by the number of pairs of other nodes, ``(N - 1)(N - 2)`` for a
        directed graph and half that for an undirected one, giving values in ``[0, 1]``.
    igraph : IgraphBetweennessSolver
        Settings of the igraph backend.
    networkx : NetworkxBetweennessSolver
        Settings of the NetworkX backend.
    """

    backend: BetweennessBackend = BetweennessBackend.IGRAPH
    is_weighted: bool = False
    is_normalized: bool = True
    igraph: IgraphBetweennessSolver = field(default_factory=IgraphBetweennessSolver)
    networkx: NetworkxBetweennessSolver = field(default_factory=NetworkxBetweennessSolver)

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(BetweennessBackend, backend=self.backend)
        ParameterValidator.require_booleans(
            is_weighted=self.is_weighted, is_normalized=self.is_normalized
        )
        ParameterValidator.require_instances(IgraphBetweennessSolver, igraph=self.igraph)
        ParameterValidator.require_instances(NetworkxBetweennessSolver, networkx=self.networkx)

    @property
    def solver(self) -> BetweennessSolver:
        """
        Solver selected by :attr:`backend`.

        Returns
        -------
        BetweennessSolver
            The configured solver.
        """
        match self.backend:
            case BetweennessBackend.IGRAPH:
                return self.igraph
            case BetweennessBackend.NETWORKX:
                return self.networkx

    def compute(self, graph: Graph) -> Float64Array:
        """
        Score every node.

        Parameters
        ----------
        graph : Graph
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
            If the backend's library is not installed.
        """
        if (
            self.is_weighted
            and graph.edge_count > 0
            and graph.weight_matrix.sparse.data.min() <= 0.0
        ):
            raise ValueError("weighted betweenness needs positive weights")
        scores = self.solver.solve(graph, self.is_weighted)
        pair_count = (graph.node_count - 1) * (graph.node_count - 2)
        if not self.is_normalized or pair_count == 0:
            return scores
        if not graph.is_directed:
            pair_count //= 2
        return scores / pair_count
