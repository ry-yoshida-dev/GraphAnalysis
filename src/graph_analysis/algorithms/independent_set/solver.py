from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator
from scipy.optimize import LinearConstraint

from ...matrix.matrices.adjacency import AdjacencyMatrix
from ..clique.edge_cover import CliqueEdgeCover
from ..mathematical_program import BinaryProgram


@dataclass(frozen=True)
class IndependentSetSolver:
    """
    Heaviest set of nodes with no edge between any two of them.

    Such as the most tasks that do not conflict. The nodes left out are the lightest set that
    touches every edge, the minimum vertex cover. Solved exactly as an integer program by
    HiGHS, so time grows exponentially in the worst case.

    Attributes
    ----------
    time_limit_seconds : float | None
        Time after which the search is given up, positive. ``None`` sets no limit.
    """

    time_limit_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.time_limit_seconds is not None:
            ParameterValidator.require_finite_numbers(time_limit_seconds=self.time_limit_seconds)
            if not self.time_limit_seconds > 0.0:
                raise ValueError(
                    f"time_limit_seconds must be positive, got {self.time_limit_seconds}"
                )

    def solve(
        self, adjacency: AdjacencyMatrix, node_weights: ArrayLike | None = None
    ) -> IndexArray:
        """
        Find the heaviest independent set.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Undirected graph, whose edge weights and self-loops do not matter.
        node_weights : ArrayLike | None
            Value of each node, with shape ``(N,)``. ``None`` counts each as one.

        Returns
        -------
        IndexArray
            Nodes of the set, ascending.

        Raises
        ------
        ValueError
            If the graph is directed, or there is not one finite weight per node.
        TimeoutError
            If the time limit passed.
        """
        if not adjacency.is_symmetric:
            raise ValueError("independent sets are defined here for undirected graphs")
        node_count = adjacency.node_count
        weights = (
            np.ones(node_count)
            if node_weights is None
            else np.asarray(node_weights, dtype=np.float64)
        )
        if weights.shape != (node_count,) or not np.all(np.isfinite(weights)):
            raise ValueError(f"node_weights must be {node_count} finite numbers, one per node")
        cliques = CliqueEdgeCover.from_adjacency(adjacency.without_self_loops()).members
        if cliques.shape[0] == 0:
            return np.flatnonzero(weights > 0.0)
        program = BinaryProgram(-weights, [LinearConstraint(cliques, -np.inf, 1.0)])
        is_chosen = program.minimize(self.time_limit_seconds)
        if is_chosen is None:
            raise RuntimeError("HiGHS found the program infeasible, although no node meets it")
        return np.flatnonzero(is_chosen)
