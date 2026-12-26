from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array

from ....graphs.graph import Graph
from ..centrality import Centrality
from ..linear_system_solver import LinearSystemSolver
from ..scaling import CentralityScaling
from ..spectral_radius import spectral_radius


@dataclass(frozen=True)
class KatzCentrality(Centrality):
    """
    Walks of every length into a node, each damped by ``attenuation`` per edge.

    Solves ``x = attenuation W^T x + bias``, which sums the series
    ``bias + a W^T bias + a^2 (W^T)^2 bias + ...``. Unlike eigenvector centrality it gives
    every node at least its bias, so it is informative on graphs that are not strongly
    connected. The series converges only for ``attenuation < 1 / rho(W)``.

    Attributes
    ----------
    attenuation : float
        Damping per edge, positive and below ``1 / rho(W)``.
    bias : float
        Centrality each node has on its own, positive.
    is_weighted : bool
        Whether walks count in proportion to the product of their edge weights.
    scaling : CentralityScaling | None
        How the scores are scaled. ``None`` keeps the raw series sum.
    is_convergence_checked : bool
        Whether to compute the spectral radius and refuse an attenuation at which the
        series diverges. Costs one dominant eigenvalue of the nodes on cycles; a DAG, with
        none, converges at every attenuation.
    solver : LinearSystemSolver
        How the linear system is solved.
    """

    attenuation: float = 0.1
    bias: float = 1.0
    is_weighted: bool = True
    scaling: CentralityScaling | None = CentralityScaling.UNIT_LENGTH
    is_convergence_checked: bool = True
    solver: LinearSystemSolver = field(default_factory=LinearSystemSolver)

    def __post_init__(self) -> None:
        if not self.attenuation > 0.0:
            raise ValueError(f"attenuation must be positive, got {self.attenuation}")
        if not self.bias > 0.0:
            raise ValueError(f"bias must be positive, got {self.bias}")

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
            Katz centrality of each node, with shape ``(N,)``.

        Raises
        ------
        ValueError
            If the convergence check finds ``attenuation >= 1 / rho(W)``.
        """
        matrix = graph.weight_matrix.sparse if self.is_weighted else graph.adjacency_matrix.sparse
        operator = matrix.T.tocsr()
        if self.is_convergence_checked:
            radius = spectral_radius(operator)
            if self.attenuation * radius >= 1.0:
                raise ValueError(
                    f"attenuation must be below 1 / rho(W) = {1.0 / radius:.6g} for the "
                    f"series to converge, got {self.attenuation}"
                )
        offset = np.full(graph.node_count, self.bias, dtype=np.float64)
        scores = self.solver.solve(operator, self.attenuation, offset)
        return scores if self.scaling is None else self.scaling.apply(scores)
