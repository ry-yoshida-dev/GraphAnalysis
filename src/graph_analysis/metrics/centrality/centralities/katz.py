from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from ....matrix.matrices.adjacency import AdjacencyMatrix
from ....matrix.type_alias import SparseMatrix
from ..centrality import Centrality
from ..cyclic_core import CyclicCore
from ..linear_system.solver import LinearSystemSolver
from ..method import CentralityMethod
from ..scaling import CentralityScaling


@dataclass(frozen=True)
class KatzCentrality(Centrality, method=CentralityMethod.KATZ):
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
        Whether to refuse an attenuation at which the series diverges. With nonnegative
        weights no eigenvalue is computed, so periodic graphs such as a directed cycle,
        whose eigenvalues ARPACK cannot separate, are handled: a few power steps bound
        ``rho(W)`` from both sides by the Collatz-Wielandt inequality, and when the bounds
        do not decide, the solution is the proof, since a positive ``x`` with
        ``x - attenuation W^T x > 0`` gives ``attenuation rho(W) < 1``. With a negative
        weight the check costs one dominant eigenvalue of the nodes on cycles. A DAG, with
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
        ParameterValidator.require_real_numbers(attenuation=self.attenuation, bias=self.bias)
        ParameterValidator.require_booleans(
            is_weighted=self.is_weighted, is_convergence_checked=self.is_convergence_checked
        )
        if self.scaling is not None:
            ParameterValidator.require_instances(CentralityScaling, scaling=self.scaling)
        ParameterValidator.require_instances(LinearSystemSolver, solver=self.solver)
        if not self.attenuation > 0.0:
            raise ValueError(f"attenuation must be positive, got {self.attenuation}")
        if not self.bias > 0.0:
            raise ValueError(f"bias must be positive, got {self.bias}")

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
            Katz centrality of each node, with shape ``(N,)``.

        Raises
        ------
        ValueError
            If the convergence check finds ``attenuation >= 1 / rho(W)``, or, with
            nonnegative weights, cannot prove ``attenuation < 1 / rho(W)`` from the solution.
        ArithmeticError
            If the iterative solver does not converge, or, near ``1 / rho(W)``, the scores
            span so many orders of magnitude that float64 cannot prove convergence.
        """
        matrix = adjacency.sparse if self.is_weighted else adjacency.to_adjacency().sparse
        operator = matrix.T.tocsr()
        is_nonnegative = bool(np.all(operator.data >= 0.0))
        is_proof_needed = False
        if self.is_convergence_checked:
            if is_nonnegative:
                lower, upper = CyclicCore(operator).spectral_radius_bounds()
                self._check_radius(lower)
                is_proof_needed = self.attenuation * upper >= 1.0
            else:
                self._check_radius(CyclicCore(operator).spectral_radius())
        offset = np.full(adjacency.node_count, self.bias, dtype=np.float64)
        scores = self.solver.solve(operator, self.attenuation, offset)
        if is_proof_needed:
            self._prove_convergence(operator, scores)
        return scores if self.scaling is None else self.scaling.apply(scores)

    def _prove_convergence(self, operator: SparseMatrix, scores: Float64Array) -> None:
        walked = self.attenuation * np.asarray(operator @ scores, dtype=np.float64)
        remainder = scores - walked
        if np.all(scores > 0.0) and np.all(remainder > 0.0):
            return
        # Rounding of the product and the subtraction, a few units in the last place.
        rounding = 4.0 * np.finfo(np.float64).eps * (np.abs(scores) + np.abs(walked))
        if np.all(scores > 0.0) and np.all(remainder >= -rounding):
            raise ArithmeticError(
                f"cannot prove attenuation {self.attenuation} below 1 / rho(W) in float64: the "
                f"scores span {np.log10(scores.max() / scores.min()):.0f} orders of magnitude, "
                f"so the bias vanishes in rounding; lower the attenuation, or set "
                f"is_convergence_checked=False to accept the scores unproven"
            )
        raise ValueError(
            f"attenuation must be below 1 / rho(W) for the series to converge, got "
            f"{self.attenuation}: the solution is not a positive fixed point"
        )

    def _check_radius(self, radius: float) -> None:
        if self.attenuation * radius >= 1.0:
            raise ValueError(
                f"attenuation must be below 1 / rho(W) <= {1.0 / radius:.6g} for the series "
                f"to converge, got {self.attenuation}"
            )
