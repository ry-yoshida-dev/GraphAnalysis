from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator
from scipy.sparse import eye_array
from scipy.sparse.linalg import gmres, spsolve

from ....matrices.type_alias import SparseMatrix
from .method import LinearSystemMethod


@dataclass(frozen=True)
class LinearSystemSolver:
    """
    Solves ``x = c M x + b`` for a sparse ``M``.

    Attributes
    ----------
    method : LinearSystemMethod
        Algorithm to use. GMRES by default, whose memory stays linear in the graph size;
        the LU factors of the direct method grow to gigabytes on graphs of tens of
        thousands of nodes and edges.
    tolerance : float
        For the iterative methods, the residual norm relative to ``b`` (GMRES) or the
        L1 change per step (power iteration) at which to stop.
    max_iterations : int
        For the iterative methods, the maximum number of iterations: restart cycles for
        GMRES, steps for power iteration.
    restart_length : int
        For GMRES, the Krylov steps per restart cycle, positive.
    stagnation_ratio : float
        For GMRES, in ``(0, 1]``: once a restart cycle shrinks the residual by less than
        this factor, GMRES hands over to power iteration. Restarted GMRES never accepts a
        larger residual, so on strongly non-normal matrices, such as a long directed
        cycle with uneven weights, it can stall, while power iteration, whose residual may
        grow for a while before it decays, still converges whenever ``rho(c M) < 1``. The
        handover keeps the GMRES iterate and the remaining budget of
        ``max_iterations * restart_length`` products. ``1`` hands over only on a cycle
        that makes no progress.
    """

    method: LinearSystemMethod = LinearSystemMethod.GMRES
    tolerance: float = 1e-12
    max_iterations: int = 1000
    restart_length: int = 20
    stagnation_ratio: float = 0.9

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(LinearSystemMethod, method=self.method)
        ParameterValidator.require_real_numbers(
            tolerance=self.tolerance, stagnation_ratio=self.stagnation_ratio
        )
        ParameterValidator.require_integers(
            max_iterations=self.max_iterations, restart_length=self.restart_length
        )
        if not self.tolerance > 0.0:
            raise ValueError(f"tolerance must be positive, got {self.tolerance}")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be positive, got {self.max_iterations}")
        if self.restart_length < 1:
            raise ValueError(f"restart_length must be positive, got {self.restart_length}")
        if not 0.0 < self.stagnation_ratio <= 1.0:
            raise ValueError(f"stagnation_ratio must lie in (0, 1], got {self.stagnation_ratio}")

    def solve(self, matrix: SparseMatrix, factor: float, offset: Float64Array) -> Float64Array:
        """
        Solve the fixed point.

        Parameters
        ----------
        matrix : SparseMatrix
            ``M``, with shape ``(N, N)``.
        factor : float
            ``c``.
        offset : Float64Array
            ``b``, with shape ``(N,)`` or ``(N, K)`` for several right-hand sides at once.

        Returns
        -------
        Float64Array
            ``x``, with the shape of ``offset``.

        Raises
        ------
        ArithmeticError
            If an iterative method does not converge within its budget.
        """
        match self.method:
            case LinearSystemMethod.DIRECT:
                system = (eye_array(matrix.shape[0], format="csc") - factor * matrix).tocsc()
                return np.asarray(spsolve(system, offset), dtype=np.float64).reshape(offset.shape)
            case LinearSystemMethod.GMRES:
                return self._gmres(matrix, factor, offset)
            case LinearSystemMethod.POWER_ITERATION:
                return self._power_iteration(matrix, factor, offset)

    def _gmres(self, matrix: SparseMatrix, factor: float, offset: Float64Array) -> Float64Array:
        system = (eye_array(matrix.shape[0], format="csr") - factor * matrix).tocsr()
        columns = offset.reshape(offset.shape[0], -1)
        solution = np.empty_like(columns)
        for index in range(columns.shape[1]):
            solution[:, index] = self._gmres_column(matrix, system, factor, columns[:, index])
        return solution.reshape(offset.shape)

    def _gmres_column(
        self, matrix: SparseMatrix, system: SparseMatrix, factor: float, target: Float64Array
    ) -> Float64Array:
        limit = self.tolerance * float(np.linalg.norm(target))
        estimate = target.copy()
        residual = float(np.linalg.norm(target - system @ estimate))
        product_budget = self.max_iterations * self.restart_length
        for _ in range(self.max_iterations):
            if residual <= limit:
                return estimate
            # One restart cycle per call, so that each cycle's progress can be judged.
            updated, _ = gmres(
                system,
                target,
                x0=estimate,
                rtol=self.tolerance,
                atol=0.0,
                restart=self.restart_length,
                maxiter=1,
            )
            updated_residual = float(np.linalg.norm(target - system @ updated))
            product_budget -= self.restart_length
            is_stalled = updated_residual > self.stagnation_ratio * residual
            if updated_residual < residual:
                estimate, residual = np.asarray(updated, dtype=np.float64), updated_residual
            if is_stalled:
                return self._hand_over(matrix, factor, target, estimate, limit, product_budget)
        if residual <= limit:
            return estimate
        raise ArithmeticError(f"GMRES did not converge within {self.max_iterations} restart cycles")

    def _hand_over(
        self,
        matrix: SparseMatrix,
        factor: float,
        target: Float64Array,
        estimate: Float64Array,
        limit: float,
        product_budget: int,
    ) -> Float64Array:
        # x <- c M x + b changes x by exactly the residual of x, so the change is the
        # stopping test GMRES uses.
        for _ in range(max(product_budget, 0)):
            with np.errstate(over="ignore", invalid="ignore"):
                updated = np.asarray(factor * (matrix @ estimate) + target, dtype=np.float64)
                change = float(np.linalg.norm(updated - estimate))
            if not np.isfinite(change):
                raise ArithmeticError(
                    "GMRES stalled and power iteration diverged, so rho(c M) is not below one"
                )
            estimate = updated
            if change <= limit:
                return estimate
        raise ArithmeticError(
            "GMRES stalled and power iteration did not converge within the remaining "
            f"{max(product_budget, 0)} products; rho(c M) may not be below one"
        )

    def _power_iteration(
        self, matrix: SparseMatrix, factor: float, offset: Float64Array
    ) -> Float64Array:
        solution = offset.copy()
        for _ in range(self.max_iterations):
            updated = factor * (matrix @ solution) + offset
            change = float(np.max(np.sum(np.abs(updated - solution), axis=0)))
            solution = updated
            if change <= self.tolerance:
                return solution
        raise ArithmeticError(
            f"power iteration did not converge within {self.max_iterations} iterations"
        )
