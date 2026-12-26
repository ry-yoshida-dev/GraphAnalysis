from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from scipy.sparse import eye_array
from scipy.sparse.linalg import gmres, spsolve

from ...matrices.type_alias import SparseMatrix
from .linear_system_method import LinearSystemMethod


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
        For the iterative methods, the maximum number of iterations.
    """

    method: LinearSystemMethod = LinearSystemMethod.GMRES
    tolerance: float = 1e-12
    max_iterations: int = 1000

    def __post_init__(self) -> None:
        if not self.tolerance > 0.0:
            raise ValueError(f"tolerance must be positive, got {self.tolerance}")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be positive, got {self.max_iterations}")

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
            If an iterative method does not converge within ``max_iterations``.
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
            column, info = gmres(
                system,
                columns[:, index],
                x0=columns[:, index],
                rtol=self.tolerance,
                atol=0.0,
                maxiter=self.max_iterations,
            )
            if info != 0:
                raise ArithmeticError(
                    f"GMRES did not converge within {self.max_iterations} iterations"
                )
            solution[:, index] = column
        return solution.reshape(offset.shape)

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
