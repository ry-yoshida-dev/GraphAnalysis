from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from parameter_validator import ParameterValidator
from scipy.sparse import diags_array
from scipy.sparse.linalg import lobpcg

from .....matrices.type_alias import SparseMatrix
from ...decomposition import SpectralDecomposition
from ...spectrum_end import SpectrumEnd
from ..count_validation import validated_count
from ..eigen_solver import EigenSolver
from ..method import EigenSolverMethod

# LOBPCG iterates on a block of 3 count vectors and is unreliable when that block is not
# small next to the matrix; SciPy itself falls back to a dense solver below this ratio.
MINIMUM_SIZE_PER_EIGENPAIR = 5
EPSILON_ROOT = float(np.sqrt(np.finfo(np.float64).eps))


@dataclass(frozen=True)
class LobpcgEigenSolver(EigenSolver, method=EigenSolverMethod.LOBPCG):
    """
    Locally optimal block preconditioned conjugate gradient (Knyazev).

    Iterates on a whole block of vectors with sparse matrix products only, without a
    factorization, so memory stays ``O(N count)``: suited to very large graphs where the LU
    factorization of ARPACK's shift-invert mode does not fit, and to many eigenpairs at once.
    Needs ``N >= 5 count``.

    Attributes
    ----------
    tolerance : float | None
        Residual norm at which an eigenpair counts as converged. ``None`` uses
        ``sqrt(eps)`` times the largest absolute row sum of the matrix, which bounds its
        spectral radius. SciPy's own default, ``sqrt(eps) N``, loosens with the graph size
        and leaves eigenvalues of large meshes with relative errors near ``1e-3``.
    max_iterations : int
        Maximum number of iterations.
    is_jacobi_preconditioned : bool
        Whether to precondition with the inverse diagonal of the matrix. For a Laplacian
        this is the inverse degree, which speeds convergence on graphs with uneven degrees.
    random_seed : int | None
        Seed of the starting block, for reproducible results. ``None`` draws a fresh one.
    """

    tolerance: float | None = None
    max_iterations: int = 5000
    is_jacobi_preconditioned: bool = True
    random_seed: int | None = 0

    def __post_init__(self) -> None:
        if self.tolerance is not None:
            ParameterValidator.require_real_numbers(tolerance=self.tolerance)
        ParameterValidator.require_integers(max_iterations=self.max_iterations)
        ParameterValidator.require_booleans(is_jacobi_preconditioned=self.is_jacobi_preconditioned)
        ParameterValidator.require_seeds(random_seed=self.random_seed)
        if self.tolerance is not None and not self.tolerance > 0.0:
            raise ValueError(f"tolerance must be positive, got {self.tolerance}")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be positive, got {self.max_iterations}")

    def solve(
        self,
        matrix: SparseMatrix,
        count: int,
        end: SpectrumEnd,
        lower_bound: float | None = None,
    ) -> SpectralDecomposition:
        """
        Compute eigenpairs.

        Parameters
        ----------
        matrix : SparseMatrix
            Real symmetric ``(N, N)`` matrix.
        count : int
            Number of eigenpairs, from one to ``N // 5``.
        end : SpectrumEnd
            Which end of the spectrum.
        lower_bound : float | None
            Unused: LOBPCG needs no bound.

        Returns
        -------
        SpectralDecomposition
            The ``count`` eigenpairs closest to ``end``, ascending.

        Raises
        ------
        ValueError
            If ``count`` is out of range.
        ArithmeticError
            If an eigenpair's residual norm still exceeds the tolerance after
            ``max_iterations``.
        """
        size = validated_count(matrix, count, matrix.shape[0] // MINIMUM_SIZE_PER_EIGENPAIR)
        start = np.random.default_rng(self.random_seed).standard_normal((size, count))
        preconditioner = None
        if self.is_jacobi_preconditioned:
            diagonal = np.abs(matrix.diagonal())
            inverse = np.divide(1.0, diagonal, out=np.ones_like(diagonal), where=diagonal > 0.0)
            preconditioner = diags_array(inverse, format="csr")
        scale = float(np.max(abs(matrix).sum(axis=1), initial=0.0))
        tolerance = self.tolerance if self.tolerance is not None else EPSILON_ROOT * max(scale, 1.0)
        # SciPy only warns when the iteration stops short; the residuals decide here instead,
        # so that a result that did not converge raises like the other solvers.
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            values, vectors = lobpcg(
                matrix,
                start,
                M=preconditioner,
                tol=tolerance,
                maxiter=self.max_iterations,
                largest=end is SpectrumEnd.LARGEST,
            )
        residuals = np.linalg.norm(matrix @ vectors - vectors * values, axis=0)
        if np.any(residuals > tolerance):
            raise ArithmeticError(
                f"LOBPCG did not converge within {self.max_iterations} iterations: residual "
                f"norm {float(residuals.max()):.3g} exceeds the tolerance {tolerance:.3g}"
            )
        return SpectralDecomposition.from_unsorted(values, vectors)
