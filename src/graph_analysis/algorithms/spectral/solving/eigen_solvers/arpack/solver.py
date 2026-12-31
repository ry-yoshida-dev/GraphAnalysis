from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from parameter_validator import ParameterValidator
from scipy.sparse import csgraph
from scipy.sparse.linalg import eigsh

from ......matrix.type_alias import SparseMatrix
from ....decomposition import SpectralDecomposition
from ....spectrum_end import SpectrumEnd
from ...eigen_solver import EigenSolver
from ...method import EigenSolverMethod
from .transform import SpectralTransform


@dataclass(frozen=True)
class ArpackEigenSolver(EigenSolver, method=EigenSolverMethod.ARPACK):
    """
    Implicitly restarted Lanczos iteration from ARPACK on the sparse matrix.

    Costs a few sparse matrix-vector products per iteration, so it scales to millions of
    nodes when few eigenpairs are needed. Fewer than ``N`` eigenpairs only.

    For the smallest eigenvalues of a matrix with a known lower bound, such as a Laplacian,
    the solver can use shift-invert mode: it factorizes ``A - sigma I`` once, with ``sigma``
    just below the bound, and iterates with its inverse, whose largest eigenvalues are the
    smallest of ``A``. This converges in a few iterations where plain Lanczos needs
    thousands, at the cost of one sparse LU factorization, which is cheap for meshes but
    nearly dense for random graphs; ``SpectralTransform.AUTO`` decides from the estimated
    fill.

    Attributes
    ----------
    tolerance : float
        Relative accuracy of the eigenvalues. Zero means machine precision.
    max_iterations : int | None
        Maximum number of restarts. ``None`` lets ARPACK use ``10 N``.
    lanczos_vector_count : int | None
        Size of the Lanczos basis, more than ``count``. ``None`` lets ARPACK use
        ``min(N, max(2 count + 1, 20))``.
    spectral_transform : SpectralTransform
        How the smallest eigenvalues are reached when a lower bound is known.
    fill_ratio_limit : float
        For ``SpectralTransform.AUTO``, the largest estimated fill of the factorization,
        relative to ``nnz * sqrt(N)``, at which shift-invert mode is used.
    relative_shift : float
        Distance of ``sigma`` below the lower bound, relative to the largest absolute row
        sum of the matrix, which bounds its spectral radius. Smaller values separate the
        smallest eigenvalues better but make the factorization closer to singular.
    random_seed : int | None
        Seed of the starting vector, for reproducible results. ``None`` draws a fresh one.
    """

    tolerance: float = 0.0
    max_iterations: int | None = None
    lanczos_vector_count: int | None = None
    spectral_transform: SpectralTransform = SpectralTransform.AUTO
    fill_ratio_limit: float = 1.0
    relative_shift: float = 1e-4
    random_seed: int | None = 0

    def __post_init__(self) -> None:
        ParameterValidator.require_real_numbers(
            tolerance=self.tolerance,
            fill_ratio_limit=self.fill_ratio_limit,
            relative_shift=self.relative_shift,
        )
        ParameterValidator.require_integers(
            max_iterations=self.max_iterations, lanczos_vector_count=self.lanczos_vector_count
        )
        ParameterValidator.require_instances(
            SpectralTransform, spectral_transform=self.spectral_transform
        )
        ParameterValidator.require_seeds(random_seed=self.random_seed)
        if self.tolerance < 0.0:
            raise ValueError(f"tolerance must be non-negative, got {self.tolerance}")
        if self.max_iterations is not None and self.max_iterations < 1:
            raise ValueError(f"max_iterations must be positive, got {self.max_iterations}")
        if self.lanczos_vector_count is not None and self.lanczos_vector_count < 2:
            raise ValueError(
                f"lanczos_vector_count must be at least 2, got {self.lanczos_vector_count}"
            )
        if not self.fill_ratio_limit > 0.0:
            raise ValueError(f"fill_ratio_limit must be positive, got {self.fill_ratio_limit}")
        if not self.relative_shift > 0.0:
            raise ValueError(f"relative_shift must be positive, got {self.relative_shift}")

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
            Number of eigenpairs, from one to ``N - 1``.
        end : SpectrumEnd
            Which end of the spectrum.
        lower_bound : float | None
            A known lower bound of the spectrum, enabling shift-invert mode for the smallest
            eigenvalues.

        Returns
        -------
        SpectralDecomposition
            The ``count`` eigenpairs closest to ``end``, ascending.

        Raises
        ------
        ValueError
            If ``count`` is out of range, or ``lanczos_vector_count`` does not exceed it.
        scipy.sparse.linalg.ArpackNoConvergence
            If the iteration does not converge within ``max_iterations``.
        """
        size = self._validate_count(matrix, count, matrix.shape[0] - 1)
        if self.lanczos_vector_count is not None and not (
            count < self.lanczos_vector_count <= size
        ):
            raise ValueError(
                f"lanczos_vector_count must lie in ({count}, {size}], got "
                f"{self.lanczos_vector_count}"
            )
        start = np.random.default_rng(self.random_seed).uniform(-1.0, 1.0, size)
        if (
            end is SpectrumEnd.SMALLEST
            and lower_bound is not None
            and self._is_shift_inverted(matrix)
        ):
            scale = float(np.max(abs(matrix).sum(axis=1), initial=0.0))
            sigma = lower_bound - self.relative_shift * max(scale, 1.0)
            values, vectors = eigsh(
                matrix.tocsc(),
                k=count,
                sigma=sigma,
                which="LM",
                v0=start,
                ncv=self.lanczos_vector_count,
                maxiter=self.max_iterations,
                tol=self.tolerance,
            )
        else:
            values, vectors = eigsh(
                matrix,
                k=count,
                which="SA" if end is SpectrumEnd.SMALLEST else "LA",
                v0=start,
                ncv=self.lanczos_vector_count,
                maxiter=self.max_iterations,
                tol=self.tolerance,
            )
        return SpectralDecomposition.from_unsorted(values, vectors)

    def _is_shift_inverted(self, matrix: SparseMatrix) -> bool:
        match self.spectral_transform:
            case SpectralTransform.AUTO:
                return self._is_factorization_affordable(matrix)
            case SpectralTransform.NONE:
                return False
            case SpectralTransform.SHIFT_INVERT:
                return True

    def _is_factorization_affordable(self, matrix: SparseMatrix) -> bool:
        # A two-dimensional mesh, whose profile grows as ``N^1.5``, stays within this budget at
        # every size, while an expander, whose profile grows as ``N^2``, exceeds it once ``N`` is
        # a few hundred.
        size = matrix.shape[0]
        budget = self.fill_ratio_limit * max(matrix.nnz, size) * math.sqrt(size)
        return self._estimated_fill(matrix) <= budget

    @staticmethod
    def _estimated_fill(matrix: SparseMatrix) -> int:
        # Bounds the nonzeros of a sparse factorization in ``O(N + M)``: the profile under the
        # reverse Cuthill-McKee ordering, the number of entries between each row's first nonzero
        # and its diagonal, contains every fill-in of a factorization in that order.
        order = csgraph.reverse_cuthill_mckee(matrix, symmetric_mode=True)
        position = np.empty_like(order)
        position[order] = np.arange(order.size, dtype=order.dtype)
        coordinates = matrix.tocoo()
        rows = position[coordinates.row]
        columns = position[coordinates.col]
        first = np.arange(order.size)
        np.minimum.at(first, rows, columns)
        return int(np.sum(np.arange(order.size) - first)) + order.size
