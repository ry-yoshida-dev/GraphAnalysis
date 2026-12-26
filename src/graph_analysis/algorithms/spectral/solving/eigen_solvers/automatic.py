from __future__ import annotations

from dataclasses import dataclass, field

from parameter_validator import ParameterValidator

from .....matrices.type_alias import SparseMatrix
from ...decomposition import SpectralDecomposition
from ...spectrum_end import SpectrumEnd
from ..eigen_solver import EigenSolver
from ..method import EigenSolverMethod
from .arpack import ArpackEigenSolver
from .dense import DenseEigenSolver


@dataclass(frozen=True)
class AutomaticEigenSolver(EigenSolver, method=EigenSolverMethod.AUTO):
    """
    LAPACK for small matrices or nearly all eigenpairs, ARPACK otherwise.

    Attributes
    ----------
    dense_size_limit : int
        Largest matrix handed to the dense solver, non-negative.
    arpack : ArpackEigenSolver
        Settings of the ARPACK solver used for larger matrices.
    """

    dense_size_limit: int = 2000
    arpack: ArpackEigenSolver = field(default_factory=ArpackEigenSolver)

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(dense_size_limit=self.dense_size_limit)
        ParameterValidator.require_instances(ArpackEigenSolver, arpack=self.arpack)
        if self.dense_size_limit < 0:
            raise ValueError(f"dense_size_limit must be non-negative, got {self.dense_size_limit}")

    def solve(
        self,
        matrix: SparseMatrix,
        count: int,
        end: SpectrumEnd,
        lower_bound: float | None = None,
    ) -> SpectralDecomposition:
        """
        Compute eigenpairs with the solver suited to the matrix.

        Parameters
        ----------
        matrix : SparseMatrix
            Real symmetric ``(N, N)`` matrix.
        count : int
            Number of eigenpairs, from one to ``N``.
        end : SpectrumEnd
            Which end of the spectrum.
        lower_bound : float | None
            A known lower bound of the spectrum, passed on to ARPACK.

        Returns
        -------
        SpectralDecomposition
            The ``count`` eigenpairs closest to ``end``, ascending.
        """
        size = matrix.shape[0]
        if size <= self.dense_size_limit or count >= size - 1:
            return DenseEigenSolver().solve(matrix, count, end, lower_bound)
        return self.arpack.solve(matrix, count, end, lower_bound)
