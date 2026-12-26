from __future__ import annotations

from dataclasses import dataclass, field

from .eigen_solver import EigenSolver
from .eigen_solver_method import EigenSolverMethod
from .eigen_solvers import ArpackEigenSolver, DenseEigenSolver, LobpcgEigenSolver


@dataclass(frozen=True)
class EigenSolverParameters:
    """
    Choice of eigen solver and the settings of each.

    Attributes
    ----------
    method : EigenSolverMethod
        Algorithm to use.
    dense_size_limit : int
        Largest matrix ``AUTO`` hands to the dense solver.
    arpack : ArpackEigenSolver
        Settings of the ARPACK solver.
    lobpcg : LobpcgEigenSolver
        Settings of the LOBPCG solver.
    """

    method: EigenSolverMethod = EigenSolverMethod.AUTO
    dense_size_limit: int = 2000
    arpack: ArpackEigenSolver = field(default_factory=ArpackEigenSolver)
    lobpcg: LobpcgEigenSolver = field(default_factory=LobpcgEigenSolver)

    def __post_init__(self) -> None:
        if self.dense_size_limit < 0:
            raise ValueError(f"dense_size_limit must be non-negative, got {self.dense_size_limit}")

    def build_solver(self, size: int, count: int) -> EigenSolver:
        """
        Build the solver for a matrix.

        Parameters
        ----------
        size : int
            Number of rows of the matrix.
        count : int
            Number of eigenpairs wanted.

        Returns
        -------
        EigenSolver
            The chosen solver.
        """
        match self.method:
            case EigenSolverMethod.AUTO:
                if size <= self.dense_size_limit or count >= size - 1:
                    return DenseEigenSolver()
                return self.arpack
            case EigenSolverMethod.DENSE:
                return DenseEigenSolver()
            case EigenSolverMethod.ARPACK:
                return self.arpack
            case EigenSolverMethod.LOBPCG:
                return self.lobpcg
