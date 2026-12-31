from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from ....matrix.type_alias import SparseMatrix
from ....method_registry import MethodRegistry
from ..decomposition import SpectralDecomposition
from ..spectrum_end import SpectrumEnd
from .method import EigenSolverMethod


class EigenSolver(ABC):
    """
    Computes eigenpairs at one end of the spectrum of a real symmetric matrix.

    Each concrete subclass names its method in the class statement, which registers it so
    that :class:`EigenSolverConfig` can build it from a config section.

    Attributes
    ----------
    method : EigenSolverMethod
        The method the solver implements.
    """

    method: ClassVar[EigenSolverMethod]
    implementations: ClassVar[MethodRegistry[EigenSolverMethod, EigenSolver]] = MethodRegistry()

    def __init_subclass__(cls, *, method: EigenSolverMethod, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls.method = method
        EigenSolver.implementations.register(method, cls)

    @abstractmethod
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
            Number of eigenpairs, from one to ``N``.
        end : SpectrumEnd
            Which end of the spectrum.
        lower_bound : float | None
            A known lower bound of the spectrum, such as zero for a Laplacian. Solvers may
            use it to accelerate the search for the smallest eigenvalues. ``None`` when no
            bound is known.

        Returns
        -------
        SpectralDecomposition
            The ``count`` eigenpairs closest to ``end``, ascending.
        """

    @staticmethod
    def _validate_count(matrix: SparseMatrix, count: int, maximum_count: int) -> int:
        """
        Check a matrix is square and an eigenpair count is in range.

        Parameters
        ----------
        matrix : SparseMatrix
            Matrix to decompose.
        count : int
            Number of eigenpairs asked for.
        maximum_count : int
            Largest count the solver handles for this matrix, or ``count`` for no limit beyond
            the matrix size.

        Returns
        -------
        int
            Size of the matrix.

        Raises
        ------
        ValueError
            If the matrix is not square or the count is out of range.
        """
        rows, columns = matrix.shape
        if rows != columns:
            raise ValueError(f"matrix must be square, got shape {matrix.shape}")
        upper = min(rows, maximum_count)
        if not 1 <= count <= upper:
            raise ValueError(f"count must lie in [1, {upper}] for this solver, got {count}")
        return rows
