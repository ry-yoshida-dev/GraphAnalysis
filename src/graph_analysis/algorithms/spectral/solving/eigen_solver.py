from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from ....matrices.type_alias import SparseMatrix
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
