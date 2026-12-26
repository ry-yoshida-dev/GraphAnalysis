from __future__ import annotations

from dataclasses import dataclass

from scipy.linalg import eigh

from .....matrices.type_alias import SparseMatrix
from ...decomposition import SpectralDecomposition
from ...spectrum_end import SpectrumEnd
from ..count_validation import validated_count
from ..eigen_solver import EigenSolver
from ..method import EigenSolverMethod


@dataclass(frozen=True)
class DenseEigenSolver(EigenSolver, method=EigenSolverMethod.DENSE):
    """
    Exact eigenpairs from LAPACK on the dense matrix.

    ``O(N^2)`` memory and ``O(N^3)`` time, independent of the number of eigenpairs asked for:
    the most accurate and robust choice up to a few thousand nodes.
    """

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
            Unused: LAPACK needs no bound.

        Returns
        -------
        SpectralDecomposition
            The ``count`` eigenpairs closest to ``end``, ascending.

        Raises
        ------
        ValueError
            If ``count`` is out of range.
        """
        size = validated_count(matrix, count, count)
        match end:
            case SpectrumEnd.SMALLEST:
                subset = (0, count - 1)
            case SpectrumEnd.LARGEST:
                subset = (size - count, size - 1)
        values, vectors = eigh(matrix.toarray(), subset_by_index=subset)
        return SpectralDecomposition.from_unsorted(values, vectors)
