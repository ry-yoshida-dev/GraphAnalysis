from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array


@dataclass(frozen=True)
class SpectralDecomposition:
    """
    Some eigenvalues of a matrix and their eigenvectors.

    Attributes
    ----------
    eigenvalues : Float64Array
        Eigenvalues in ascending order, with shape ``(K,)``.
    eigenvectors : Float64Array
        Unit eigenvectors as columns, aligned with :attr:`eigenvalues`, with shape
        ``(N, K)``. Each is signed so that its entry of largest magnitude is positive, which
        makes results reproducible across solvers.
    """

    eigenvalues: Float64Array
    eigenvectors: Float64Array

    def __post_init__(self) -> None:
        if self.eigenvalues.ndim != 1 or self.eigenvectors.ndim != 2:
            raise ValueError("eigenvalues must be one-dimensional and eigenvectors two-dimensional")
        if self.eigenvectors.shape[1] != self.eigenvalues.shape[0]:
            raise ValueError(
                f"eigenvectors must have one column per eigenvalue, got "
                f"{self.eigenvectors.shape[1]} columns for {self.eigenvalues.shape[0]} values"
            )

    @classmethod
    def from_unsorted(
        cls, eigenvalues: Float64Array, eigenvectors: Float64Array
    ) -> SpectralDecomposition:
        """
        Sort eigenpairs ascending and fix the sign of each eigenvector.

        Parameters
        ----------
        eigenvalues : Float64Array
            Eigenvalues in any order, with shape ``(K,)``.
        eigenvectors : Float64Array
            Eigenvectors as columns, with shape ``(N, K)``.

        Returns
        -------
        SpectralDecomposition
            The canonical decomposition.
        """
        order = np.argsort(eigenvalues, kind="stable")
        values = np.asarray(eigenvalues[order], dtype=np.float64)
        vectors = np.asarray(eigenvectors[:, order], dtype=np.float64)
        if vectors.shape[0] > 0 and vectors.shape[1] > 0:
            peaks = vectors[np.argmax(np.abs(vectors), axis=0), np.arange(vectors.shape[1])]
            vectors = vectors * np.where(peaks < 0.0, -1.0, 1.0)
        return cls(eigenvalues=values, eigenvectors=vectors)
