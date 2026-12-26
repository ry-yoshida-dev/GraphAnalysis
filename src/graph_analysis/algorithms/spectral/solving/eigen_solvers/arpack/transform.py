from __future__ import annotations

from enum import Enum


class SpectralTransform(Enum):
    """
    How ARPACK reaches the smallest eigenvalues of a matrix with a known lower bound.

    Attributes
    ----------
    AUTO
        Shift-invert when the estimated fill of the factorization is affordable, plain
        Lanczos otherwise. Meshes, grids and paths factorize cheaply and have small spectral
        gaps, where shift-invert wins by orders of magnitude; random and social graphs
        factorize nearly densely but have large gaps, where plain Lanczos wins.
    NONE
        Plain Lanczos on the matrix: matrix-vector products only.
    SHIFT_INVERT
        Lanczos on ``(A - sigma I)^-1``, with ``sigma`` just below the lower bound: one
        sparse LU factorization, then a few iterations.
    """

    AUTO = "auto"
    NONE = "none"
    SHIFT_INVERT = "shift_invert"
