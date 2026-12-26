from enum import Enum


class EigenSolverMethod(Enum):
    """
    Algorithm that computes eigenpairs of a symmetric graph matrix.

    Attributes
    ----------
    AUTO : EigenSolverMethod
        ``DENSE`` for small graphs, or when nearly all eigenpairs are asked for, and
        ``ARPACK`` otherwise. The default.
    DENSE : EigenSolverMethod
        LAPACK on the dense matrix. Exact and robust; ``O(N^3)`` time and ``O(N^2)``
        memory.
    ARPACK : EigenSolverMethod
        Implicitly restarted Lanczos on the sparse matrix, with shift-invert mode for the
        smallest eigenvalues of a Laplacian. The fastest for a few eigenpairs of a large
        sparse graph.
    LOBPCG : EigenSolverMethod
        Block preconditioned conjugate gradient. Needs no factorization, so it fits the
        largest graphs and many eigenpairs at once, but converges more slowly.
    """

    AUTO = "auto"
    DENSE = "dense"
    ARPACK = "arpack"
    LOBPCG = "lobpcg"

    @property
    def is_iterative(self) -> bool:
        """
        Whether the method converges iteratively to a tolerance.

        Returns
        -------
        bool
            ``True`` for ``ARPACK`` and ``LOBPCG``; ``AUTO`` may choose either kind.
        """
        return self in (EigenSolverMethod.ARPACK, EigenSolverMethod.LOBPCG)
