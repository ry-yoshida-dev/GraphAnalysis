from enum import Enum


class LinearSystemMethod(Enum):
    """
    How the fixed point ``x = c M x + b`` of a walk-based centrality is solved.

    PageRank and Katz centrality are both such fixed points, with ``M`` a sparse matrix and
    ``c`` small enough that ``c M`` has spectral radius below one.

    Attributes
    ----------
    DIRECT : LinearSystemMethod
        Sparse LU factorization of ``I - c M`` with SuperLU. Exact to rounding, with no
        tolerance to tune, but the factors of a random graph fill in nearly densely: about
        1 GB for 20,000 nodes and 100,000 edges. Suited to small or mesh-like graphs.
    GMRES : LinearSystemMethod
        Restarted GMRES, a Krylov method using sparse products only; the default. Converges
        in far fewer products than power iteration when ``c`` is close to the limit, such
        as PageRank with a damping factor near one. It can stall on strongly non-normal
        matrices whose eigenvalues ring the origin, such as a long directed cycle with
        uneven weights at an attenuation near ``1 / rho(M)``; power iteration, whose
        progress per step is guaranteed, or the direct method then succeeds.
    POWER_ITERATION : LinearSystemMethod
        Repeats ``x <- c M x + b``. Each step is one sparse product and the error shrinks
        by the factor ``c rho(M)`` per step: the classic choice for web-scale graphs.
    """

    DIRECT = "direct"
    GMRES = "gmres"
    POWER_ITERATION = "power_iteration"
