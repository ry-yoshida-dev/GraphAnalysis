from enum import Enum


class LaplacianNormalization(Enum):
    """
    Scaling applied to the graph Laplacian ``L = D - W``.

    ``D`` is the diagonal degree matrix and ``W`` the weight matrix. A node without edges
    has degree zero; the normalized forms give it a zero row and column instead of dividing
    by zero.

    Attributes
    ----------
    UNNORMALIZED : LaplacianNormalization
        ``L = D - W``. Its eigenvalues are in ``[0, 2 max(D)]``, and the number of zero
        eigenvalues of an undirected graph is its number of connected components.
    SYMMETRIC : LaplacianNormalization
        ``D^(-1/2) L D^(-1/2) = I - D^(-1/2) W D^(-1/2)``. Symmetric for undirected graphs,
        with eigenvalues in ``[0, 2]``; the usual choice for spectral clustering
        (Ng, Jordan and Weiss).
    RANDOM_WALK : LaplacianNormalization
        ``D^(-1) L = I - D^(-1) W``, the identity minus the random walk transition matrix.
        Not symmetric, but similar to ``SYMMETRIC`` and so with the same eigenvalues
        (Shi and Malik).
    """

    UNNORMALIZED = "unnormalized"
    SYMMETRIC = "symmetric"
    RANDOM_WALK = "random_walk"
