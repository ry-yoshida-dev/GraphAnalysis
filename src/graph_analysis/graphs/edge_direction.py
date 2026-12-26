from enum import Enum


class EdgeDirection(Enum):
    """
    Whether the edges of a graph have a direction.

    Attributes
    ----------
    DIRECTED : EdgeDirection
        An edge from ``u`` to ``v`` is traversed only from ``u`` to ``v``. The weight matrix
        may be asymmetric.
    UNDIRECTED : EdgeDirection
        An edge joins ``u`` and ``v`` both ways. The weight matrix is symmetric, and each
        edge is stored at both ``(u, v)`` and ``(v, u)``.
    """

    DIRECTED = "directed"
    UNDIRECTED = "undirected"

    @property
    def is_directed(self) -> bool:
        """
        Whether edges have a direction.

        Returns
        -------
        bool
            ``True`` for ``DIRECTED``.
        """
        return self is EdgeDirection.DIRECTED
