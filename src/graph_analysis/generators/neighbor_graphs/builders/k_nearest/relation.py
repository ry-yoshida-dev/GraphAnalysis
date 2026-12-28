from __future__ import annotations

from enum import Enum

from .....matrix.edges.direction import EdgeDirection


class NeighborRelation(Enum):
    """
    Which nearest-neighbor relations become edges.

    Attributes
    ----------
    DIRECTED : NeighborRelation
        An edge from each point to each of its neighbors, in a directed graph.
    UNION : NeighborRelation
        An undirected edge where either point is a neighbor of the other: every point keeps
        at least its own neighbors.
    MUTUAL : NeighborRelation
        An undirected edge only where both points are neighbors of each other: drops links
        into dense regions from outliers, at the price of possibly isolated points.
    """

    DIRECTED = "directed"
    UNION = "union"
    MUTUAL = "mutual"

    @property
    def direction(self) -> EdgeDirection:
        """
        Direction of the graph the relation builds.

        Returns
        -------
        EdgeDirection
            Directed for ``DIRECTED``, undirected otherwise.
        """
        match self:
            case NeighborRelation.DIRECTED:
                return EdgeDirection.DIRECTED
            case NeighborRelation.UNION | NeighborRelation.MUTUAL:
                return EdgeDirection.UNDIRECTED

    @property
    def is_mutual(self) -> bool:
        """
        Whether both points must be neighbors of each other.

        Returns
        -------
        bool
            ``True`` for ``MUTUAL``.
        """
        return self is NeighborRelation.MUTUAL
