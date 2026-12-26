from enum import Enum


class DistanceDirection(Enum):
    """
    Which distances of a directed graph a distance-based centrality measures.

    In an undirected graph both are the same.

    Attributes
    ----------
    INCOMING : DistanceDirection
        Distances from the other nodes to the node: how easily the node is reached. The
        convention of NetworkX.
    OUTGOING : DistanceDirection
        Distances from the node to the others: how easily the node reaches them.
    """

    INCOMING = "incoming"
    OUTGOING = "outgoing"
