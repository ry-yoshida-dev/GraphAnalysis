from enum import Enum


class CommunityDetectionMethod(Enum):
    """
    Algorithm that finds communities.

    Attributes
    ----------
    LEIDEN : CommunityDetectionMethod
        Leiden (Traag, Waltman and van Eck), from python-igraph in C. The default: it
        refines Louvain's moves so that every community is connected, which Louvain does not
        guarantee, and is fast enough for millions of edges.
    LOUVAIN : CommunityDetectionMethod
        Louvain (Blondel et al.), from NetworkX in pure Python. Greedy modularity moves and
        aggregation; slower, kept for comparison with work that used it.
    """

    LEIDEN = "leiden"
    LOUVAIN = "louvain"
