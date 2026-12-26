from enum import Enum


class BetweennessBackend(Enum):
    """
    Library that runs Brandes' betweenness algorithm, ``O(N M + N^2 log N)``.

    Both are exact and give the same scores.

    Attributes
    ----------
    IGRAPH : BetweennessBackend
        python-igraph, in C. The default, and one to two orders of magnitude faster.
        Supports a path length cutoff.
    NETWORKX : BetweennessBackend
        NetworkX, in pure Python. Supports sampling of the source nodes, which estimates
        betweenness on graphs too large for the exact computation.
    """

    IGRAPH = "igraph"
    NETWORKX = "networkx"
