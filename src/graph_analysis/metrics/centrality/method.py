from enum import Enum


class CentralityMethod(Enum):
    """
    Centrality measure.

    Attributes
    ----------
    DEGREE : CentralityMethod
        Edge counts or strengths.
    PAGE_RANK : CentralityMethod
        Stationary distribution of a random walk that restarts.
    EIGENVECTOR : CentralityMethod
        The Perron eigenvector of the weight matrix.
    KATZ : CentralityMethod
        Attenuated walks of every length.
    CLOSENESS : CentralityMethod
        Classic or harmonic closeness from shortest path distances.
    BETWEENNESS : CentralityMethod
        Share of shortest paths through a node.
    """

    DEGREE = "degree"
    PAGE_RANK = "page_rank"
    EIGENVECTOR = "eigenvector"
    KATZ = "katz"
    CLOSENESS = "closeness"
    BETWEENNESS = "betweenness"
