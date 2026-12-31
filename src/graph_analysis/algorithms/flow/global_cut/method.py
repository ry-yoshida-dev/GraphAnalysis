from enum import Enum


class GlobalCutMethod(Enum):
    """
    Implementation that finds the minimum cut of a whole graph.

    Attributes
    ----------
    STOER_WAGNER : GlobalCutMethod
        Stoer and Wagner's algorithm on a dense matrix, ``O(N^3)``. The default, since it
        needs no optional dependency; meant for up to about a thousand nodes.
    IGRAPH : GlobalCutMethod
        The same algorithm in C on a sparse graph, from python-igraph. Needs the ``igraph``
        extra.
    """

    STOER_WAGNER = "stoer_wagner"
    IGRAPH = "igraph"
