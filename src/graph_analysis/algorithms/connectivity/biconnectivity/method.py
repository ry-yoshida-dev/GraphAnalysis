from enum import Enum


class BiconnectivityMethod(Enum):
    """
    Implementation that finds bridges and articulation points.

    Attributes
    ----------
    HOPCROFT_TARJAN : BiconnectivityMethod
        Hopcroft and Tarjan's depth-first search in Python, ``O(N + M)``, about a second per
        million stored entries. The default, since it needs no optional dependency.
    IGRAPH : BiconnectivityMethod
        The same search in C, from python-igraph. Converting the graph costs about as much
        as the search, so it is only somewhat faster, about a quarter less time on a million
        edges. Needs the ``igraph`` extra.
    """

    HOPCROFT_TARJAN = "hopcroft_tarjan"
    IGRAPH = "igraph"
