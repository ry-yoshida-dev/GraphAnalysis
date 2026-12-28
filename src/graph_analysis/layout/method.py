from enum import Enum


class LayoutMethod(Enum):
    """
    How the nodes of a graph are placed in the plane.

    Attributes
    ----------
    STRESS : LayoutMethod
        Distances in the plane match shortest path lengths.
    FORCE_DIRECTED : LayoutMethod
        Edges pull nodes together and all nodes repel one another.
    SPECTRAL : LayoutMethod
        Coordinates are Laplacian eigenvectors.
    CIRCULAR : LayoutMethod
        Nodes on a circle, in index order.
    LAYERED : LayoutMethod
        Nodes in layers that the edges run along.
    BIPARTITE : LayoutMethod
        The two sides of a bipartite graph in two columns.
    """

    STRESS = "stress"
    FORCE_DIRECTED = "force_directed"
    SPECTRAL = "spectral"
    CIRCULAR = "circular"
    LAYERED = "layered"
    BIPARTITE = "bipartite"
