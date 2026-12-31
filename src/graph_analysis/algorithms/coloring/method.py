from enum import Enum


class NodeColoringMethod(Enum):
    """
    Algorithm that colors the nodes of a graph.

    Attributes
    ----------
    SATURATION : NodeColoringMethod
        Brelaz' DSATUR: colors next the node whose neighbors have the most different colors,
        ``O((N + M) log N)``. Few colors on most graphs, and the fewest on bipartite ones. The
        default.
    LARGEST_FIRST : NodeColoringMethod
        Colors the nodes by decreasing degree, after Welsh and Powell. Faster, and usually a
        few colors more.
    INTEGER_PROGRAM : NodeColoringMethod
        Integer program solved by HiGHS, which proves that no fewer colors do. Meant for up to
        about a hundred nodes.
    """

    SATURATION = "saturation"
    LARGEST_FIRST = "largest_first"
    INTEGER_PROGRAM = "integer_program"
