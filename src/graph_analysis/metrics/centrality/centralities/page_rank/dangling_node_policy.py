from enum import Enum


class DanglingNodePolicy(Enum):
    """
    Where a random surfer goes from a node without out-edges.

    Attributes
    ----------
    PERSONALIZATION : DanglingNodePolicy
        Jump as when teleporting, following the personalization vector. The convention of
        NetworkX and of the original PageRank paper; the default.
    UNIFORM : DanglingNodePolicy
        Jump to any node with equal probability, whatever the personalization.
    SELF_LOOP : DanglingNodePolicy
        Stay at the node, as if it had an edge to itself. Dangling nodes then keep the
        rank flowing into them.
    """

    PERSONALIZATION = "personalization"
    UNIFORM = "uniform"
    SELF_LOOP = "self_loop"
