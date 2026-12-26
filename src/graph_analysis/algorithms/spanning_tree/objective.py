from enum import Enum


class SpanningTreeObjective(Enum):
    """
    Which total edge weight a spanning tree optimizes.

    Attributes
    ----------
    MINIMUM : SpanningTreeObjective
        The lightest tree, such as the cheapest network that connects every site.
    MAXIMUM : SpanningTreeObjective
        The heaviest tree, such as the strongest backbone of a similarity graph.
    """

    MINIMUM = "minimum"
    MAXIMUM = "maximum"
