from enum import Enum


class DegreeDirection(Enum):
    """
    Which edges of a node count toward its degree.

    In an undirected graph all three give the same degree.

    Attributes
    ----------
    OUT : DegreeDirection
        Edges leaving the node: the row sums of the matrix.
    IN : DegreeDirection
        Edges entering the node: the column sums of the matrix.
    TOTAL : DegreeDirection
        Both. In a directed graph this is the in-degree plus the out-degree; in an undirected
        graph it equals the out-degree, so that no edge counts twice.
    """

    OUT = "out"
    IN = "in"
    TOTAL = "total"
