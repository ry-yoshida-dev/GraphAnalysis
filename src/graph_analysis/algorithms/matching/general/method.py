from enum import Enum


class GeneralMatchingMethod(Enum):
    """
    Algorithm that finds an optimal matching of any graph.

    Attributes
    ----------
    INTEGER_PROGRAM : GeneralMatchingMethod
        Integer program solved by HiGHS. The default, since it needs no optional dependency.
    BLOSSOM : GeneralMatchingMethod
        Edmonds' blossom algorithm, ``O(N^3)``, from NetworkX in pure Python. Needs the
        ``networkx`` extra.
    """

    INTEGER_PROGRAM = "integer_program"
    BLOSSOM = "blossom"
