from enum import Enum


class BipartiteMatchingObjective(Enum):
    """
    What a bipartite matching optimizes.

    Attributes
    ----------
    MAXIMUM_CARDINALITY : BipartiteMatchingObjective
        As many pairs as possible, ignoring weights. Hopcroft-Karp, ``O(M sqrt(N))``.
    MINIMUM_WEIGHT_FULL : BipartiteMatchingObjective
        Every node of the smaller side matched, at the least total weight: the sparse
        linear assignment problem, solved by LAPJVsp. Fails when no such matching exists.
    MAXIMUM_WEIGHT_FULL : BipartiteMatchingObjective
        Every node of the smaller side matched, at the greatest total weight.
    MAXIMUM_WEIGHT : BipartiteMatchingObjective
        The greatest total weight over all matchings, full or not: pairs that would lower
        the total, such as negative edges, are left out. Solved exactly as a full matching
        on a graph extended with a zero-weight option to stay unmatched for every node.
    """

    MAXIMUM_CARDINALITY = "maximum_cardinality"
    MINIMUM_WEIGHT_FULL = "minimum_weight_full"
    MAXIMUM_WEIGHT_FULL = "maximum_weight_full"
    MAXIMUM_WEIGHT = "maximum_weight"
