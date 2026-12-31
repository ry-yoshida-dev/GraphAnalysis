from enum import Enum


class GeneralMatchingObjective(Enum):
    """
    What a matching of any graph optimizes.

    Attributes
    ----------
    MAXIMUM_CARDINALITY : GeneralMatchingObjective
        As many pairs as possible, whatever their weights.
    MAXIMUM_WEIGHT : GeneralMatchingObjective
        The greatest total weight; nodes may stay without a partner.
    MINIMUM_WEIGHT_PERFECT : GeneralMatchingObjective
        A partner for every node at the least total weight.
    MAXIMUM_WEIGHT_PERFECT : GeneralMatchingObjective
        A partner for every node at the greatest total weight.
    """

    MAXIMUM_CARDINALITY = "maximum_cardinality"
    MAXIMUM_WEIGHT = "maximum_weight"
    MINIMUM_WEIGHT_PERFECT = "minimum_weight_perfect"
    MAXIMUM_WEIGHT_PERFECT = "maximum_weight_perfect"

    @property
    def is_perfect(self) -> bool:
        """
        Whether every node must have a partner.

        Returns
        -------
        bool
            ``True`` for the perfect objectives.
        """
        return self in (
            GeneralMatchingObjective.MINIMUM_WEIGHT_PERFECT,
            GeneralMatchingObjective.MAXIMUM_WEIGHT_PERFECT,
        )
