from enum import Enum


class ClosenessVariant(Enum):
    """
    How the distances from a node to the others combine into its closeness.

    ``r`` is the number of nodes the node reaches, itself included, and ``N`` the number of
    nodes.

    Attributes
    ----------
    CLASSIC : ClosenessVariant
        ``(r - 1) / sum of distances``, the inverse mean distance to the reached nodes.
        With Wasserman-Faust scaling it is further multiplied by ``(r - 1) / (N - 1)`` so
        that nodes reaching few others are not favored; the NetworkX convention.
    HARMONIC : ClosenessVariant
        ``sum of 1 / distance / (N - 1)``, which counts unreachable nodes as zero
        (Marchiori and Latora). Well defined on disconnected graphs without any correction.
    """

    CLASSIC = "classic"
    HARMONIC = "harmonic"
