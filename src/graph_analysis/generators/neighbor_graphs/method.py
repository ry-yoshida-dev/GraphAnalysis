from enum import Enum


class NeighborGraphMethod(Enum):
    """
    Rule that links nearby points.

    Attributes
    ----------
    K_NEAREST : NeighborGraphMethod
        Each point to its k nearest points.
    RADIUS : NeighborGraphMethod
        Every pair of points within a radius.
    """

    K_NEAREST = "k_nearest"
    RADIUS = "radius"
