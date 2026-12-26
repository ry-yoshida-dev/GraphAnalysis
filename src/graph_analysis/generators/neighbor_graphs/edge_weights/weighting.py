from enum import Enum


class EdgeWeighting(Enum):
    """
    How the distance between two points becomes the weight of their edge.

    Attributes
    ----------
    DISTANCE : EdgeWeighting
        The distance itself, for shortest paths and spanning trees. Coinciding points give
        edges of weight zero, which are still edges.
    UNIT : EdgeWeighting
        One for every edge.
    GAUSSIAN : EdgeWeighting
        The similarity ``exp(-d^2 / (2 bandwidth^2))``, for spectral methods, community
        detection and centrality, where heavier edges mean closer points.
    """

    DISTANCE = "distance"
    UNIT = "unit"
    GAUSSIAN = "gaussian"
