from enum import Enum


class ClusterAssignmentMethod(Enum):
    """
    How the rows of a spectral embedding are turned into cluster labels.

    Attributes
    ----------
    KMEANS : ClusterAssignmentMethod
        k-means with k-means++ seeding and several restarts (Ng, Jordan and Weiss). The
        default; works well when the clusters are well separated.
    DISCRETIZATION : ClusterAssignmentMethod
        Rotates the embedding to the nearest partition matrix by alternating SVDs (Yu and
        Shi). Deterministic given its seed, less sensitive to initialization than k-means,
        and often closer to the normalized cut optimum.
    """

    KMEANS = "kmeans"
    DISCRETIZATION = "discretization"
