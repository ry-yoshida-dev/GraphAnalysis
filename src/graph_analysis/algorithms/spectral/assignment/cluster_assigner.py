from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from array_type import Float64Array, IndexArray

from ....method_registry import MethodRegistry
from .method import ClusterAssignmentMethod


class ClusterAssigner(ABC):
    """
    Assigns the rows of a spectral embedding to clusters.

    Each concrete subclass names its method in the class statement, which registers it so
    that :class:`ClusterAssignmentConfig` can build it from a config section.

    Attributes
    ----------
    method : ClusterAssignmentMethod
        The method the subclass implements.
    """

    method: ClassVar[ClusterAssignmentMethod]
    implementations: ClassVar[MethodRegistry[ClusterAssignmentMethod, ClusterAssigner]] = (
        MethodRegistry()
    )

    def __init_subclass__(cls, *, method: ClusterAssignmentMethod, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls.method = method
        ClusterAssigner.implementations.register(method, cls)

    @abstractmethod
    def assign(self, embedding: Float64Array, cluster_count: int) -> IndexArray:
        """
        Assign each row to a cluster.

        Parameters
        ----------
        embedding : Float64Array
            One row per node, with shape ``(N, K)``.
        cluster_count : int
            Number of clusters, from one to ``N``.

        Returns
        -------
        IndexArray
            Cluster of each node, from ``0`` to ``cluster_count - 1``, with shape ``(N,)``.
        """
