from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Float64Array, IndexArray


class ClusterAssigner(ABC):
    """Assigns the rows of a spectral embedding to clusters."""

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
