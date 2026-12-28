from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class NodePartition:
    """
    A partition of the nodes into disjoint groups, such as components or communities.

    Attributes
    ----------
    labels : IndexArray
        Group of each node, from ``0`` to ``count - 1``, with shape ``(N,)``.
    count : int
        Number of groups.
    """

    labels: IndexArray
    count: int

    def __post_init__(self) -> None:
        if self.labels.ndim != 1:
            raise ValueError(f"labels must be one-dimensional, got {self.labels.ndim}")
        if self.labels.size > 0 and (self.labels.min() < 0 or self.labels.max() >= self.count):
            raise ValueError(f"labels must lie in [0, {self.count})")

    @classmethod
    def from_labels(cls, labels: ArrayLike) -> NodePartition:
        """
        Build a partition from arbitrary integer group labels.

        Parameters
        ----------
        labels : ArrayLike
            Group label of each node, with shape ``(N,)``. Nodes with equal labels form a
            group.

        Returns
        -------
        NodePartition
            The partition, with groups numbered in the order their first node appears.

        Raises
        ------
        ValueError
            If ``labels`` is not one-dimensional.
        """
        label_array = np.asarray(labels)
        if label_array.ndim != 1:
            raise ValueError(f"labels must be one-dimensional, got {label_array.ndim}")
        distinct, first_nodes, inverse = np.unique(
            label_array, return_index=True, return_inverse=True
        )
        rank = np.empty(distinct.size, dtype=np.intp)
        rank[np.argsort(first_nodes, kind="stable")] = np.arange(distinct.size)
        return cls(rank[inverse].astype(np.intp), int(distinct.size))

    @property
    def sizes(self) -> IndexArray:
        """
        Number of nodes in each group.

        Returns
        -------
        IndexArray
            Sizes with shape ``(count,)``.
        """
        return np.bincount(self.labels, minlength=self.count).astype(np.intp)

    @property
    def is_connected(self) -> bool:
        """
        Whether all nodes form one group.

        Returns
        -------
        bool
            ``True`` for exactly one group.
        """
        return self.count == 1

    def members(self, label: int) -> IndexArray:
        """
        Nodes of one group.

        Parameters
        ----------
        label : int
            Group index.

        Returns
        -------
        IndexArray
            Nodes of the group, ascending.

        Raises
        ------
        ValueError
            If ``label`` is out of range.
        """
        if not 0 <= label < self.count:
            raise ValueError(f"label must lie in [0, {self.count}), got {label}")
        return np.flatnonzero(self.labels == label)

    def all_members(self) -> list[IndexArray]:
        """
        Nodes of every group, from one sort of the labels.

        Returns
        -------
        list[IndexArray]
            Nodes of each group, in group order, each ascending.
        """
        order = np.argsort(self.labels, kind="stable").astype(np.intp)
        return list(np.split(order, np.cumsum(self.sizes)[:-1]))

    def check_covers(self, node_count: int) -> None:
        """
        Check that the partition labels exactly the nodes of a graph.

        Parameters
        ----------
        node_count : int
            Number of nodes of the graph.

        Raises
        ------
        ValueError
            If the partition labels a different number of nodes.
        """
        if self.labels.shape != (node_count,):
            raise ValueError(
                f"the partition must label all {node_count} nodes, got {self.labels.shape[0]}"
            )

    def largest(self) -> IndexArray:
        """
        Nodes of the group with the most nodes.

        Returns
        -------
        IndexArray
            Nodes of the largest group, ascending; the lowest label wins a tie. Empty
            for a graph without nodes.
        """
        if self.count == 0:
            return np.empty(0, dtype=np.intp)
        return self.members(int(np.argmax(self.sizes)))
