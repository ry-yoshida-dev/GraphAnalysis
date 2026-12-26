from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray


@dataclass(frozen=True)
class Components:
    """
    A partition of the nodes into components.

    Attributes
    ----------
    labels : IndexArray
        Component of each node, from ``0`` to ``count - 1``, with shape ``(N,)``.
    count : int
        Number of components.
    """

    labels: IndexArray
    count: int

    def __post_init__(self) -> None:
        if self.labels.ndim != 1:
            raise ValueError(f"labels must be one-dimensional, got {self.labels.ndim}")
        if self.labels.size > 0 and (self.labels.min() < 0 or self.labels.max() >= self.count):
            raise ValueError(f"labels must lie in [0, {self.count})")

    @property
    def sizes(self) -> IndexArray:
        """
        Number of nodes in each component.

        Returns
        -------
        IndexArray
            Sizes with shape ``(count,)``.
        """
        return np.bincount(self.labels, minlength=self.count).astype(np.intp)

    @property
    def is_connected(self) -> bool:
        """
        Whether all nodes form one component.

        Returns
        -------
        bool
            ``True`` for exactly one component.
        """
        return self.count == 1

    def members(self, label: int) -> IndexArray:
        """
        Nodes of one component.

        Parameters
        ----------
        label : int
            Component index.

        Returns
        -------
        IndexArray
            Nodes of the component, ascending.

        Raises
        ------
        ValueError
            If ``label`` is out of range.
        """
        if not 0 <= label < self.count:
            raise ValueError(f"label must lie in [0, {self.count}), got {label}")
        return np.flatnonzero(self.labels == label)

    def largest(self) -> IndexArray:
        """
        Nodes of the component with the most nodes.

        Returns
        -------
        IndexArray
            Nodes of the largest component, ascending; the lowest label wins a tie. Empty
            for a graph without nodes.
        """
        if self.count == 0:
            return np.empty(0, dtype=np.intp)
        return self.members(int(np.argmax(self.sizes)))
