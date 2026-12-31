from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Int64Array


@dataclass(frozen=True)
class NodePairs:
    """
    The pairs of distinct nodes of one set, numbered in row-major order.

    Attributes
    ----------
    node_count : int
        Number of nodes, at most ``MAXIMUM_NODE_COUNT`` of the graph models.
    is_directed : bool
        Whether the ordered pairs ``i -> j`` and ``j -> i`` are separate; otherwise each
        unordered pair is one, given as ``i < j``.
    """

    node_count: int
    is_directed: bool

    @property
    def count(self) -> int:
        """
        Number of pairs.

        Returns
        -------
        int
            ``N (N - 1)`` ordered or half as many unordered pairs.
        """
        ordered_count = self.node_count * (self.node_count - 1)
        return ordered_count if self.is_directed else ordered_count // 2

    def locate(self, indices: Int64Array) -> tuple[Int64Array, Int64Array]:
        """
        Get pairs by their numbers.

        Parameters
        ----------
        indices : Int64Array
            Pair numbers in ``[0, count)``.

        Returns
        -------
        tuple[Int64Array, Int64Array]
            Rows ``i`` and columns ``j``, with ``i != j``, and ``i < j`` for unordered pairs.
        """
        if self.is_directed:
            return self._locate_ordered(indices)
        return self._locate_unordered(indices)

    def _locate_ordered(self, indices: Int64Array) -> tuple[Int64Array, Int64Array]:
        rows, remainders = np.divmod(indices, max(self.node_count - 1, 1))
        return rows, remainders + (remainders >= rows).astype(np.int64)

    def _locate_unordered(self, indices: Int64Array) -> tuple[Int64Array, Int64Array]:
        width = 2 * self.node_count - 1
        estimate = np.floor((width - np.sqrt(np.maximum(width**2 - 8.0 * indices, 0.0))) / 2.0)
        rows = np.clip(estimate.astype(np.int64), 0, max(self.node_count - 2, 0))
        # The square root loses precision near the end of large ranges; step each row until its
        # range, which starts at i (2 N - i - 1) / 2, holds the index.
        while True:
            is_low = self._row_offset(rows + 1) <= indices
            is_high = self._row_offset(rows) > indices
            if not (np.any(is_low) or np.any(is_high)):
                break
            rows += is_low.astype(np.int64) - is_high.astype(np.int64)
        columns = indices - self._row_offset(rows) + rows + 1
        return rows, columns

    def _row_offset(self, rows: Int64Array) -> Int64Array:
        return rows * (2 * self.node_count - rows - 1) // 2
