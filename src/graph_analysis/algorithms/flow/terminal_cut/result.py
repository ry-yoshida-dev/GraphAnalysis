from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, IndexArray


@dataclass(frozen=True)
class TerminalCut:
    """
    A minimum cut between the two terminals of a graph with terminal capacities.

    Attributes
    ----------
    value : float
        Capacity of the cut, the sum of the source capacities of the sink side, the
        sink capacities of the source side and the edges from the source side to the
        sink side; exact up to the scaling of the capacities to integers.
    is_source_side : BoolArray
        Nodes on the source side: those the source still reaches through edges with
        spare capacity. Shape ``(N,)``.
    """

    value: float
    is_source_side: BoolArray

    @property
    def is_sink_side(self) -> BoolArray:
        """
        Nodes on the sink side of the cut.

        Returns
        -------
        BoolArray
            Complement of :attr:`is_source_side`.
        """
        return ~self.is_source_side

    @property
    def source_side_nodes(self) -> IndexArray:
        """
        Nodes on the source side of the cut.

        Returns
        -------
        IndexArray
            Node indices, ascending.
        """
        return np.flatnonzero(self.is_source_side)
