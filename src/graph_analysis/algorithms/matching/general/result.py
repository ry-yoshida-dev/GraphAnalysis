from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray


@dataclass(frozen=True)
class GeneralMatching:
    """
    Pairs of nodes joined by an edge, each node in at most one pair.

    Attributes
    ----------
    partners : IndexArray
        Node paired with each node, ``-1`` if it is alone, with shape ``(N,)``.
    total_weight : float
        Sum of the weights of the matched edges.
    """

    partners: IndexArray
    total_weight: float

    @property
    def size(self) -> int:
        """
        Number of pairs.

        Returns
        -------
        int
            Half the number of nodes with a partner.
        """
        return int(np.count_nonzero(self.partners >= 0)) // 2

    def pairs(self) -> tuple[IndexArray, IndexArray]:
        """
        List the matched pairs as two aligned arrays.

        Returns
        -------
        tuple[IndexArray, IndexArray]
            The lower node of each pair, ascending, and its partner.
        """
        lows = np.flatnonzero(self.partners > np.arange(self.partners.size))
        return lows, self.partners[lows]
