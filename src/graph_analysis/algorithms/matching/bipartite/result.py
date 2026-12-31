from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray


@dataclass(frozen=True)
class BipartiteMatching:
    """
    Pairs of left and right nodes, each node in at most one pair.

    Attributes
    ----------
    left_matches : IndexArray
        Right node matched to each left node, ``-1`` if unmatched, with shape ``(L,)``.
    right_matches : IndexArray
        Left node matched to each right node, ``-1`` if unmatched, with shape ``(R,)``.
    total_weight : float
        Sum of the weights of the matched edges.
    """

    left_matches: IndexArray
    right_matches: IndexArray
    total_weight: float

    @property
    def size(self) -> int:
        """
        Number of pairs.

        Returns
        -------
        int
            Matched left nodes.
        """
        return int(np.count_nonzero(self.left_matches >= 0))

    def pairs(self) -> tuple[IndexArray, IndexArray]:
        """
        List the matched pairs as two aligned arrays.

        Returns
        -------
        tuple[IndexArray, IndexArray]
            Left nodes, ascending, and their right partners.
        """
        lefts = np.flatnonzero(self.left_matches >= 0)
        return lefts, self.left_matches[lefts]
