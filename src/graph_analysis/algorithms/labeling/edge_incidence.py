from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, IndexArray


@dataclass(frozen=True, eq=False)
class EdgeIncidence:
    """
    The edges at every node, as compressed rows, with scratch arrays over the nodes.

    Alpha-expansion uses it to build each move from the edges at the move's
    variable nodes alone and to update the energy from the edges at the switched
    nodes, so a move costs in proportion to its nodes, not to the graph.

    Attributes
    ----------
    edges : IndexArray
        Edge positions grouped by node; an edge appears at both of its ends.
    offsets : IndexArray
        Where the edges of every node start, with shape ``(N + 1,)``.
    index : IndexArray
        Scratch: position of every node among a move's variables, -1 elsewhere.
    marks : BoolArray
        Scratch: nodes marked for an energy change.
    """

    edges: IndexArray
    offsets: IndexArray
    index: IndexArray
    marks: BoolArray

    @classmethod
    def from_edges(cls, first: IndexArray, second: IndexArray, node_count: int) -> EdgeIncidence:
        """Return the incidence of edges between first and second ends."""
        ends = np.concatenate([first, second])
        positions = np.tile(np.arange(len(first), dtype=np.intp), 2)
        order = np.argsort(ends, kind="stable")
        offsets = np.searchsorted(ends[order], np.arange(node_count + 1)).astype(np.intp)
        return cls(
            positions[order],
            offsets,
            np.full(node_count, -1, dtype=np.intp),
            np.zeros(node_count, dtype=np.bool_),
        )

    def edges_of(self, nodes: IndexArray) -> IndexArray:
        """Return the distinct edges at any of the nodes, in increasing order."""
        starts = self.offsets[nodes]
        lengths = self.offsets[nodes + 1] - starts
        total = int(np.sum(lengths))
        if total == 0:
            return np.zeros(0, dtype=np.intp)
        shifts = np.repeat(starts - (np.cumsum(lengths) - lengths), lengths)
        return np.unique(self.edges[np.arange(total, dtype=np.intp) + shifts])
