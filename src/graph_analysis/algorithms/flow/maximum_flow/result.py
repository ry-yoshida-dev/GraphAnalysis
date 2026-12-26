from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, IndexArray

from ....graphs.edges.edge_list import EdgeList
from ....matrices.type_alias import SparseMatrix


@dataclass(frozen=True)
class MaximumFlow:
    """
    A maximum flow from a source to a sink, with a minimum cut that certifies it.

    Attributes
    ----------
    value : int
        Total flow from source to sink, equal to the capacity of the minimum cut.
    flow_matrix : SparseMatrix
        Flow on each edge, with shape ``(N, N)``. Entry ``(u, v)`` is the flow from ``u`` to
        ``v``; only positive flows are stored.
    is_source_side : BoolArray
        Nodes on the source side of a minimum cut: those the source still reaches through
        edges with spare capacity. Shape ``(N,)``.
    cut_edges : EdgeList
        Edges from the source side to the sink side, each saturated. Their capacities add up
        to :attr:`value`.
    """

    value: int
    flow_matrix: SparseMatrix
    is_source_side: BoolArray
    cut_edges: EdgeList

    @property
    def is_sink_side(self) -> BoolArray:
        """
        Nodes on the sink side of the minimum cut.

        Returns
        -------
        BoolArray
            Complement of :attr:`is_source_side`.
        """
        return ~self.is_source_side

    @property
    def source_side_nodes(self) -> IndexArray:
        """
        Nodes on the source side of the minimum cut.

        Returns
        -------
        IndexArray
            Node indices, ascending.
        """
        return np.flatnonzero(self.is_source_side)
