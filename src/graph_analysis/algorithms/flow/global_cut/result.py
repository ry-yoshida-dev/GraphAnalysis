from __future__ import annotations

from dataclasses import dataclass

from array_type import BoolArray

from ....matrix.edges.edge_list import EdgeList


@dataclass(frozen=True)
class GlobalCut:
    """
    The lightest set of edges whose removal splits a graph in two.

    Attributes
    ----------
    value : float
        Sum of the weights of the edges cut, zero for a graph in several components.
    is_first_side : BoolArray
        Which nodes are on the same side as node ``0``, with shape ``(N,)``.
    cut_edges : EdgeList
        Edges between the two sides.
    """

    value: float
    is_first_side: BoolArray
    cut_edges: EdgeList
