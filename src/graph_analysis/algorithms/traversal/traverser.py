from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from parameter_validator import ParameterValidator
from scipy.sparse import csgraph

from ...matrix.matrices.adjacency import AdjacencyMatrix
from ...node_selection import selected_nodes
from .order import TraversalOrder
from .result import Traversal


@dataclass(frozen=True)
class GraphTraverser:
    """
    Visits every node reachable from a start node along the edges.

    Attributes
    ----------
    order : TraversalOrder
        Breadth-first or depth-first.
    """

    order: TraversalOrder = TraversalOrder.BREADTH_FIRST

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(TraversalOrder, order=self.order)

    def traverse(self, adjacency: AdjacencyMatrix, start: int) -> Traversal:
        """
        Traverse the graph from a start node.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to traverse. Directed edges are followed forward only.
        start : int
            Node to start from.

        Returns
        -------
        Traversal
            Visiting order and traversal tree.

        Raises
        ------
        ValueError
            If ``start`` is out of range.
        """
        start_node = int(selected_nodes(start, adjacency.node_count)[0])
        match self.order:
            case TraversalOrder.BREADTH_FIRST:
                order, predecessors = csgraph.breadth_first_order(
                    adjacency.sparse, start_node, directed=True
                )
            case TraversalOrder.DEPTH_FIRST:
                order, predecessors = csgraph.depth_first_order(
                    adjacency.sparse, start_node, directed=True
                )
        return Traversal(
            start=start_node,
            order=order.astype(np.intp),
            predecessors=predecessors.astype(np.intp),
        )
