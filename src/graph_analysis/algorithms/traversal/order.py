from enum import Enum


class TraversalOrder(Enum):
    """
    Order in which a traversal visits the nodes reachable from its start.

    Both visit each reachable node once in ``O(N + M)``.

    Attributes
    ----------
    BREADTH_FIRST : TraversalOrder
        Level by level: every node one edge from the start, then two edges, and so on. The
        predecessors form a tree of fewest-edge paths.
    DEPTH_FIRST : TraversalOrder
        Along each branch as far as it goes before backtracking. The predecessors form a
        depth-first tree, the basis of cycle, bridge and articulation analysis.
    """

    BREADTH_FIRST = "breadth_first"
    DEPTH_FIRST = "depth_first"
