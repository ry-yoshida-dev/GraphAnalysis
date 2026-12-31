from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from ...matrix.matrices.adjacency import AdjacencyMatrix
from ..node_partition import NodePartition
from .fewest_colors import fewest_colors
from .greedy import largest_first_colors, saturation_colors
from .method import NodeColoringMethod


@dataclass(frozen=True)
class NodeColorer:
    """
    Splits nodes into as few groups as possible with no edge inside any: a graph coloring.

    Such as time slots for tasks that conflict, or channels for transmitters that interfere.

    Attributes
    ----------
    method : NodeColoringMethod
        Algorithm to use, a fast heuristic or an exact one.
    time_limit_seconds : float | None
        Time after which ``NodeColoringMethod.INTEGER_PROGRAM`` gives up, positive. ``None``
        sets no limit.
    """

    method: NodeColoringMethod = NodeColoringMethod.SATURATION
    time_limit_seconds: float | None = None

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(NodeColoringMethod, method=self.method)
        if self.time_limit_seconds is not None:
            ParameterValidator.require_finite_numbers(time_limit_seconds=self.time_limit_seconds)
            if not self.time_limit_seconds > 0.0:
                raise ValueError(
                    f"time_limit_seconds must be positive, got {self.time_limit_seconds}"
                )

    def color(self, adjacency: AdjacencyMatrix) -> NodePartition:
        """
        Color the nodes.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Undirected graph, whose weights do not matter.

        Returns
        -------
        NodePartition
            One group per color, numbered in the order their first node appears.

        Raises
        ------
        ValueError
            If the graph is directed or has a self-loop, whose node could have no color.
        TimeoutError
            If the time limit passed.
        """
        if not adjacency.is_symmetric:
            raise ValueError("colorings are defined here for undirected graphs; call symmetrized()")
        if adjacency.self_loop_count > 0:
            raise ValueError("a node with an edge to itself has no color; drop the self-loops")
        match self.method:
            case NodeColoringMethod.SATURATION:
                colors = saturation_colors(adjacency)
            case NodeColoringMethod.LARGEST_FIRST:
                colors = largest_first_colors(adjacency)
            case NodeColoringMethod.INTEGER_PROGRAM:
                colors = fewest_colors(adjacency, self.time_limit_seconds)
        return NodePartition.from_labels(colors)
