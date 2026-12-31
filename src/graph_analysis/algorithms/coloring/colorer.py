from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from array_type import IndexArray
from parameter_validator import ParameterValidator
from scipy.optimize import LinearConstraint
from scipy.sparse import csr_array, eye_array, hstack, kron

from ...matrix.matrices.adjacency import AdjacencyMatrix
from ..clique import MaximumCliqueFinder
from ..clique.edge_cover import CliqueEdgeCover
from ..mathematical_program import BinaryProgram
from ..node_partition import NodePartition
from .greedy import GreedyColoring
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
                colors = GreedyColoring.from_adjacency(adjacency).by_saturation()
            case NodeColoringMethod.LARGEST_FIRST:
                colors = GreedyColoring.from_adjacency(adjacency).largest_first()
            case NodeColoringMethod.INTEGER_PROGRAM:
                colors = self._fewest_colors(adjacency)
        return NodePartition.from_labels(colors)

    def _fewest_colors(self, adjacency: AdjacencyMatrix) -> IndexArray:
        # A clique needs a color for each of its nodes. From that number on, an integer program asks
        # whether so many colors are enough, until they are or the greedy coloring needs no more.
        started = time.monotonic()
        colors = GreedyColoring.from_adjacency(adjacency).by_saturation()
        if colors.size == 0:
            return colors
        clique = MaximumCliqueFinder().find(adjacency)
        cliques = CliqueEdgeCover.from_adjacency(adjacency).members
        node_count = adjacency.node_count
        for color_count in range(clique.size, int(colors.max()) + 1):
            # Item ``c * N + v`` gives node ``v`` color ``c``. The nodes of the clique get theirs in
            # advance, which leaves out colorings that differ only in the names of the colors.
            one_each = csr_array(hstack([eye_array(node_count)] * color_count))
            one_per_clique = csr_array(kron(eye_array(color_count), cliques))
            given = np.arange(clique.size) * node_count + clique
            fixed = csr_array(
                (np.ones(clique.size), (np.zeros(clique.size, dtype=np.intp), given)),
                shape=(1, color_count * node_count),
            )
            remaining = (
                None
                if self.time_limit_seconds is None
                else self.time_limit_seconds - (time.monotonic() - started)
            )
            is_chosen = BinaryProgram(
                np.zeros(color_count * node_count),
                [
                    LinearConstraint(one_each, 1.0, 1.0),
                    LinearConstraint(one_per_clique, -np.inf, 1.0),
                    LinearConstraint(fixed, clique.size, clique.size),
                ],
            ).minimize(remaining)
            if is_chosen is not None:
                return np.argmax(is_chosen.reshape(color_count, node_count), axis=0)
        return colors
