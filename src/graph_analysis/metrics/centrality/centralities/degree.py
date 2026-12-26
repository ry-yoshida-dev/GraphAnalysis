from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array
from parameter_validator import ParameterValidator

from ....graphs.graph import Graph
from ....matrices.degree_direction import DegreeDirection
from ..centrality import Centrality
from ..method import CentralityMethod


@dataclass(frozen=True)
class DegreeCentrality(Centrality, method=CentralityMethod.DEGREE):
    """
    Number of edges at each node, or their total weight.

    Attributes
    ----------
    direction : DegreeDirection
        Which edges of a directed graph count.
    is_weighted : bool
        Whether to add the edge weights, giving node strength, instead of counting edges.
    is_normalized : bool
        Whether to divide by ``N - 1``, the largest degree a simple graph allows, so that
        graphs of different sizes compare.
    """

    direction: DegreeDirection = DegreeDirection.OUT
    is_weighted: bool = False
    is_normalized: bool = True

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(DegreeDirection, direction=self.direction)
        ParameterValidator.require_booleans(
            is_weighted=self.is_weighted, is_normalized=self.is_normalized
        )

    def compute(self, graph: Graph) -> Float64Array:
        """
        Score every node.

        Parameters
        ----------
        graph : Graph
            Graph to analyze.

        Returns
        -------
        Float64Array
            Degree centrality of each node, with shape ``(N,)``.
        """
        degrees = graph.degrees(self.direction, self.is_weighted)
        if self.is_normalized and graph.node_count > 1:
            return degrees / (graph.node_count - 1)
        return degrees
