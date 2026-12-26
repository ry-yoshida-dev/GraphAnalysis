from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from array_type import Float64Array

from .....graphs.graph import Graph
from .....method_registry import MethodRegistry
from .method import BetweennessSolverMethod


class BetweennessSolver(ABC):
    """
    Computes unnormalized shortest path betweenness.

    Each concrete subclass names its method in the class statement, which registers it so
    that :class:`BetweennessSolverConfig` can build it from a config section.

    Attributes
    ----------
    method : BetweennessSolverMethod
        The method the subclass implements.
    """

    method: ClassVar[BetweennessSolverMethod]
    implementations: ClassVar[MethodRegistry[BetweennessSolverMethod, BetweennessSolver]] = (
        MethodRegistry()
    )

    def __init_subclass__(cls, *, method: BetweennessSolverMethod, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls.method = method
        BetweennessSolver.implementations.register(method, cls)

    @abstractmethod
    def solve(self, graph: Graph, is_weighted: bool) -> Float64Array:
        """
        Compute betweenness.

        Parameters
        ----------
        graph : Graph
            Graph to analyze. Weighted paths need positive weights.
        is_weighted : bool
            Whether a path's length is the sum of its edge weights, or its number of edges.

        Returns
        -------
        Float64Array
            Number of shortest paths through each node, summed over node pairs with each
            path split evenly among equally short alternatives, with shape ``(N,)``. An
            undirected pair counts once.
        """
