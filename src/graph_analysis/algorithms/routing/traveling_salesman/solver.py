from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array, IndexArray
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator

from ....matrix.matrices.adjacency import AdjacencyMatrix
from ...path.shortest import ShortestPathFinder, ShortestPaths
from .open_ends import OpenEnds
from .optimization import LocalSearchTourOptimizer, TourOptimizerConfig
from .result import Tour


@dataclass(frozen=True)
class TravelingSalesmanSolver:
    """
    Short tours through all nodes of a graph, or through chosen ones.

    Edge weights are lengths. In a directed graph each edge is used only in its direction.

    Attributes
    ----------
    optimizer : TourOptimizerConfig
        Algorithm that orders the stops: a fast local search, or an exact integer program.
    is_closed : bool
        Whether the tour returns to where it starts.
    is_revisit_allowed : bool
        Whether the way from one stop to the next may be a shortest path through nodes visited
        before or not asked for, as on a road map. Otherwise every step is an edge between two
        stops, as in the classic problem, and the graph may have no tour.
    """

    optimizer: TourOptimizerConfig = field(
        default_factory=lambda: TourOptimizerConfig.from_implementation(LocalSearchTourOptimizer())
    )
    is_closed: bool = True
    is_revisit_allowed: bool = False

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(TourOptimizerConfig, optimizer=self.optimizer)
        ParameterValidator.require_booleans(
            is_closed=self.is_closed, is_revisit_allowed=self.is_revisit_allowed
        )

    def solve(
        self,
        adjacency: AdjacencyMatrix,
        nodes: ArrayLike | None = None,
        start: int | None = None,
        end: int | None = None,
    ) -> Tour:
        """
        Find a short tour.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to travel.
        nodes : ArrayLike | None
            Distinct nodes to visit, at least one. ``None`` visits every node.
        start : int | None
            Node to start at, one of ``nodes``. ``None`` leaves the choice open; a closed tour
            then starts at the first of ``nodes``.
        end : int | None
            Node to end at, one of ``nodes`` other than ``start``, for tours that are not
            closed. ``None`` leaves the choice open.

        Returns
        -------
        Tour
            The tour.

        Raises
        ------
        ValueError
            If a node is out of range or repeated, there is none, the start or the end is not
            one of them, an end is given for a closed tour, or no tour was found.
        TimeoutError
            If the optimizer has a time limit and passes it.
        scipy.sparse.csgraph.NegativeCycleError
            If revisits are allowed and going round a cycle makes a path ever shorter.
        """
        stops = adjacency.validate_nodes(nodes)
        if stops.size == 0:
            raise ValueError("there must be at least one node to visit")
        if np.unique(stops).size != stops.size:
            raise ValueError("nodes to visit must be distinct")
        if self.is_closed and end is not None:
            raise ValueError("a closed tour ends where it starts; give only start")
        first, last = self._find_stop(stops, start, "start"), self._find_stop(stops, end, "end")
        if first is not None and first == last and stops.size > 1:
            raise ValueError("start and end must differ")
        paths = ShortestPathFinder().find(adjacency, stops) if self.is_revisit_allowed else None
        costs = (
            self._direct_costs(adjacency, stops)
            if paths is None
            else self._path_costs(paths, adjacency)
        )
        optimizer = self.optimizer.build()
        if stops.size == 1:
            order = np.zeros(1, dtype=np.intp)
        elif self.is_closed:
            order = optimizer.optimize(costs)
            order = np.roll(order, -int(np.flatnonzero(order == (first or 0))[0]))
        else:
            ends = OpenEnds(first, last)
            order = ends.open_order(optimizer.optimize(ends.close_costs(costs)))
        steps = np.append(order, order[:1]) if self.is_closed and stops.size > 1 else order
        walked = stops[steps]
        return Tour(
            stops=stops[order],
            route=walked if paths is None else self._expanded(paths, walked),
            length=float(costs[steps[:-1], steps[1:]].sum()),
            is_optimal=optimizer.is_exact or stops.size == 1,
        )

    @staticmethod
    def _find_stop(stops: IndexArray, node: int | None, name: str) -> int | None:
        if node is None:
            return None
        matches = np.flatnonzero(stops == node)
        if matches.size == 0:
            raise ValueError(f"{name} must be one of the nodes to visit, got {node}")
        return int(matches[0])

    @staticmethod
    def _direct_costs(adjacency: AdjacencyMatrix, stops: IndexArray) -> Float64Array:
        return adjacency.restricted(stops).to_dense(np.inf)

    @staticmethod
    def _path_costs(paths: ShortestPaths, adjacency: AdjacencyMatrix) -> Float64Array:
        costs: Float64Array = paths.distances[:, paths.sources]
        # Adding the same weights from the other end may round differently.
        return np.minimum(costs, costs.T) if adjacency.is_symmetric else costs

    @staticmethod
    def _expanded(paths: ShortestPaths, walked: IndexArray) -> IndexArray:
        legs = [
            paths.path(source, target)[1:]
            for source, target in zip(walked[:-1].tolist(), walked[1:].tolist(), strict=True)
        ]
        return np.concatenate([walked[:1], *legs])
