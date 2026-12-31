from __future__ import annotations

import numpy as np
from array_type import BoolArray, Float64Array, IndexArray
from scipy.sparse import csgraph, csr_array

from .......matrix.edges.direction import EdgeDirection
from .......matrix.matrices.weight import WeightMatrix
from .......matrix.type_alias import SparseMatrix
from ......flow.maximum_flow.solver import MaximumFlowSolver

# Values of a relaxed solution are rounded to this many steps, for integer capacities.
CAPACITY_SCALE = 1_000_000
# How much too little a cut must carry to count as violated.
VIOLATION_TOLERANCE = 1e-4


class TourProgram:
    """
    Constraints that connections chosen for a tour must meet, one variable per connection.

    Every stop has two connections, or one in and one out when they have a direction, and
    every cut added later is crossed twice, or once in the direction out of it.

    Parameters
    ----------
    stop_count : int
        Number of stops.
    sources : IndexArray
        Stop each connection starts from, with shape ``(M,)``.
    targets : IndexArray
        Stop each connection ends at, with shape ``(M,)``.
    is_directed : bool
        Whether connections have a direction. Otherwise each is listed once.
    """

    def __init__(
        self, stop_count: int, sources: IndexArray, targets: IndexArray, is_directed: bool
    ) -> None:
        self.stop_count: int = stop_count
        self.sources: IndexArray = sources
        self.targets: IndexArray = targets
        self.is_directed: bool = is_directed
        self._cuts: dict[bytes, BoolArray] = {}

    @property
    def degree_matrix(self) -> SparseMatrix:
        """
        Coefficients of the connections at each stop.

        Returns
        -------
        SparseMatrix
            One row per stop; with a direction, one row per stop for leaving it and then one
            for entering it.
        """
        count = self.sources.size
        entered = self.targets + (self.stop_count if self.is_directed else 0)
        rows = np.concatenate([self.sources, entered])
        columns = np.tile(np.arange(count), 2)
        row_count = self.stop_count * (2 if self.is_directed else 1)
        matrix: SparseMatrix = csr_array(
            (np.ones(2 * count), (rows, columns)), shape=(row_count, count)
        )
        return matrix

    @property
    def connections_per_row(self) -> float:
        """
        Right-hand side of every constraint.

        Returns
        -------
        float
            One with a direction, else two.
        """
        return 1.0 if self.is_directed else 2.0

    @property
    def cut_count(self) -> int:
        """
        Number of cuts added.

        Returns
        -------
        int
            Rows of :attr:`cut_matrix`.
        """
        return len(self._cuts)

    @property
    def cut_matrix(self) -> SparseMatrix:
        """
        Coefficients of the connections that cross each cut.

        Returns
        -------
        SparseMatrix
            One row per cut.
        """
        is_inside = np.stack(list(self._cuts.values()))
        starts, ends = is_inside[:, self.sources], is_inside[:, self.targets]
        is_crossing = starts & ~ends if self.is_directed else starts != ends
        matrix: SparseMatrix = csr_array(is_crossing.astype(np.float64))
        return matrix

    def add_cut(self, is_inside: BoolArray) -> bool:
        """
        Demand that the tour leaves a set of stops.

        Parameters
        ----------
        is_inside : BoolArray
            Whether each stop is in the set, with shape ``(S,)``; some are and some are not.

        Returns
        -------
        bool
            Whether the cut is new.
        """
        # A tour leaves a set as often as it leaves the rest, so both make the same cut.
        side = ~is_inside if is_inside[0] else is_inside
        key = side.tobytes()
        if key in self._cuts:
            return False
        self._cuts[key] = side
        return True

    def restrict(self, is_kept: BoolArray) -> None:
        """
        Drop connections that no optimal tour needs.

        Parameters
        ----------
        is_kept : BoolArray
            Connections to keep, with shape ``(M,)``.
        """
        self.sources = self.sources[is_kept]
        self.targets = self.targets[is_kept]

    def component_cuts(self, values: Float64Array) -> list[BoolArray]:
        """
        Find sets of stops the chosen connections never leave.

        Parameters
        ----------
        values : Float64Array
            Share of each connection that is chosen, with shape ``(M,)``.

        Returns
        -------
        list[BoolArray]
            Members of each set. Empty when every stop is reached from every other.
        """
        is_used = values > VIOLATION_TOLERANCE
        used = csr_array(
            (values[is_used], (self.sources[is_used], self.targets[is_used])),
            shape=(self.stop_count, self.stop_count),
        )
        count, labels = csgraph.connected_components(used, directed=False)
        if count == 1:
            return []
        return [np.asarray(labels == label) for label in range(count)]

    def violated_cuts(self, values: Float64Array) -> list[BoolArray]:
        """
        Find sets of stops the chosen connections leave too rarely.

        The connections as capacities must carry the flow of a tour from the first stop to every
        other, so a smaller maximum flow gives such a set, and there is none when all are large
        enough.

        Parameters
        ----------
        values : Float64Array
            Share of each connection that is chosen, with shape ``(M,)``.

        Returns
        -------
        list[BoolArray]
            Members of each set.
        """
        apart = self.component_cuts(values)
        if apart:
            return apart
        is_used = values > VIOLATION_TOLERANCE / self.stop_count
        capacities = WeightMatrix.from_edges(
            self.stop_count,
            self.sources[is_used],
            self.targets[is_used],
            np.round(values[is_used] * CAPACITY_SCALE),
            EdgeDirection.DIRECTED if self.is_directed else EdgeDirection.UNDIRECTED,
        )
        needed = (self.connections_per_row - VIOLATION_TOLERANCE) * CAPACITY_SCALE
        solver = MaximumFlowSolver()
        cuts: list[BoolArray] = []
        # In and out flows of a set are equal, so one direction finds every violated set.
        for stop in range(1, self.stop_count):
            flow = solver.solve(capacities, 0, stop)
            if flow.value < needed:
                cuts.append(flow.is_source_side)
        return cuts

    def tour_order(self, is_used: BoolArray) -> IndexArray:
        """
        Follow connections that make up one tour.

        Parameters
        ----------
        is_used : BoolArray
            Whether each connection is in the tour, with shape ``(M,)``.

        Returns
        -------
        IndexArray
            Every stop once, in the order of the tour.
        """
        neighbors: list[list[int]] = [[] for _ in range(self.stop_count)]
        sources: list[int] = self.sources[is_used].tolist()
        targets: list[int] = self.targets[is_used].tolist()
        for source, target in zip(sources, targets, strict=True):
            neighbors[source].append(target)
            if not self.is_directed:
                neighbors[target].append(source)
        order = [0]
        previous, stop = -1, 0
        for _ in range(self.stop_count - 1):
            following = next(neighbor for neighbor in neighbors[stop] if neighbor != previous)
            previous, stop = stop, following
            order.append(stop)
        return np.array(order, dtype=np.intp)
