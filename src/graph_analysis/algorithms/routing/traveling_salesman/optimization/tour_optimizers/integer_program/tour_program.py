from __future__ import annotations

import numpy as np
from array_type import BoolArray, IndexArray
from scipy.sparse import csr_array

from .......matrix.type_alias import SparseMatrix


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
