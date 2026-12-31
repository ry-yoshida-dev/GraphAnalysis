from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, IndexArray


@dataclass(frozen=True)
class OpenEnds:
    """
    The ends of a tour that does not return to where it starts.

    An optimizer of closed tours finds such a tour with stand-in stops, which cost nothing and
    join the end of the tour to its start.

    Attributes
    ----------
    start : int | None
        Stop the tour starts at, ``None`` for any.
    end : int | None
        Stop the tour ends at, ``None`` for any.
    """

    start: int | None
    end: int | None

    @property
    def is_one_end_fixed(self) -> bool:
        """
        Whether exactly one of the two ends is given.

        Returns
        -------
        bool
            ``False`` when both are given or neither is.
        """
        return (self.start is None) != (self.end is None)

    @property
    def stand_in_count(self) -> int:
        """
        Number of stand-in stops.

        Returns
        -------
        int
            Two when one end is given, else one.
        """
        return 2 if self.is_one_end_fixed else 1

    def close_costs(self, costs: Float64Array) -> Float64Array:
        """
        Add stand-in stops that turn a tour with two open ends into a closed one.

        The stand-ins cost nothing and join the end of the tour to its start.

        Parameters
        ----------
        costs : Float64Array
            Cost between every two stops, with shape ``(S, S)``.

        Returns
        -------
        Float64Array
            Costs with one or two more stops at the end, symmetric when ``costs`` are.
        """
        size = costs.shape[0]
        start, end, added = self.start, self.end, self.stand_in_count
        extended = np.full((size + added, size + added), np.inf)
        extended[:size, :size] = costs
        entry, leave = size + added - 1, size
        # With one end fixed, a second stand-in has only that end and the first one to join, so
        # every tour uses both connections.
        extended[:size, leave] = 0.0
        extended[entry, :size] = 0.0
        if self.is_one_end_fixed:
            extended[leave, entry] = 0.0
        if start is not None:
            extended[entry, :size] = np.inf
            extended[entry, start] = 0.0
            extended[start, leave] = np.inf
        if end is not None:
            extended[:size, leave] = np.inf
            extended[end, leave] = 0.0
            extended[entry, end] = np.inf
        if np.array_equal(costs, costs.T):
            return np.minimum(extended, extended.T)
        return extended

    def open_order(self, order: IndexArray) -> IndexArray:
        """
        Cut a closed tour open at the stand-in stops.

        Parameters
        ----------
        order : IndexArray
            Tour through the stops and the stand-ins of :meth:`close_costs`.

        Returns
        -------
        IndexArray
            Every stop once, from the start to the end.
        """
        start, end = self.start, self.end
        stop_count = order.size - self.stand_in_count
        is_stop = order < stop_count
        # The stand-ins are next to each other, so the first stop is the one with a stand-in
        # before it.
        first = int(np.flatnonzero(is_stop & ~np.roll(is_stop, 1))[0])
        opened = np.roll(order, -first)[:stop_count]
        is_reversed = (start is not None and opened[0] != start) or (
            end is not None and opened[-1] != end
        )
        return opened[::-1] if is_reversed else opened
