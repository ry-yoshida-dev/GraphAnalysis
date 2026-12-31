from __future__ import annotations

import numpy as np
from array_type import BoolArray, Float64Array, IndexArray

from .array_tour import ArrayTour

# Moves must gain more than this fraction of the largest cost, so that rounding cannot make
# the search go round in circles.
RELATIVE_GAIN_TOLERANCE = 1e-12
# How many ways to continue a chain of reversals are tried at each of its steps. Longer chains
# take more time than random restarts need to find the same gains.
CHAIN_BREADTHS = (5, 3, 1)


class TourImprover:
    """
    Shortens a tour by local moves until none helps.

    A move connects a stop to its nearest neighbors only, and a stop is examined again only
    after a connection next to it changed. One move swaps two consecutive runs of stops, which
    keeps the direction of travel and includes moving a few stops elsewhere. When the direction
    does not matter, the other is Lin and Kernighan's chain of reversed runs.

    Parameters
    ----------
    costs : Float64Array
        Finite cost between every two stops, with shape ``(S, S)``.
    is_connected : BoolArray
        Which stops a move may connect, with shape ``(S, S)``.
    neighbor_count : int
        Number of nearest neighbors considered.
    """

    def __init__(self, costs: Float64Array, is_connected: BoolArray, neighbor_count: int) -> None:
        self._costs: list[list[float]] = costs.tolist()
        self._is_symmetric = bool(np.array_equal(costs, costs.T))
        self._successors = self._nearest(costs, is_connected, neighbor_count)
        self._predecessors = (
            self._successors
            if self._is_symmetric
            else self._nearest(costs.T, is_connected.T, neighbor_count)
        )
        self._tolerance = RELATIVE_GAIN_TOLERANCE * float(np.abs(costs).max())

    def improve(self, tour: ArrayTour, stops: list[int]) -> float:
        """
        Apply moves until none helps around the given stops and those the moves touch.

        Parameters
        ----------
        tour : ArrayTour
            Tour to change in place.
        stops : list[int]
            Stops to examine.

        Returns
        -------
        float
            How much shorter the tour became.
        """
        pending = list(stops)
        is_pending = [False] * tour.size
        for stop in pending:
            is_pending[stop] = True
        total_gain = 0.0
        while pending:
            stop = pending.pop()
            is_pending[stop] = False
            while True:
                gain, touched = self._apply_exchange(tour, stop)
                if gain == 0.0 and self._is_symmetric:
                    gain, touched = self._apply_reversals(tour, stop)
                if gain == 0.0:
                    break
                total_gain += gain
                for other in touched:
                    if not is_pending[other]:
                        is_pending[other] = True
                        pending.append(other)
        return total_gain

    def exchange_gain(self, tour: ArrayTour, first: int, middle: int, last: int) -> float:
        """
        Get how much shorter the tour becomes by swapping two consecutive runs.

        Parameters
        ----------
        tour : ArrayTour
            The tour.
        first : int
            Stop the first run starts at.
        middle : int
            Stop the second run starts at.
        last : int
            Stop the second run ends at.

        Returns
        -------
        float
            The gain, negative when the tour becomes longer.
        """
        costs, stops, positions = self._costs, tour.stops, tour.positions
        before = stops[positions[first] - 1]
        split = stops[positions[middle] - 1]
        after = stops[(positions[last] + 1) % tour.size]
        return (
            costs[before][first]
            + costs[split][middle]
            + costs[last][after]
            - costs[before][middle]
            - costs[last][first]
            - costs[split][after]
        )

    def _apply_exchange(self, tour: ArrayTour, stop: int) -> tuple[float, tuple[int, ...]]:
        # stop [first .. split] [middle .. last] after  ->  stop [middle .. last] [first .. split]
        costs, stops, positions, size = self._costs, tour.stops, tour.positions, tour.size
        tolerance = self._tolerance
        origin = positions[stop]
        first = stops[(origin + 1) % size]
        row = costs[stop]
        removed = row[first]
        best_gain = tolerance
        best: tuple[int, int, int, int, int, int] | None = None
        for middle in self._successors[stop]:
            partial = removed - row[middle]
            if partial <= tolerance:
                break
            split = stops[positions[middle] - 1]
            split_row = costs[split]
            partial += split_row[middle]
            middle_offset = (positions[middle] - origin) % size
            for last in self._predecessors[first]:
                opened = partial - costs[last][first]
                if opened <= tolerance:
                    break
                offset = (positions[last] - origin) % size
                if offset < middle_offset:
                    continue
                after = stops[(positions[last] + 1) % size]
                gain = opened + costs[last][after] - split_row[after]
                if gain > best_gain:
                    best_gain = gain
                    best = (stop, first, split, middle, last, after)
            for after in self._successors[split]:
                opened = partial - split_row[after]
                if opened <= tolerance:
                    break
                offset = (positions[after] - origin) % size or size
                if offset <= middle_offset:
                    continue
                last = stops[positions[after] - 1]
                gain = opened + costs[last][after] - costs[last][first]
                if gain > best_gain:
                    best_gain = gain
                    best = (stop, first, split, middle, last, after)
        if best is None:
            return 0.0, ()
        tour.exchange(best[1], best[3], best[4])
        return best_gain, best

    def _apply_reversals(self, tour: ArrayTour, stop: int) -> tuple[float, tuple[int, ...]]:
        position = tour.positions[stop]
        for end in (tour.stops[(position + 1) % tour.size], tour.stops[position - 1]):
            touched = [stop, end]
            gain = self._extend_chain(tour, stop, end, self._costs[stop][end], touched, 0)
            if gain > 0.0:
                return gain, tuple(touched)
        return 0.0, ()

    def _extend_chain(
        self,
        tour: ArrayTour,
        stop: int,
        end: int,
        opened: float,
        touched: list[int],
        depth: int,
    ) -> float:
        # Lin and Kernighan's chain. The connection from ``stop`` to ``end`` is cut, which
        # leaves the tour ``opened`` shorter than at the start of the chain. ``end`` joins a
        # neighbor instead, and the connection of that neighbor which would leave a cycle is
        # cut in turn. That reverses the run between and leaves a new ``end`` beside ``stop``.
        costs, stops, positions, size = self._costs, tour.stops, tour.positions, tour.size
        tolerance = self._tolerance
        end_row, stop_row = costs[end], costs[stop]
        # Reversing the shorter side may turn the whole tour round, so this is asked each time.
        step = 1 if stops[(positions[stop] + 1) % size] == end else -1
        choices: list[tuple[float, int, int]] = []
        for joined in self._successors[end]:
            partial = opened - end_row[joined]
            if partial <= tolerance:
                break
            next_end = stops[(positions[joined] - step) % size]
            if joined != stop and next_end != end:
                choices.append((partial + costs[next_end][joined], joined, next_end))
        choices.sort(reverse=True)
        breadth = CHAIN_BREADTHS[depth]
        for reached, joined, next_end in choices[:breadth]:
            mark = tour.mark()
            if step == 1:
                tour.reverse(end, next_end)
            else:
                tour.reverse(next_end, end)
            touched += (joined, next_end)
            gain = reached - stop_row[next_end]
            if gain <= tolerance:
                gain = (
                    self._extend_chain(tour, stop, next_end, reached, touched, depth + 1)
                    if depth + 1 < len(CHAIN_BREADTHS)
                    else 0.0
                )
            if gain > 0.0:
                return gain
            tour.undo(mark)
            del touched[-2:]
        return 0.0

    @staticmethod
    def _nearest(
        costs: Float64Array, is_connected: BoolArray, neighbor_count: int
    ) -> list[list[int]]:
        ranked = np.where(is_connected, costs, np.inf)
        count = min(neighbor_count, costs.shape[0] - 1)
        nearest: IndexArray = np.argpartition(ranked, count - 1, axis=1)[:, :count]
        nearest_costs = np.take_along_axis(ranked, nearest, axis=1)
        order = np.argsort(nearest_costs, axis=1, kind="stable")
        nearest = np.take_along_axis(nearest, order, axis=1)
        counts: list[int] = np.isfinite(nearest_costs).sum(axis=1).tolist()
        return [row[:size] for row, size in zip(nearest.tolist(), counts, strict=True)]
