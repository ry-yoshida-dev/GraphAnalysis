from __future__ import annotations

import numpy as np
from array_type import Float64Array, IndexArray
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csgraph, csr_array


class ArrayTour:
    """
    A closed tour held as a list of stops, with the position of each and a history to undo.

    Changes rewrite one run of consecutive positions, which may pass the end of the list and
    go on at its start.

    Parameters
    ----------
    order : list[int]
        Every stop once.
    """

    def __init__(self, order: list[int]) -> None:
        self.size: int = len(order)
        self.stops: list[int] = list(order)
        self.positions: list[int] = [0] * self.size
        for position, stop in enumerate(self.stops):
            self.positions[stop] = position
        self._history: list[tuple[int, list[int]]] = []

    @classmethod
    def from_nearest_neighbors(cls, costs: Float64Array) -> ArrayTour:
        """
        Go from each stop to the nearest one not visited yet.

        Parameters
        ----------
        costs : Float64Array
            Finite cost between every two stops, with shape ``(S, S)``.

        Returns
        -------
        ArrayTour
            The tour.
        """
        remaining = costs.copy()
        order = [0]
        for _ in range(costs.shape[0] - 1):
            remaining[:, order[-1]] = np.inf
            order.append(int(np.argmin(remaining[order[-1]])))
        return cls(order)

    @classmethod
    def from_assignment(cls, costs: Float64Array) -> ArrayTour:
        """
        Join the cycles of the cheapest assignment of a next stop to every stop, after Karp.

        The assignment costs no more than the best tour. When the direction of travel matters it
        has few cycles, so the tour is close to the best; otherwise most cycles are pairs.

        Parameters
        ----------
        costs : Float64Array
            Finite cost between every two stops, with shape ``(S, S)``.

        Returns
        -------
        ArrayTour
            The tour.
        """
        size = costs.shape[0]
        prevented = costs.copy()
        # A stop may not follow itself; no assignment needs that when it costs more than a tour.
        np.fill_diagonal(prevented, float(np.ptp(costs) + 1.0) * size + float(costs.max()))
        stops, following = linear_sum_assignment(prevented)
        successors: IndexArray = np.asarray(following, dtype=np.intp)
        graph = csr_array((np.ones(size), (stops, successors)), shape=(size, size))
        count, labels = csgraph.connected_components(graph, directed=False)
        # The largest cycle takes in the others, each where it costs least.
        joined = int(np.argmax(np.bincount(labels)))
        for _ in range(count - 1):
            inside, outside = np.flatnonzero(labels == joined), np.flatnonzero(labels != joined)
            inside_next, outside_next = successors[inside], successors[outside]
            added = (
                costs[np.ix_(inside, outside_next)]
                + costs[np.ix_(outside, inside_next)].T
                - costs[inside, inside_next][:, np.newaxis]
                - costs[outside, outside_next][np.newaxis, :]
            )
            row, column = np.unravel_index(int(np.argmin(added)), added.shape)
            successors[inside[row]] = outside_next[column]
            successors[outside[column]] = inside_next[row]
            labels[labels == labels[outside[column]]] = joined
        order = [0]
        next_stops: list[int] = successors.tolist()
        while next_stops[order[-1]] != 0:
            order.append(next_stops[order[-1]])
        return cls(order)

    def run(self, start: int, length: int) -> list[int]:
        """
        Read consecutive stops.

        Parameters
        ----------
        start : int
            Position of the first, in ``[0, size)``.
        length : int
            Number of stops, at most ``size``.

        Returns
        -------
        list[int]
            The stops.
        """
        end = start + length
        if end <= self.size:
            return self.stops[start:end]
        return self.stops[start:] + self.stops[: end - self.size]

    def reverse(self, first: int, last: int) -> None:
        """
        Reverse the stops from one to another, or, if they are fewer, all the others.

        Either gives the same tour when the direction of travel does not matter.

        Parameters
        ----------
        first : int
            Stop the reversed run starts at.
        last : int
            Stop it ends at.
        """
        start, end = self.positions[first], self.positions[last]
        length = (end - start) % self.size + 1
        if 2 * length > self.size:
            start, length = (end + 1) % self.size, self.size - length
        self._rewrite(start, self.run(start, length)[::-1])

    def exchange(self, first: int, middle: int, last: int) -> None:
        """
        Swap two consecutive runs, keeping the direction of travel within each.

        Parameters
        ----------
        first : int
            Stop the first run starts at.
        middle : int
            Stop the second run starts at.
        last : int
            Stop the second run ends at.
        """
        size = self.size
        start, split = self.positions[first], self.positions[middle]
        end = (self.positions[last] + 1) % size
        first_length = (split - start) % size
        second_length = (end - split) % size or size - first_length
        rest_length = size - first_length - second_length
        # Swapping any two of the three runs of the cycle gives the same tour, so the longest
        # stays where it is.
        if rest_length < first_length and second_length <= first_length:
            start, first_length, second_length = split, second_length, rest_length
        elif rest_length < second_length:
            start, first_length, second_length = end, rest_length, first_length
        window = self.run(start, first_length + second_length)
        self._rewrite(start, window[first_length:] + window[:first_length])

    def commit(self) -> None:
        """Keep the changes made so far."""
        self._history.clear()

    def mark(self) -> int:
        """
        Remember the present tour.

        Returns
        -------
        int
            What to give :meth:`undo` to return to it.
        """
        return len(self._history)

    def undo(self, mark: int = 0) -> None:
        """
        Take back changes, the latest first.

        Parameters
        ----------
        mark : int
            Point to return to; by default the last commit.
        """
        while len(self._history) > mark:
            start, stops = self._history.pop()
            self._write(start, stops)

    def _rewrite(self, start: int, stops: list[int]) -> None:
        self._history.append((start, self.run(start, len(stops))))
        self._write(start, stops)

    def _write(self, start: int, stops: list[int]) -> None:
        end = start + len(stops)
        fitting = min(end, self.size) - start
        self.stops[start : start + fitting] = stops[:fitting]
        self.stops[: len(stops) - fitting] = stops[fitting:]
        positions = self.positions
        for position, stop in enumerate(stops[:fitting], start):
            positions[stop] = position
        for position, stop in enumerate(stops[fitting:]):
            positions[stop] = position
