from __future__ import annotations

import numpy as np
from array_type import Float64Array, IndexArray

FREE_END_COUNT = 1
FIXED_START_COUNT = 2


def with_open_ends(costs: Float64Array, start: int | None, end: int | None) -> Float64Array:
    """
    Add stand-in stops that turn a tour with two open ends into a closed one.

    The stand-ins cost nothing and join the end of the tour to its start.

    Parameters
    ----------
    costs : Float64Array
        Cost between every two stops, with shape ``(S, S)``.
    start : int | None
        Stop the tour starts at, ``None`` for any.
    end : int | None
        Stop the tour ends at, ``None`` for any.

    Returns
    -------
    Float64Array
        Costs with one or two more stops at the end, symmetric when ``costs`` are.
    """
    size = costs.shape[0]
    is_one_end_fixed = (start is None) != (end is None)
    added = FIXED_START_COUNT if is_one_end_fixed else FREE_END_COUNT
    extended = np.full((size + added, size + added), np.inf)
    extended[:size, :size] = costs
    entry, leave = size + added - 1, size
    # With one end fixed, a second stand-in has only that end and the first one to join, so
    # every tour uses both connections.
    extended[:size, leave] = 0.0
    extended[entry, :size] = 0.0
    if is_one_end_fixed:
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


def opened_order(
    order: IndexArray, stop_count: int, start: int | None, end: int | None
) -> IndexArray:
    """
    Cut a closed tour open at the stand-in stops.

    Parameters
    ----------
    order : IndexArray
        Tour through the stops and the stand-ins of :func:`with_open_ends`.
    stop_count : int
        Number of stops.
    start : int | None
        Stop the tour starts at, ``None`` for any.
    end : int | None
        Stop the tour ends at, ``None`` for any.

    Returns
    -------
    IndexArray
        Every stop once, from the start to the end.
    """
    is_stop = order < stop_count
    # The stand-ins are next to each other, so the first stop is the one with a stand-in before it.
    first = int(np.flatnonzero(is_stop & ~np.roll(is_stop, 1))[0])
    opened = np.roll(order, -first)[:stop_count]
    is_reversed = (start is not None and opened[0] != start) or (
        end is not None and opened[-1] != end
    )
    return opened[::-1] if is_reversed else opened
