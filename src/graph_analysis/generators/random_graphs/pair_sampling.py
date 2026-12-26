from __future__ import annotations

import numpy as np
from array_type import Int64Array

# Pair offsets reach 2 N^2, which must stay within 64-bit integers.
MAXIMUM_NODE_COUNT = 2_000_000_000


def validated_node_count(node_count: int) -> int:
    """
    Check a node count for pair sampling.

    Parameters
    ----------
    node_count : int
        Number of nodes.

    Returns
    -------
    int
        The count.

    Raises
    ------
    ValueError
        If the count is negative or beyond ``MAXIMUM_NODE_COUNT``.
    """
    if not 0 <= node_count <= MAXIMUM_NODE_COUNT:
        raise ValueError(f"node counts must lie in [0, {MAXIMUM_NODE_COUNT}], got {node_count}")
    return node_count


def sampled_pair_indices(
    pair_count: int, probability: float, rng: np.random.Generator
) -> Int64Array:
    """
    Draw the pairs that each become an edge independently with one probability.

    Draws the number of edges from the binomial distribution, then that many distinct pairs
    uniformly, which together give every pair its independent chance exactly. Time and
    memory are proportional to the edges, not the pairs: distinct pairs are collected from
    uniform draws, and when more than half the pairs become edges, the non-edges are drawn
    instead.

    Parameters
    ----------
    pair_count : int
        Number of candidate pairs.
    probability : float
        Chance of each pair, in ``[0, 1]``.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    Int64Array
        Distinct pair indices in ``[0, pair_count)``, ascending.
    """
    if pair_count == 0 or probability == 0.0:
        return np.empty(0, dtype=np.int64)
    edge_count = int(rng.binomial(pair_count, probability))
    if 2 * edge_count <= pair_count:
        return _distinct_uniform(pair_count, edge_count, rng)
    non_edges = _distinct_uniform(pair_count, pair_count - edge_count, rng)
    return np.setdiff1d(np.arange(pair_count, dtype=np.int64), non_edges, assume_unique=True)


def sampled_pairs_within(
    size: int, probability: float, is_directed: bool, rng: np.random.Generator
) -> tuple[Int64Array, Int64Array]:
    """
    Draw independent edges among the distinct nodes of one set.

    Parameters
    ----------
    size : int
        Number of nodes.
    probability : float
        Chance of each pair, in ``[0, 1]``.
    is_directed : bool
        Whether the ordered pairs ``i -> j`` and ``j -> i`` are separate candidates;
        otherwise each unordered pair is one candidate, drawn as ``i < j``.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    tuple[Int64Array, Int64Array]
        Rows and columns of the edges, without self-loops.
    """
    if is_directed:
        return off_diagonal_pairs(sampled_pair_indices(size * (size - 1), probability, rng), size)
    indices = sampled_pair_indices(size * (size - 1) // 2, probability, rng)
    return upper_triangle_pairs(indices, size)


def upper_triangle_pairs(indices: Int64Array, size: int) -> tuple[Int64Array, Int64Array]:
    """
    Map indices of the pairs ``i < j`` of ``size`` nodes, in row-major order, to the pairs.

    Parameters
    ----------
    indices : Int64Array
        Pair indices in ``[0, size (size - 1) / 2)``.
    size : int
        Number of nodes, at most ``MAXIMUM_NODE_COUNT``.

    Returns
    -------
    tuple[Int64Array, Int64Array]
        Rows ``i`` and columns ``j`` with ``i < j``.
    """
    width = 2 * size - 1
    estimate = np.floor((width - np.sqrt(np.maximum(width**2 - 8.0 * indices, 0.0))) / 2.0)
    rows = np.clip(estimate.astype(np.int64), 0, max(size - 2, 0))
    # The square root loses precision near the end of large ranges; step each row until its
    # range, which starts at i (2 size - i - 1) / 2, holds the index.
    while True:
        is_low = _row_offset(rows + 1, size) <= indices
        is_high = _row_offset(rows, size) > indices
        if not (np.any(is_low) or np.any(is_high)):
            break
        rows += is_low.astype(np.int64) - is_high.astype(np.int64)
    columns = indices - _row_offset(rows, size) + rows + 1
    return rows, columns


def off_diagonal_pairs(indices: Int64Array, size: int) -> tuple[Int64Array, Int64Array]:
    """
    Map indices of the ordered pairs ``i != j`` of ``size`` nodes, in row-major order.

    Parameters
    ----------
    indices : Int64Array
        Pair indices in ``[0, size (size - 1))``.
    size : int
        Number of nodes.

    Returns
    -------
    tuple[Int64Array, Int64Array]
        Rows ``i`` and columns ``j`` with ``i != j``.
    """
    rows, remainders = np.divmod(indices, max(size - 1, 1))
    return rows, remainders + (remainders >= rows).astype(np.int64)


def _distinct_uniform(population: int, count: int, rng: np.random.Generator) -> Int64Array:
    # Collect the first `count` distinct values of a uniform sequence, which is a uniform
    # subset; each round draws only the shortfall, so nothing overshoots. Later rounds are
    # small, so they are checked by binary search instead of re-sorting everything.
    chosen = np.unique(rng.integers(0, population, count, dtype=np.int64))
    extras = np.empty(0, dtype=np.int64)
    while chosen.size + extras.size < count:
        shortfall = count - chosen.size - extras.size
        candidates = np.unique(rng.integers(0, population, shortfall, dtype=np.int64))
        positions = np.minimum(np.searchsorted(chosen, candidates), chosen.size - 1)
        candidates = candidates[chosen[positions] != candidates]
        candidates = candidates[~np.isin(candidates, extras)]
        extras = np.concatenate([extras, candidates])
    return np.sort(np.concatenate([chosen, extras]))


def _row_offset(rows: Int64Array, size: int) -> Int64Array:
    return rows * (2 * size - rows - 1) // 2
