from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Int64Array


@dataclass(frozen=True)
class PairSampler:
    """
    Draws which of many pairs become edges.

    Attributes
    ----------
    generator : numpy.random.Generator
        Source of randomness.
    """

    generator: np.random.Generator

    def sample(self, pair_count: int, probability: float) -> Int64Array:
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

        Returns
        -------
        Int64Array
            Distinct pair indices in ``[0, pair_count)``, ascending.
        """
        if pair_count == 0 or probability == 0.0:
            return np.empty(0, dtype=np.int64)
        edge_count = int(self.generator.binomial(pair_count, probability))
        if 2 * edge_count <= pair_count:
            return self._distinct_uniform(pair_count, edge_count)
        non_edges = self._distinct_uniform(pair_count, pair_count - edge_count)
        return np.setdiff1d(np.arange(pair_count, dtype=np.int64), non_edges, assume_unique=True)

    def _distinct_uniform(self, population: int, count: int) -> Int64Array:
        # Collect the first `count` distinct values of a uniform sequence, which is a uniform
        # subset; each round draws only the shortfall, so nothing overshoots. Later rounds are
        # small, so they are checked by binary search instead of re-sorting everything.
        chosen = np.unique(self.generator.integers(0, population, count, dtype=np.int64))
        extras = np.empty(0, dtype=np.int64)
        while chosen.size + extras.size < count:
            shortfall = count - chosen.size - extras.size
            candidates = np.unique(
                self.generator.integers(0, population, shortfall, dtype=np.int64)
            )
            positions = np.minimum(np.searchsorted(chosen, candidates), chosen.size - 1)
            candidates = candidates[chosen[positions] != candidates]
            candidates = candidates[~np.isin(candidates, extras)]
            extras = np.concatenate([extras, candidates])
        return np.sort(np.concatenate([chosen, extras]))
