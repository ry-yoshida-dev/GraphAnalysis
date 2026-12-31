from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, IndexArray
from parameter_validator import ParameterValidator

from ...method import TourOptimizationMethod
from ...tour_optimizer import TourOptimizer
from .array_tour import ArrayTour
from .tour_improver import TourImprover

LONGEST_PERTURBED_RUN = 50


@dataclass(frozen=True)
class LocalSearchTourOptimizer(
    TourOptimizer, method=TourOptimizationMethod.LOCAL_SEARCH, is_exact=False
):
    """
    Short tours by iterated local search.

    Starts from the nearest neighbor tour, or, when the direction of travel matters, from the
    joined cycles of an assignment, and improves it by local moves until none helps. Then it
    repeatedly swaps two short consecutive runs of stops at a random place, repairs the tour
    around them, and keeps the change unless the tour became longer. Tours are typically within
    1 percent of the shortest, and within a few percent when the direction matters.

    Attributes
    ----------
    perturbations_per_stop : int
        Random changes tried for each stop, non-negative. More take proportionally longer and
        give shorter tours.
    neighbor_count : int
        Nearest neighbors of each stop that a move may connect it to, positive.
    random_seed : int | None
        Seed of the random changes, for reproducible results.
    """

    perturbations_per_stop: int = 10
    neighbor_count: int = 10
    random_seed: int | None = 0

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(
            perturbations_per_stop=self.perturbations_per_stop, neighbor_count=self.neighbor_count
        )
        ParameterValidator.require_seeds(random_seed=self.random_seed)
        if self.perturbations_per_stop < 0:
            raise ValueError(
                f"perturbations_per_stop must be non-negative, got {self.perturbations_per_stop}"
            )
        if self.neighbor_count < 1:
            raise ValueError(f"neighbor_count must be positive, got {self.neighbor_count}")

    def _optimize(self, costs: Float64Array) -> IndexArray:
        return self.search(costs)

    def search(self, costs: Float64Array) -> IndexArray:
        """
        Order more than three stops, using a missing connection where no other way was found.

        Parameters
        ----------
        costs : Float64Array
            Cost between every two stops, ``inf`` on the diagonal and where no travel is
            possible, with shape ``(S, S)``.

        Returns
        -------
        IndexArray
            Every stop once.
        """
        stop_count = costs.shape[0]
        is_connected = np.isfinite(costs)
        finite_costs = self._with_penalties(costs)
        improver = TourImprover(finite_costs, is_connected, self.neighbor_count)
        is_symmetric = np.array_equal(costs, costs.T)
        tour = (
            ArrayTour.from_nearest_neighbors(finite_costs)
            if is_symmetric
            else ArrayTour.from_assignment(finite_costs)
        )
        _ = improver.improve(tour, list(range(stop_count)))
        tour.commit()
        generator = random.Random(self.random_seed)
        longest_run = min(LONGEST_PERTURBED_RUN, (stop_count - 1) // 2)
        for _ in range(self.perturbations_per_stop * stop_count):
            start = generator.randrange(stop_count)
            middle = start + generator.randint(1, longest_run)
            end = middle + generator.randint(1, longest_run)
            around: list[int] = [
                tour.stops[position % stop_count]
                for position in (start - 1, start, middle - 1, middle, end - 1, end)
            ]
            first, second, last = around[1], around[3], around[4]
            gain = improver.exchange_gain(tour, first, second, last)
            tour.exchange(first, second, last)
            gain += improver.improve(tour, around)
            if gain >= 0.0:
                tour.commit()
            else:
                tour.undo()
        return np.array(tour.stops, dtype=np.intp)

    @staticmethod
    def _with_penalties(costs: Float64Array) -> Float64Array:
        # A missing connection costs more than any tour could save, so the search first of all
        # gets rid of them.
        is_connected = np.isfinite(costs)
        present = costs[is_connected]
        spread = float(present.max() - present.min()) if present.size > 0 else 0.0
        largest = float(present.max()) if present.size > 0 else 0.0
        penalty = largest + (spread or 1.0) * costs.shape[0]
        return np.where(is_connected, costs, penalty)
