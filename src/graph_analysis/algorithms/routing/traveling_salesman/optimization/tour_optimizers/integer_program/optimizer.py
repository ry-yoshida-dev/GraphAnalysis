from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, Float64Array, IndexArray
from parameter_validator import ParameterValidator
from scipy.optimize import LinearConstraint

from ......mathematical_program import (
    BinaryProgram,
    LinearProgram,
    LinearProgramStatus,
)
from ...length import tour_length
from ...method import TourOptimizationMethod
from ...tour_optimizer import TourOptimizer
from ..local_search import LocalSearchTourOptimizer
from .cut_separation import component_cuts, violated_cuts
from .tour_program import TourProgram

# Lengths closer than this fraction of the largest cost count as equal.
RELATIVE_COST_TOLERANCE = 1e-7


@dataclass(frozen=True)
class IntegerProgramTourOptimizer(
    TourOptimizer, method=TourOptimizationMethod.INTEGER_PROGRAM, is_exact=True
):
    """
    Shortest tours by the integer program of Dantzig, Fulkerson and Johnson, solved by HiGHS.

    A tour found by local search bounds the length from above. The linear relaxation, with a
    cut for every set of stops it leaves too rarely, bounds it from below, and the difference
    rules out most connections. The integer program over the rest is solved until its solution
    is one tour.

    Attributes
    ----------
    heuristic : LocalSearchTourOptimizer
        Search for the first tour.
    time_limit_seconds : float | None
        Time after which the search is given up, positive. ``None`` sets no limit; the time
        needed grows exponentially with the number of stops in the worst case.
    """

    heuristic: LocalSearchTourOptimizer = field(default_factory=LocalSearchTourOptimizer)
    time_limit_seconds: float | None = None

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(LocalSearchTourOptimizer, heuristic=self.heuristic)
        if self.time_limit_seconds is not None:
            ParameterValidator.require_finite_numbers(time_limit_seconds=self.time_limit_seconds)
            if not self.time_limit_seconds > 0.0:
                raise ValueError(
                    f"time_limit_seconds must be positive, got {self.time_limit_seconds}"
                )

    def _optimize(self, costs: Float64Array) -> IndexArray:
        started = time.monotonic()
        best = self.heuristic.search(costs)
        is_connected = np.isfinite(costs)
        is_directed = not np.array_equal(costs, costs.T)
        sources, targets = np.nonzero(is_connected if is_directed else np.triu(is_connected))
        program = TourProgram(costs.shape[0], sources, targets, is_directed)
        if not self._relax(program, costs, tour_length(costs, best), started):
            return best
        while True:
            is_used = self._choose(program, costs, started)
            if is_used is None:
                return best
            cuts = component_cuts(program, is_used.astype(np.float64))
            if not cuts:
                found = _order(program, is_used)
                return min(found, best, key=lambda order: tour_length(costs, order))
            for cut in cuts:
                _ = program.add_cut(cut)

    def _relax(
        self, program: TourProgram, costs: Float64Array, upper_bound: float, started: float
    ) -> bool:
        # Returns whether a tour shorter than the upper bound may exist.
        tolerance = RELATIVE_COST_TOLERANCE * float(np.abs(costs[np.isfinite(costs)]).max())
        while True:
            objective = costs[program.sources, program.targets]
            is_cut = program.cut_count > 0
            degrees, needed = program.degree_matrix, program.connections_per_row
            relaxation = LinearProgram(
                objective,
                np.ones(objective.size),
                degrees,
                np.full(degrees.shape[0], needed),
                program.cut_matrix if is_cut else None,
                np.full(program.cut_count, needed) if is_cut else None,
            )
            outcome = relaxation.minimize(self._remaining_seconds(started))
            if outcome.status is not LinearProgramStatus.OPTIMAL:
                return False
            values = outcome.values
            lower_bound = float(objective @ values)
            if lower_bound > upper_bound - tolerance:
                return False
            is_kept = lower_bound + outcome.reduced_costs <= upper_bound + tolerance
            cuts = violated_cuts(program, values)
            is_changed = [program.add_cut(cut) for cut in cuts]
            program.restrict(is_kept)
            if not any(is_changed):
                return True

    def _choose(
        self, program: TourProgram, costs: Float64Array, started: float
    ) -> BoolArray | None:
        # The best connections that meet every constraint so far, ``None`` when there are none.
        degrees, needed = program.degree_matrix, program.connections_per_row
        constraints = [LinearConstraint(degrees, needed, needed)]
        if program.cut_count > 0:
            constraints.append(LinearConstraint(program.cut_matrix, needed, np.inf))
        chosen = BinaryProgram(costs[program.sources, program.targets], constraints)
        return chosen.minimize(self._remaining_seconds(started))

    def _remaining_seconds(self, started: float) -> float | None:
        if self.time_limit_seconds is None:
            return None
        remaining = self.time_limit_seconds - (time.monotonic() - started)
        if remaining <= 0.0:
            raise TimeoutError(f"no proof within {self.time_limit_seconds} seconds")
        return remaining


def _order(program: TourProgram, is_used: BoolArray) -> IndexArray:
    neighbors: list[list[int]] = [[] for _ in range(program.stop_count)]
    sources: list[int] = program.sources[is_used].tolist()
    targets: list[int] = program.targets[is_used].tolist()
    for source, target in zip(sources, targets, strict=True):
        neighbors[source].append(target)
        if not program.is_directed:
            neighbors[target].append(source)
    order = [0]
    previous, stop = -1, 0
    for _ in range(program.stop_count - 1):
        following = next(neighbor for neighbor in neighbors[stop] if neighbor != previous)
        previous, stop = stop, following
        order.append(stop)
    return np.array(order, dtype=np.intp)
