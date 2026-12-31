from dataclasses import replace
from itertools import pairwise, permutations

import numpy as np
import pytest
from array_type import Float64Array

from graph_analysis import EdgeDirection, WeightMatrix
from graph_analysis.algorithms import (
    IntegerProgramTourOptimizer,
    LocalSearchTourOptimizer,
    ShortestPathFinder,
    TourOptimizerConfig,
    TravelingSalesmanSolver,
)

from .random_cases import small_graph

EXACT = TravelingSalesmanSolver(
    TourOptimizerConfig.from_implementation(IntegerProgramTourOptimizer())
)
LOCAL = TravelingSalesmanSolver()


def _shortest(
    costs: Float64Array, nodes: list[int], is_closed: bool, start: int | None, end: int | None
) -> float:
    best = np.inf
    for order in permutations(nodes):
        if start not in (None, order[0]) or end not in (None, order[-1]):
            continue
        walked = (*order, order[0]) if is_closed and len(order) > 1 else order
        best = min(best, sum(float(costs[pair]) for pair in pairwise(walked)))
    return best


@pytest.mark.parametrize("is_revisit_allowed", [False, True])
@pytest.mark.parametrize("is_closed", [False, True])
def test_matches_brute_force(
    direction: EdgeDirection, is_closed: bool, is_revisit_allowed: bool
) -> None:
    rng = np.random.default_rng(0)
    solved_count = 0
    for _ in range(25):
        node_count = int(rng.integers(1, 7))
        graph = small_graph(
            rng,
            node_count,
            float(rng.choice([0.6, 1.0])),
            direction.is_directed,
            0 if is_revisit_allowed else -3,
        )
        nodes: list[int] = rng.permutation(node_count)[: rng.integers(1, node_count + 1)].tolist()
        start = nodes[0] if rng.integers(2) else None
        end = nodes[-1] if not is_closed and len(nodes) > 1 and rng.integers(2) else None
        costs = (
            ShortestPathFinder().find(graph).distances
            if is_revisit_allowed
            else graph.to_dense(np.inf)
        )
        shortest = _shortest(costs, nodes, is_closed, start, end)
        for solver in (EXACT, LOCAL):
            configured = replace(solver, is_closed=is_closed, is_revisit_allowed=is_revisit_allowed)
            if shortest == np.inf:
                with pytest.raises(ValueError, match="found no tour"):
                    configured.solve(graph, nodes, start, end)
                continue
            tour = configured.solve(graph, nodes, start, end)
            assert tour.length == pytest.approx(shortest)
            assert graph.entries(tour.route[:-1], tour.route[1:]).sum() == pytest.approx(shortest)
            assert sorted(tour.stops.tolist()) == sorted(nodes)
            assert start in (None, tour.stops[0]) and end in (None, tour.stops[-1])
            assert not is_closed or tour.route[0] == tour.route[-1]
            solved_count += 1
    assert solved_count > 10


def test_local_search_finds_a_tour_close_to_the_shortest(direction: EdgeDirection) -> None:
    rng = np.random.default_rng(1)
    points = rng.uniform(0.0, 1.0, (60, 2))
    distances = np.linalg.norm(points[:, None] - points[None], axis=2)
    if direction.is_directed:
        distances *= rng.uniform(1.0, 1.2, distances.shape)
    graph = WeightMatrix.from_dense(distances, 0.0)
    shortest, found = EXACT.solve(graph), LOCAL.solve(graph)
    assert shortest.is_optimal and not found.is_optimal
    assert shortest.length <= found.length <= 1.05 * shortest.length


def test_points_on_a_circle_are_visited_around_it() -> None:
    angles = np.random.default_rng(2).permutation(40) * 2.0 * np.pi / 40
    points = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    distances = np.linalg.norm(points[:, None] - points[None], axis=2)
    tour = LOCAL.solve(WeightMatrix.from_dense(distances, 0.0))
    assert tour.length == pytest.approx(40 * 2.0 * np.sin(np.pi / 40))


def test_results_repeat_with_a_seed() -> None:
    graph = small_graph(np.random.default_rng(3), 40, 1.0, True)
    solver = TravelingSalesmanSolver(
        TourOptimizerConfig.from_implementation(LocalSearchTourOptimizer(2))
    )
    np.testing.assert_array_equal(solver.solve(graph).stops, solver.solve(graph).stops)


def test_exact_search_keeps_its_time_limit() -> None:
    graph = small_graph(np.random.default_rng(4), 60, 1.0, False)
    optimizer = IntegerProgramTourOptimizer(time_limit_seconds=1e-6)
    with pytest.raises(TimeoutError, match="no proof"):
        TravelingSalesmanSolver(TourOptimizerConfig.from_implementation(optimizer)).solve(graph)


def test_rejects_stops_that_make_no_tour() -> None:
    graph = small_graph(np.random.default_rng(5), 5, 1.0, False)
    with pytest.raises(ValueError, match="at least one"):
        LOCAL.solve(graph, np.empty(0, dtype=np.intp))
    with pytest.raises(ValueError, match="distinct"):
        LOCAL.solve(graph, [1, 1])
    with pytest.raises(ValueError, match="start must be one"):
        LOCAL.solve(graph, [1, 2], start=3)
    with pytest.raises(ValueError, match="closed tour"):
        LOCAL.solve(graph, end=3)
    with pytest.raises(ValueError, match="must differ"):
        replace(LOCAL, is_closed=False).solve(graph, start=3, end=3)
