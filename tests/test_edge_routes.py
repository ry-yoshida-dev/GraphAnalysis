import heapq

import numpy as np
import pytest
from array_type import IndexArray

from graph_analysis import AdjacencyMatrix, EdgeDirection, WeightMatrix
from graph_analysis.algorithms import (
    EulerianTrailFinder,
    GeneralMatchingMethod,
    RouteInspectionSolver,
)

from .networkx_reference import NetworkxReference
from .random_cases import small_graph


def _walked_edges(graph: AdjacencyMatrix, route: IndexArray) -> list[tuple[int, int]]:
    pairs = np.stack([route[:-1], route[1:]], axis=1)
    if graph.is_symmetric:
        pairs = np.sort(pairs, axis=1)
    return sorted((int(source), int(target)) for source, target in pairs)


def _all_edges(graph: AdjacencyMatrix) -> list[tuple[int, int]]:
    edges = graph.edges()
    return sorted(zip(edges.sources.tolist(), edges.targets.tolist(), strict=True))


def _shortest_inspection(graph: WeightMatrix) -> float | None:
    """Search the pairs of a node and the set of edges walked so far."""
    edges = graph.edges()
    steps = [
        (source, target, weight, 1 << index)
        for index, (source, target, weight) in enumerate(
            zip(edges.sources.tolist(), edges.targets.tolist(), edges.weights.tolist(), strict=True)
        )
    ]
    if graph.is_symmetric:
        steps += [(target, source, weight, bit) for source, target, weight, bit in steps]
    start = min(step[0] for step in steps)
    everything = (1 << edges.edge_count) - 1
    queue = [(0.0, start, 0)]
    settled: set[tuple[int, int]] = set()
    while queue:
        length, node, walked = heapq.heappop(queue)
        if (node, walked) == (start, everything):
            return length
        if (node, walked) in settled:
            continue
        settled.add((node, walked))
        for source, target, weight, bit in steps:
            if source == node:
                heapq.heappush(queue, (length + weight, target, walked | bit))
    return None


def test_trail_uses_every_edge_once(direction: EdgeDirection) -> None:
    rng = np.random.default_rng(0)
    found_count = 0
    for _ in range(150):
        graph = small_graph(rng, int(rng.integers(2, 6)), 0.4, direction.is_directed)
        if graph.edge_count == 0:
            assert EulerianTrailFinder().find(graph).size == 0
        elif NetworkxReference(graph).has_eulerian_path():
            trail = EulerianTrailFinder().find(graph)
            assert _walked_edges(graph, trail) == _all_edges(graph)
            found_count += 1
        else:
            with pytest.raises(ValueError, match="no trail"):
                EulerianTrailFinder().find(graph)
    assert found_count > 20


def test_trail_starts_where_asked() -> None:
    house = AdjacencyMatrix.from_edges(3, [0, 1], [1, 2], EdgeDirection.UNDIRECTED)
    np.testing.assert_array_equal(EulerianTrailFinder().find(house, 2), [2, 1, 0])
    with pytest.raises(ValueError, match="starts at node 1"):
        EulerianTrailFinder().find(house, 1)


@pytest.mark.parametrize("method", list(GeneralMatchingMethod), ids=lambda method: method.name)
def test_inspection_matches_brute_force(
    direction: EdgeDirection, method: GeneralMatchingMethod
) -> None:
    rng = np.random.default_rng(1)
    solver = RouteInspectionSolver(method)
    found_count = 0
    for _ in range(80):
        graph = small_graph(rng, int(rng.integers(2, 6)), 0.5, direction.is_directed)
        if not 0 < graph.edge_count <= 8:
            continue
        shortest = _shortest_inspection(graph)
        if shortest is None:
            with pytest.raises(ValueError, match="no closed walk"):
                solver.solve(graph)
            continue
        inspection = solver.solve(graph)
        route = inspection.route
        assert inspection.length == pytest.approx(shortest)
        assert graph.entries(route[:-1], route[1:]).sum() == pytest.approx(shortest)
        assert route[0] == route[-1]
        assert sorted(set(_walked_edges(graph, route))) == _all_edges(graph)
        found_count += 1
    assert found_count > 10


def test_inspection_rejects_what_it_cannot_walk() -> None:
    path = WeightMatrix.from_edges(4, [0], [1], [-1.0], EdgeDirection.UNDIRECTED)
    with pytest.raises(ValueError, match="non-negative"):
        RouteInspectionSolver().solve(path)
    with pytest.raises(ValueError, match="must have an edge"):
        RouteInspectionSolver().solve(path.to_adjacency(), 3)
