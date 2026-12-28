import numpy as np
import pytest
from array_type import Float64Array

from graph_analysis import (
    AdjacencyMatrix,
    EdgeDirection,
    WeightMatrix,
)
from graph_analysis.algorithms import ShortestPathFinder
from graph_analysis.layout import (
    BipartiteLayout,
    CircularLayout,
    ComponentPacker,
    ForceDirectedLayout,
    LayeredLayout,
    Layout,
    SpectralLayout,
    StressLayout,
)

from .conftest import random_graph

UNDIRECTED = EdgeDirection.UNDIRECTED
GENERAL_LAYOUTS: list[Layout] = [
    StressLayout(),
    ForceDirectedLayout(),
    SpectralLayout(),
    CircularLayout(),
    LayeredLayout(),
]


def path_graph(node_count: int, direction: EdgeDirection = UNDIRECTED) -> AdjacencyMatrix:
    nodes = np.arange(node_count)
    return AdjacencyMatrix.from_edges(node_count, nodes[:-1], nodes[1:], direction=direction)


def distances(positions: Float64Array) -> Float64Array:
    offsets = positions[:, np.newaxis] - positions
    return np.asarray(np.linalg.norm(offsets, axis=2), dtype=np.float64)


@pytest.mark.parametrize("layout", GENERAL_LAYOUTS, ids=lambda layout: type(layout).__name__)
@pytest.mark.parametrize("node_count", [0, 1, 2, 3, 40])
def test_places_every_node_reproducibly(
    layout: Layout, node_count: int, direction: EdgeDirection
) -> None:
    # Sparse enough to have several components, isolated nodes and self-loops.
    edge_count = node_count if node_count > 0 else 0
    graph = (
        random_graph(node_count, edge_count, direction, seed=node_count)
        if node_count > 0
        else AdjacencyMatrix.from_edges(0, [], [], direction=direction)
    )
    positions = layout.compute(graph)
    assert positions.shape == (node_count, 2)
    assert positions.dtype == np.float64
    assert np.all(np.isfinite(positions))
    np.testing.assert_array_equal(positions, layout.compute(graph))


def test_stress_draws_a_path_as_a_straight_line() -> None:
    graph = path_graph(8)
    drawn = distances(StressLayout(tolerance=0.0, max_iterations=2000).compute(graph))
    np.testing.assert_allclose(drawn, ShortestPathFinder().find(graph).distances, atol=1e-2)


def test_stress_uses_weights_as_lengths() -> None:
    graph = WeightMatrix.from_edges(3, [0, 1], [1, 2], [2.0, 5.0], UNDIRECTED)
    drawn = distances(StressLayout(is_weighted=True, tolerance=0.0).compute(graph))
    np.testing.assert_allclose([drawn[0, 1], drawn[1, 2]], [2.0, 5.0], atol=1e-2)


def test_stress_separates_nodes_with_equal_distances() -> None:
    star = AdjacencyMatrix.from_edges(13, np.zeros(12, dtype=np.intp), np.arange(1, 13), UNDIRECTED)
    drawn = distances(StressLayout().compute(star)) + np.eye(13)
    assert drawn.min() > 0.2


@pytest.mark.parametrize("weight", [0.0, -1.0])
def test_layouts_refuse_weights_they_cannot_use(weight: float) -> None:
    graph = WeightMatrix.from_edges(3, [0, 1], [1, 2], [1.0, weight], UNDIRECTED)
    with pytest.raises(ValueError, match="positive"):
        StressLayout(is_weighted=True).compute(graph)
    with pytest.raises(ValueError, match="positive"):
        ForceDirectedLayout().compute(graph)
    assert np.all(np.isfinite(StressLayout().compute(graph)))


def test_spectral_refuses_negative_weights() -> None:
    graph = WeightMatrix.from_edges(3, [0, 1], [1, 2], [1.0, -1.0], UNDIRECTED)
    with pytest.raises(ValueError, match="non-negative"):
        SpectralLayout().compute(graph)


def test_spectral_orders_a_path() -> None:
    x = SpectralLayout().compute(path_graph(10))[:, 0]
    assert np.all(np.diff(x) > 0.0) or np.all(np.diff(x) < 0.0)


def test_components_do_not_overlap() -> None:
    sizes = [5, 1, 3, 1, 4]
    starts = np.cumsum([0, *sizes]).astype(np.intp)
    # Consecutive nodes are joined, except across the end of a component.
    sources = np.setdiff1d(np.arange(int(starts[-1])), starts[1:] - 1)
    graph = AdjacencyMatrix.from_edges(int(starts[-1]), sources, sources + 1, UNDIRECTED)

    def unit_square(part: AdjacencyMatrix) -> Float64Array:
        rng = np.random.default_rng(part.node_count)
        return rng.uniform(-1.0, 1.0, (part.node_count, 2))

    positions = ComponentPacker(gap=0.5).compute(graph, unit_square)
    boxes = [
        (positions[a:b].min(axis=0), positions[a:b].max(axis=0))
        for a, b in zip(starts, starts[1:], strict=False)
    ]
    for i, (low, high) in enumerate(boxes):
        for other_low, other_high in boxes[i + 1 :]:
            separation = np.maximum(other_low - high, low - other_high)
            assert separation.max() >= 0.5 - 1e-9


def test_circular_spaces_nodes_evenly() -> None:
    positions = CircularLayout(start_angle=0.0, is_clockwise=False).compute(path_graph(4))
    radius = 4 / (2 * np.pi)
    np.testing.assert_allclose(positions / radius, [[1, 0], [0, 1], [-1, 0], [0, -1]], atol=1e-12)


def test_layered_edges_point_down_or_right() -> None:
    # The edge 0 -> 3 spans two layers, which adds a bend that must not become a node.
    graph = AdjacencyMatrix.from_edges(
        4, [0, 1, 2, 0], [1, 2, 3, 3], direction=EdgeDirection.DIRECTED
    )
    edges = graph.edges()
    down = LayeredLayout(layer_gap=2.0).compute(graph)
    np.testing.assert_allclose(down[:, 1], [0.0, -2.0, -4.0, -6.0])
    right = LayeredLayout(is_horizontal=True).compute(graph)
    assert np.all(right[edges.targets, 0] > right[edges.sources, 0])


def test_bipartite_separates_the_sides_without_crossings() -> None:
    # A matching drawn in index order would cross everywhere.
    graph = AdjacencyMatrix.from_edges(6, [0, 1, 2], [5, 4, 3], UNDIRECTED)
    positions = BipartiteLayout().compute(graph)
    np.testing.assert_array_equal(positions[:, 0] > 0.0, [False] * 3 + [True] * 3)
    np.testing.assert_allclose(positions[[0, 1, 2], 1], positions[[5, 4, 3], 1])


def test_bipartite_refuses_an_odd_cycle() -> None:
    triangle = AdjacencyMatrix.from_edges(3, [0, 1, 2], [1, 2, 0], UNDIRECTED)
    with pytest.raises(ValueError, match="bipartite"):
        BipartiteLayout().compute(triangle)
    assert BipartiteLayout().compute(AdjacencyMatrix.from_edges(0, [], [])).shape == (0, 2)
