import numpy as np
import pytest
from scipy.spatial.distance import cdist

from graph_analysis import (
    DegreeMatrix,
    EdgeDirection,
)
from graph_analysis.generators import (
    BarabasiAlbertGraphModel,
    EdgeWeighter,
    EdgeWeighting,
    ErdosRenyiGraphModel,
    KNearestNeighborGraphBuilder,
    MinkowskiDistance,
    NeighborRelation,
    RadiusNeighborGraphBuilder,
    StochasticBlockGraphModel,
)
from graph_analysis.generators.random_graphs.node_pairs import NodePairs
from graph_analysis.generators.random_graphs.pair_sampler import PairSampler


@pytest.mark.parametrize("size", [2, 3, 7, 50])
def test_pair_index_maps_enumerate_every_pair(size: int) -> None:
    unordered = NodePairs(size, is_directed=False)
    rows, columns = unordered.locate(np.arange(unordered.count, dtype=np.int64))
    expected = [(i, j) for i in range(size) for j in range(i + 1, size)]
    assert list(zip(rows.tolist(), columns.tolist(), strict=True)) == expected
    ordered = NodePairs(size, is_directed=True)
    rows, columns = ordered.locate(np.arange(ordered.count, dtype=np.int64))
    expected = [(i, j) for i in range(size) for j in range(size) if i != j]
    assert list(zip(rows.tolist(), columns.tolist(), strict=True)) == expected


def test_upper_triangle_map_at_scale() -> None:
    size = 10**7
    last = size * (size - 1) // 2 - 1
    indices = np.array([0, size - 2, size - 1, last], dtype=np.int64)
    rows, columns = NodePairs(size, is_directed=False).locate(indices)
    assert rows.tolist() == [0, 0, 1, size - 2]
    assert columns.tolist() == [1, size - 1, 2, size - 1]


def test_erdos_renyi_edge_density(direction: EdgeDirection) -> None:
    model = ErdosRenyiGraphModel(2000, 0.01, direction)
    graph = model.generate()
    pairs = 2000 * 1999 / (1 if direction.is_directed else 2)
    expected = pairs * 0.01
    assert abs(graph.edge_count - expected) < 5 * np.sqrt(expected)
    assert graph.self_loop_count == 0
    assert graph.is_symmetric is not direction.is_directed
    assert model.generate().edge_count == graph.edge_count


def test_stochastic_block_model_densities() -> None:
    model = StochasticBlockGraphModel.from_matrix((300, 200), ((0.1, 0.01), (0.01, 0.2)))
    graph = model.generate()
    dense = graph.to_adjacency().to_dense()
    blocks = model.blocks.labels
    inside_first = dense[np.ix_(blocks == 0, blocks == 0)].sum() / (300 * 299)
    between = dense[np.ix_(blocks == 0, blocks == 1)].sum() / (300 * 200)
    inside_second = dense[np.ix_(blocks == 1, blocks == 1)].sum() / (200 * 199)
    assert inside_first == pytest.approx(0.1, rel=0.1)
    assert between == pytest.approx(0.01, rel=0.2)
    assert inside_second == pytest.approx(0.2, rel=0.1)


def test_stochastic_block_model_refuses_asymmetric_probabilities() -> None:
    with pytest.raises(ValueError, match="symmetric"):
        StochasticBlockGraphModel.from_matrix((2, 2), ((0.5, 0.1), (0.2, 0.5)))


def test_barabasi_albert_structure() -> None:
    graph = BarabasiAlbertGraphModel(1000, 3).generate()
    assert graph.edge_count == 3 * (1000 - 3)
    assert graph.self_loop_count == 0
    degrees = DegreeMatrix.from_adjacency(graph).degrees
    assert degrees.min() >= 3
    assert degrees.max() > 30


@pytest.mark.parametrize("relation", list(NeighborRelation))
def test_k_nearest_neighbor_graph_matches_brute_force(relation: NeighborRelation) -> None:
    rng = np.random.default_rng(40)
    points = rng.normal(size=(60, 3))
    k = 4
    distances = cdist(points, points)
    np.fill_diagonal(distances, np.inf)
    neighbors = np.argsort(distances, axis=1)[:, :k]
    is_neighbor = np.zeros((60, 60), dtype=bool)
    is_neighbor[np.repeat(np.arange(60), k), neighbors.ravel()] = True
    expected = {
        NeighborRelation.DIRECTED: is_neighbor,
        NeighborRelation.UNION: is_neighbor | is_neighbor.T,
        NeighborRelation.MUTUAL: is_neighbor & is_neighbor.T,
    }[relation]
    graph = KNearestNeighborGraphBuilder(k, relation).build(points)
    np.testing.assert_array_equal(graph.to_adjacency().to_dense() > 0, expected)
    weights = graph.to_dense()
    np.testing.assert_allclose(weights[expected], distances[expected])
    assert graph.is_symmetric is not (relation is NeighborRelation.DIRECTED)


def test_k_nearest_neighbor_graph_keeps_coinciding_points() -> None:
    points = np.array([[0.0, 0.0], [0.0, 0.0], [5.0, 5.0]])
    graph = KNearestNeighborGraphBuilder(1, NeighborRelation.DIRECTED).build(points)
    assert graph.edge_count == 3
    assert graph.entries([0, 1], [1, 0]).tolist() == [0.0, 0.0]


@pytest.mark.parametrize("p", [1.0, 2.0, np.inf])
def test_radius_graph_matches_brute_force(p: float) -> None:
    rng = np.random.default_rng(41)
    points = rng.uniform(size=(80, 2))
    distances = np.linalg.norm(points[:, np.newaxis] - points[np.newaxis], ord=p, axis=2)
    expected = (distances <= 0.2) & ~np.eye(80, dtype=bool)
    builder = RadiusNeighborGraphBuilder(
        0.2, EdgeWeighter(EdgeWeighting.GAUSSIAN, bandwidth=0.1), MinkowskiDistance(p)
    )
    graph = builder.build(points)
    np.testing.assert_array_equal(graph.to_adjacency().to_dense() > 0, expected)
    np.testing.assert_allclose(
        graph.to_dense()[expected],
        np.exp(-(distances[expected] ** 2) / (2 * 0.1**2)),
    )


def test_neighbor_graph_refuses_too_few_points() -> None:
    with pytest.raises(ValueError, match="below the 3 points"):
        KNearestNeighborGraphBuilder(3).build(np.zeros((3, 2)))


def test_upper_triangle_map_at_the_end_of_huge_ranges() -> None:
    size = 10**9
    pair_count = size * (size - 1) // 2
    indices = np.arange(pair_count - 200_000, pair_count, dtype=np.int64)
    rows, columns = NodePairs(size, is_directed=False).locate(indices)
    assert np.all(rows < columns)
    assert np.all(columns < size)
    offsets = rows * (2 * size - rows - 1) // 2
    np.testing.assert_array_equal(offsets + columns - rows - 1, indices)


@pytest.mark.parametrize("probability", [0.001, 0.3, 0.7, 1.0])
def test_sampled_pairs_are_distinct_and_dense_draws_work(probability: float) -> None:
    indices = PairSampler(np.random.default_rng(42)).sample(100_000, probability)
    assert np.all(np.diff(indices) > 0)
    assert indices.size == 0 or (indices[0] >= 0 and indices[-1] < 100_000)
    expected = 100_000 * probability
    assert abs(indices.size - expected) <= 5 * np.sqrt(expected * (1 - probability)) + 1


def test_stochastic_block_model_without_blocks() -> None:
    assert StochasticBlockGraphModel.from_matrix((), ()).generate().node_count == 0


def test_neighbor_graphs_refuse_points_without_coordinates() -> None:
    with pytest.raises(ValueError, match="D >= 1"):
        KNearestNeighborGraphBuilder(1).build(np.zeros((3, 0)))


def test_edge_weighter_refuses_bandwidth_without_gaussian() -> None:
    with pytest.raises(ValueError, match="only the Gaussian"):
        EdgeWeighter(EdgeWeighting.DISTANCE, bandwidth=1.0)
