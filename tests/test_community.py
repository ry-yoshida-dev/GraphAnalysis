import numpy as np
import pytest

from graph_analysis import (
    AdjacencyMatrix,
    EdgeDirection,
    NodeLabels,
    WeightMatrix,
)
from graph_analysis.algorithms import (
    CommunityDetectionConfig,
    CommunityDetectionMethod,
    LeidenCommunityDetector,
    LeidenObjective,
    NodePartition,
)
from graph_analysis.generators import StochasticBlockGraphModel
from graph_analysis.metrics import Modularity

from .conftest import random_graph
from .networkx_reference import NetworkxReference


@pytest.mark.parametrize("method", list(CommunityDetectionMethod))
def test_detection_recovers_planted_communities(
    method: CommunityDetectionMethod, direction: EdgeDirection
) -> None:
    inside, between = 0.3, 0.01
    probabilities = tuple(tuple(inside if a == b else between for b in range(4)) for a in range(4))
    model = StochasticBlockGraphModel.from_matrix(
        (30, 30, 30, 30), probabilities, direction, random_seed=20
    )
    partition = CommunityDetectionConfig(method).build().detect(model.generate())
    np.testing.assert_array_equal(partition.labels, model.blocks.labels)


def test_detection_is_reproducible() -> None:
    graph = random_graph(200, 600, EdgeDirection.UNDIRECTED, seed=21)
    first = LeidenCommunityDetector().detect(graph)
    second = LeidenCommunityDetector().detect(graph)
    np.testing.assert_array_equal(first.labels, second.labels)


def test_cpm_resolution_splits_more() -> None:
    graph = random_graph(200, 800, EdgeDirection.UNDIRECTED, seed=22)
    coarse = LeidenCommunityDetector(
        LeidenObjective.CPM, resolution=0.01, is_weighted=False
    ).detect(graph)
    fine = LeidenCommunityDetector(LeidenObjective.CPM, resolution=0.5, is_weighted=False).detect(
        graph
    )
    assert fine.count > coarse.count


@pytest.mark.parametrize("method", list(CommunityDetectionMethod))
def test_detection_refuses_negative_weights(method: CommunityDetectionMethod) -> None:
    graph = WeightMatrix.from_edges(3, [0, 1], [1, 2], [1.0, -1.0])
    with pytest.raises(ValueError, match="non-negative"):
        CommunityDetectionConfig(method).build().detect(graph)


@pytest.mark.parametrize("resolution", [0.5, 1.0, 2.0])
def test_modularity_matches_networkx(direction: EdgeDirection, resolution: float) -> None:
    graph = random_graph(60, 240, direction, seed=23)
    rng = np.random.default_rng(24)
    labels = rng.integers(0, 5, graph.node_count)
    partition = NodePartition.from_labels(labels)
    expected = NetworkxReference(graph).modularity(labels.tolist(), resolution)
    assert Modularity(resolution).compute(graph, partition) == pytest.approx(expected, abs=1e-12)


def test_modularity_with_self_loops(direction: EdgeDirection) -> None:
    graph = AdjacencyMatrix.from_edges(
        4, [0, 0, 1, 2, 3, 2], [0, 1, 2, 3, 3, 0], direction=direction
    )
    labels = [0, 0, 1, 1]
    expected = NetworkxReference(graph).modularity(labels, 1.0)
    partition = NodePartition.from_labels(labels)
    assert Modularity().compute(graph, partition) == pytest.approx(expected, abs=1e-12)


def test_partition_from_labels_numbers_by_first_appearance() -> None:
    partition = NodePartition.from_labels([7, 3, 7, 9, 3])
    np.testing.assert_array_equal(partition.labels, [0, 1, 0, 2, 1])
    assert partition.count == 3


def test_modularity_without_edge_weight_is_zero(direction: EdgeDirection) -> None:
    graph = WeightMatrix.from_edges(3, [0, 1], [1, 2], [0.0, 0.0], direction)
    assert Modularity().compute(graph, NodePartition.from_labels([0, 0, 1])) == 0.0


def test_partition_all_members() -> None:
    partition = NodePartition.from_labels([2, 0, 2, 1, 0])
    members = [group.tolist() for group in partition.all_members()]
    assert members == [[0, 2], [1, 4], [3]]


def test_partition_lists_as_many_groups_as_it_has() -> None:
    empty = NodePartition.from_labels([])
    assert empty.count == 0
    assert empty.all_members() == []
    assert NodeLabels([]).groups(empty) == []
    # Groups without nodes still count.
    partition = NodePartition(np.array([1], dtype=np.intp), 3)
    assert [group.tolist() for group in partition.all_members()] == [[], [0], []]
