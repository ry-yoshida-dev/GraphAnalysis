import numpy as np
import pytest

from graph_analysis import (
    AdjacencyMatrix,
    EdgeDirection,
    NodeLabels,
    WeightMatrix,
)
from graph_analysis.algorithms import ComponentFinder, ShortestPathFinder, SpanningForestFinder
from graph_analysis.conversion import NetworkxConverter
from graph_analysis.metrics import DegreeCentrality

NAMES = ("c", "a", "b")


def named_graph() -> WeightMatrix:
    return WeightMatrix.from_edges(3, [0, 1], [1, 2], [1.0, 2.0], labels=NodeLabels(NAMES))


def names(graph: AdjacencyMatrix) -> tuple[object, ...]:
    assert graph.labels is not None
    return graph.labels.labels


def test_edges_between_named_nodes() -> None:
    sources, targets = ["tokyo", "osaka", "nagoya"], ["osaka", "nagoya", "tokyo"]
    labels = NodeLabels.from_edges(sources, targets)
    assert labels.labels == ("tokyo", "osaka", "nagoya")
    graph = WeightMatrix.from_edges(
        3, labels.indices(sources), labels.indices(targets), [500.0, 180.0, 350.0], labels=labels
    )
    assert graph.entries([0], [1]).tolist() == [500.0]
    start, goal = labels.index("tokyo"), labels.index("nagoya")
    path = ShortestPathFinder().find(graph, [start]).path(start, goal)
    assert labels.labels_of(path) == ["tokyo", "osaka", "nagoya"]


def test_results_by_label_keep_isolated_nodes() -> None:
    labels = NodeLabels(["a", "b", "c", "lonely"])
    graph = AdjacencyMatrix.from_edges(4, [0, 1], [1, 2], EdgeDirection.UNDIRECTED, labels)
    assert labels.groups(ComponentFinder().find(graph)) == [["a", "b", "c"], ["lonely"]]
    scores = labels.to_dict(DegreeCentrality().compute(graph))
    assert set(scores) == {"a", "b", "c", "lonely"}
    assert scores["lonely"] == 0.0


def test_matrices_of_the_same_nodes_keep_the_labels() -> None:
    graph = named_graph()
    undirected = graph.symmetrized()
    for derived in (
        graph.transposed(),
        undirected,
        graph.to_adjacency(),
        graph.to_adjacency().symmetrized(),
        graph.without_self_loops(),
        SpanningForestFinder().find(undirected),
    ):
        assert names(derived) == NAMES


def test_a_subgraph_keeps_the_labels_of_its_nodes() -> None:
    graph = named_graph()
    assert graph.labels is not None
    kept = graph.restricted(graph.labels.indices(["b", "a"]))
    assert names(kept) == ("b", "a")
    assert kept.entries([1], [0]).tolist() == [2.0]


def test_labels_are_optional_and_one_per_node() -> None:
    assert AdjacencyMatrix.from_edges(3, [0], [1]).restricted([0, 1]).labels is None
    with pytest.raises(ValueError, match="one label per node"):
        AdjacencyMatrix.from_edges(3, [0], [1], labels=NodeLabels("ab"))
    with pytest.raises(ValueError, match="one label per node"):
        WeightMatrix.from_edges(3, [0], [1], [2.0], labels=NodeLabels("ab"))


def test_node_labels_refuse_bad_input() -> None:
    with pytest.raises(ValueError, match="distinct"):
        NodeLabels(["a", "a"])
    labels = NodeLabels(["a", "b"])
    with pytest.raises(ValueError, match="no node is labeled 'z'"):
        labels.indices(["a", "z"])
    with pytest.raises(ValueError, match=r"index must lie in \[0, 2\)"):
        labels.label(2)


def test_networkx_nodes_are_the_labels(direction: EdgeDirection) -> None:
    labels = NodeLabels([("x", 1), ("y", 2), ("z", 3), ("w", 4)])
    graph = WeightMatrix.from_edges(
        4, [0, 1, 2], [1, 2, 0], [1.5, 2.5, 3.5], direction, labels=labels
    )
    converter = NetworkxConverter()
    converted = converter.to_networkx(graph)
    assert tuple(converted.nodes) == labels.labels
    restored = converter.from_networkx(converted)
    assert names(restored) == labels.labels
    np.testing.assert_array_equal(restored.to_dense(), graph.to_dense())


def test_to_dict_keeps_integer_values() -> None:
    labels = NodeLabels(["a", "b"])
    counts = labels.to_dict(np.array([3, 4]))
    assert counts == {"a": 3, "b": 4}
    assert all(isinstance(value, int) for value in counts.values())
