import numpy as np
import pytest

from graph_analysis import (
    EdgeDirection,
    LabeledMatrix,
    NodeLabels,
)
from graph_analysis.algorithms import ComponentFinder, ShortestPathFinder
from graph_analysis.conversion import NetworkxConverter
from graph_analysis.metrics import DegreeCentrality


def test_labeled_matrix_from_edges() -> None:
    labeled = LabeledMatrix.from_edges(
        ["tokyo", "osaka", "nagoya"], ["osaka", "nagoya", "tokyo"], [500.0, 180.0, 350.0]
    )
    assert labeled.labels.labels == ("tokyo", "osaka", "nagoya")
    graph = labeled.adjacency
    assert graph.entries([0], [1]).tolist() == [500.0]
    paths = ShortestPathFinder().find(graph, [labeled.labels.index("tokyo")])
    path = paths.path(labeled.labels.index("tokyo"), labeled.labels.index("nagoya"))
    assert labeled.labels.labels_of(path) == ["tokyo", "osaka", "nagoya"]


def test_labeled_graph_keeps_isolated_labels() -> None:
    labels = NodeLabels(["a", "b", "c", "lonely"])
    labeled = LabeledMatrix.from_edges(
        ["a", "b"], ["b", "c"], direction=EdgeDirection.UNDIRECTED, labels=labels
    )
    components = ComponentFinder().find(labeled.adjacency)
    assert labels.groups(components) == [["a", "b", "c"], ["lonely"]]
    scores = labels.to_dict(DegreeCentrality().compute(labeled.adjacency))
    assert set(scores) == {"a", "b", "c", "lonely"}
    assert scores["lonely"] == 0.0


def test_node_labels_refuse_bad_input() -> None:
    with pytest.raises(ValueError, match="distinct"):
        NodeLabels(["a", "a"])
    labels = NodeLabels(["a", "b"])
    with pytest.raises(ValueError, match="no node is labeled 'z'"):
        labels.indices(["a", "z"])
    with pytest.raises(ValueError, match=r"index must lie in \[0, 2\)"):
        labels.label(2)
    with pytest.raises(ValueError, match="endpoint|labeled"):
        LabeledMatrix.from_edges(["a"], ["z"], labels=labels)


def test_labeled_networkx_round_trip(direction: EdgeDirection) -> None:
    labeled = LabeledMatrix.from_edges(
        [("x", 1), ("y", 2), ("z", 3)],
        [("y", 2), ("z", 3), ("x", 1)],
        [1.5, 2.5, 3.5],
        direction,
        labels=NodeLabels([("x", 1), ("y", 2), ("z", 3), ("w", 4)]),
    )
    converter = NetworkxConverter()
    converted = converter.to_labeled_networkx(labeled)
    assert set(converted.nodes) == {("x", 1), ("y", 2), ("z", 3), ("w", 4)}
    restored = converter.from_labeled_networkx(converted)
    assert restored.labels.labels == labeled.labels.labels
    np.testing.assert_array_equal(restored.adjacency.to_dense(), labeled.adjacency.to_dense())


def test_to_dict_keeps_integer_values() -> None:
    labels = NodeLabels(["a", "b"])
    counts = labels.to_dict(np.array([3, 4]))
    assert counts == {"a": 3, "b": 4}
    assert all(isinstance(value, int) for value in counts.values())


def test_restricted_labeled_matrices() -> None:
    labeled = LabeledMatrix.from_edges(
        ["a", "a", "b", "c"], ["b", "c", "c", "d"], direction=EdgeDirection.UNDIRECTED
    )
    by_label = labeled.restricted(["c", "a", "b"])
    assert by_label.labels.labels == ("c", "a", "b")
    assert by_label.adjacency.edge_count == 3
    by_index = labeled.restricted_to_nodes([3, 2])
    assert by_index.labels.labels == ("d", "c")
    assert by_index.adjacency.entries([0], [1]).tolist() == [1.0]
    with pytest.raises(ValueError, match="no node is labeled"):
        labeled.restricted(["z"])
    with pytest.raises(ValueError, match="distinct"):
        labeled.restricted(["a", "a"])
