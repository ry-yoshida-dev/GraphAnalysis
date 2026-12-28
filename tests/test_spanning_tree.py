import numpy as np
import pytest

from graph_analysis import (
    AdjacencyMatrix,
    EdgeDirection,
    EdgeMergeRule,
    WeightMatrix,
)
from graph_analysis.algorithms import SpanningForestFinder, SpanningTreeObjective

from .networkx_reference import NetworkxReference


@pytest.mark.parametrize("objective", list(SpanningTreeObjective), ids=lambda o: o.name)
def test_matches_networkx_with_zero_and_negative_weights(objective: SpanningTreeObjective) -> None:
    rng = np.random.default_rng(0)
    sources = rng.integers(0, 150, 900)
    targets = rng.integers(0, 150, 900)
    weights = np.round(rng.normal(size=900), 1)
    graph = WeightMatrix.from_edges(
        150, sources, targets, weights, EdgeDirection.UNDIRECTED, EdgeMergeRule.MINIMUM
    )
    expected, component_count = NetworkxReference(graph).spanning_forest_weight(
        objective is SpanningTreeObjective.MAXIMUM
    )
    forest = SpanningForestFinder(objective).find(graph)
    assert forest.edges().weights.sum() == pytest.approx(expected)
    assert forest.edge_count == 150 - component_count


def test_directed_graph_is_refused() -> None:
    with pytest.raises(ValueError, match="undirected"):
        SpanningForestFinder().find(AdjacencyMatrix.from_edges(2, [0], [1]))
