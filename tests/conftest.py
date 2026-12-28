import numpy as np
import pytest

from graph_analysis import (
    AdjacencyMatrix,
    EdgeDirection,
    WeightMatrix,
)


def random_graph(
    node_count: int,
    edge_count: int,
    direction: EdgeDirection,
    seed: int,
    low: float = 0.5,
    high: float = 3.0,
) -> AdjacencyMatrix:
    rng = np.random.default_rng(seed)
    sources = rng.integers(0, node_count, edge_count)
    targets = rng.integers(0, node_count, edge_count)
    weights = rng.uniform(low, high, edge_count)
    return WeightMatrix.from_edges(node_count, sources, targets, weights, direction)


@pytest.fixture(params=list(EdgeDirection), ids=lambda direction: direction.name)
def direction(request: pytest.FixtureRequest) -> EdgeDirection:
    value: EdgeDirection = request.param
    return value
