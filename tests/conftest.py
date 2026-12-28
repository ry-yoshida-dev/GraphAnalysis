import platform
import sys

import numpy as np
import pytest

from graph_analysis import (
    AdjacencyMatrix,
    EdgeDirection,
    WeightMatrix,
)


def pytest_configure(config: pytest.Config) -> None:
    # Before NumPy 2.3.1, products of ordinary numbers falsely warn of division by zero,
    # overflow and invalid values with Accelerate on an M4.
    is_apple_silicon = sys.platform == "darwin" and platform.machine() == "arm64"
    if is_apple_silicon and np.lib.NumpyVersion(np.__version__) < "2.3.1":
        config.addinivalue_line("filterwarnings", "ignore:.* encountered in matmul:RuntimeWarning")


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
