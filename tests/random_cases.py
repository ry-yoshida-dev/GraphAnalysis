"""Small random graphs, which brute force can solve."""

import numpy as np

from graph_analysis import WeightMatrix


def small_graph(
    rng: np.random.Generator,
    node_count: int,
    edge_share: float,
    is_directed: bool,
    lowest: int = 0,
) -> WeightMatrix:
    """Draw whole weights from ``lowest`` to 9, so that zero weights and ties are common."""
    shape = (node_count, node_count)
    weights = rng.integers(lowest, 10, shape).astype(np.float64)
    weights[rng.random(shape) >= edge_share] = np.nan
    if not is_directed:
        weights = np.triu(weights) + np.triu(weights, 1).T
        lower = np.tril_indices(node_count, -1)
        weights[lower] = weights.T[lower]
    return WeightMatrix.from_dense(weights, np.nan)
