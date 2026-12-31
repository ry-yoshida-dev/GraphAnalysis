import numpy as np
import pytest

from graph_analysis import AdjacencyMatrix, EdgeDirection, WeightMatrix
from graph_analysis.algorithms import (
    GeneralMatcher,
    GeneralMatchingMethod,
    GeneralMatchingObjective,
)

from .random_cases import small_graph


def _matchings(graph: WeightMatrix) -> list[tuple[int, float]]:
    """List the size and weight of every matching."""
    edges = graph.edges()
    found = [(0, 0.0, frozenset[int]())]
    for source, target, weight in zip(
        edges.sources.tolist(), edges.targets.tolist(), edges.weights.tolist(), strict=True
    ):
        if source != target:
            found += [
                (size + 1, total + weight, used | {source, target})
                for size, total, used in found
                if source not in used and target not in used
            ]
    return [(size, total) for size, total, _ in found]


@pytest.mark.parametrize("method", list(GeneralMatchingMethod), ids=lambda method: method.name)
@pytest.mark.parametrize("objective", list(GeneralMatchingObjective), ids=lambda o: o.name)
def test_matches_brute_force(
    objective: GeneralMatchingObjective, method: GeneralMatchingMethod
) -> None:
    rng = np.random.default_rng(0)
    matcher = GeneralMatcher(objective, method)
    for _ in range(30):
        node_count = int(rng.integers(1, 8))
        graph = small_graph(rng, node_count, 0.6, False, -4)
        matchings = _matchings(graph)
        perfect = [total for size, total in matchings if 2 * size == node_count]
        if objective.is_perfect and not perfect:
            with pytest.raises(ValueError, match="no perfect matching"):
                matcher.match(graph)
            continue
        matching = matcher.match(graph)
        lows, highs = matching.pairs()
        assert np.unique(np.concatenate([lows, highs])).size == 2 * matching.size
        assert matching.total_weight == graph.entries(lows, highs).sum()
        match objective:
            case GeneralMatchingObjective.MAXIMUM_CARDINALITY:
                assert matching.size == max(size for size, _ in matchings)
            case GeneralMatchingObjective.MAXIMUM_WEIGHT:
                assert matching.total_weight == max(total for _, total in matchings)
            case GeneralMatchingObjective.MINIMUM_WEIGHT_PERFECT:
                assert matching.total_weight == min(perfect)
            case GeneralMatchingObjective.MAXIMUM_WEIGHT_PERFECT:
                assert matching.total_weight == max(perfect)


def test_odd_cycle_leaves_one_node_alone() -> None:
    cycle = AdjacencyMatrix.from_edges(
        5, [0, 1, 2, 3, 4], [1, 2, 3, 4, 0], EdgeDirection.UNDIRECTED
    )
    matching = GeneralMatcher().match(cycle)
    assert matching.size == 2
    assert np.count_nonzero(matching.partners < 0) == 1


def test_rejects_directed_graphs() -> None:
    with pytest.raises(ValueError, match="undirected"):
        GeneralMatcher().match(AdjacencyMatrix.from_edges(2, [0], [1]))
