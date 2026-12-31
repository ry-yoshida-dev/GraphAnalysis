from itertools import combinations, product

import numpy as np
import pytest

from graph_analysis import AdjacencyMatrix, EdgeDirection, WeightMatrix
from graph_analysis.algorithms import (
    ArborescenceFinder,
    ComponentFinder,
    SpanningForestFinder,
    SpanningTreeObjective,
    SteinerTreeMethod,
    SteinerTreeSolver,
)

from .random_cases import small_graph


def _arborescence_weights(graph: WeightMatrix, root: int) -> list[float]:
    """List the weight of every arborescence, from every choice of one edge into each node."""
    weights = graph.to_dense(np.nan)
    others = [node for node in range(graph.node_count) if node != root]
    choices = [
        [parent for parent in range(graph.node_count) if not np.isnan(weights[parent, node])]
        for node in others
    ]
    found: list[float] = []
    for parents in product(*choices):
        before = dict(zip(others, parents, strict=True))
        reached = {root}
        for _ in others:
            reached |= {node for node in others if before[node] in reached}
        if len(reached) == graph.node_count:
            found.append(sum(float(weights[before[node], node]) for node in others))
    return found


@pytest.mark.parametrize("objective", list(SpanningTreeObjective), ids=lambda o: o.name)
def test_arborescence_matches_brute_force(
    objective: SpanningTreeObjective, direction: EdgeDirection
) -> None:
    rng = np.random.default_rng(0)
    best = min if objective is SpanningTreeObjective.MINIMUM else max
    for _ in range(80):
        node_count = int(rng.integers(1, 7))
        edge_share = float(rng.choice([0.4, 0.8]))
        graph = small_graph(rng, node_count, edge_share, direction.is_directed, -4)
        root = int(rng.integers(node_count))
        expected = _arborescence_weights(graph, root)
        if not expected:
            with pytest.raises(ValueError, match="does not reach"):
                ArborescenceFinder(objective).find(graph, root)
            continue
        tree = ArborescenceFinder(objective).find(graph, root)
        _, entered = tree.row_and_column_indices()
        assert tree.sparse.data.sum() == best(expected)
        assert sorted(entered.tolist()) == [node for node in range(node_count) if node != root]


def test_arborescence_of_nested_cycles() -> None:
    # Every node prefers the one after it, so cycles are merged into ever larger ones.
    count = 2000
    nodes = np.arange(count)
    graph = WeightMatrix.from_edges(
        count,
        np.concatenate([(nodes + 1) % count, nodes]),
        np.concatenate([nodes, (nodes + 1) % count]),
        np.concatenate([np.ones(count), np.full(count, 2.0)]),
    )
    tree = ArborescenceFinder().find(graph, 0)
    assert tree.sparse.data.sum() == count - 1


def _lightest_connection(graph: WeightMatrix, terminals: list[int]) -> float:
    others = [node for node in range(graph.node_count) if node not in terminals]
    weights = [np.inf]
    for size in range(len(others) + 1):
        for extra in combinations(others, size):
            part = graph.restricted([*terminals, *extra])
            if ComponentFinder().find(part).count == 1:
                weights.append(float(SpanningForestFinder().find(part).edges().weights.sum()))
    return min(weights)


def test_steiner_trees_match_brute_force() -> None:
    rng = np.random.default_rng(1)
    for _ in range(60):
        node_count = int(rng.integers(1, 8))
        graph = small_graph(rng, node_count, 0.5, False)
        terminals: list[int] = rng.permutation(node_count)[
            : rng.integers(1, node_count + 1)
        ].tolist()
        lightest = _lightest_connection(graph, terminals)
        for method in SteinerTreeMethod:
            solver = SteinerTreeSolver(method)
            if lightest == np.inf:
                with pytest.raises(ValueError, match="not connected"):
                    solver.solve(graph, terminals)
                continue
            tree = solver.solve(graph, terminals)
            edges = tree.edges()
            used = np.union1d(np.concatenate([edges.sources, edges.targets]), terminals)
            assert edges.edge_count == used.size - 1
            assert ComponentFinder().find(tree.restricted(used)).count == 1
            weight = float(edges.weights.sum())
            if method is SteinerTreeMethod.DREYFUS_WAGNER:
                assert weight == lightest
            else:
                assert lightest <= weight <= 2.0 * lightest


def test_steiner_tree_rejects_what_it_cannot_connect() -> None:
    graph = AdjacencyMatrix.from_edges(3, [0], [1], EdgeDirection.UNDIRECTED)
    with pytest.raises(ValueError, match="at least one terminal"):
        SteinerTreeSolver().solve(graph, np.empty(0, dtype=np.intp))
    with pytest.raises(ValueError, match="undirected"):
        SteinerTreeSolver().solve(AdjacencyMatrix.from_edges(2, [0], [1]), [0, 1])
