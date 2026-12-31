from itertools import combinations, product

import numpy as np
import pytest
from array_type import BoolArray

from graph_analysis import AdjacencyMatrix, EdgeDirection
from graph_analysis.algorithms import (
    IndependentSetSolver,
    MaximumCliqueFinder,
    NodeColorer,
    NodeColoringMethod,
)

from .conftest import random_graph
from .random_cases import small_graph


def _subsets(node_count: int) -> list[list[int]]:
    return [
        list(nodes)
        for size in range(node_count + 1)
        for nodes in combinations(range(node_count), size)
    ]


def _joined(graph: AdjacencyMatrix) -> BoolArray:
    return graph.without_self_loops().to_dense() > 0.0


def test_clique_and_independent_set_match_brute_force() -> None:
    rng = np.random.default_rng(0)
    for _ in range(60):
        node_count = int(rng.integers(1, 9))
        graph = small_graph(rng, node_count, float(rng.choice([0.3, 0.6, 0.9])), False)
        is_joined = _joined(graph)
        subsets = _subsets(node_count)
        clique = MaximumCliqueFinder().find(graph)
        joined_counts = {
            len(nodes)
            for nodes in subsets
            if is_joined[np.ix_(nodes, nodes)].sum() == len(nodes) * (len(nodes) - 1)
        }
        assert clique.size == max(joined_counts)
        assert is_joined[np.ix_(clique, clique)].sum() == clique.size * (clique.size - 1)
        free = [nodes for nodes in subsets if not is_joined[np.ix_(nodes, nodes)].any()]
        weights = rng.integers(-3, 10, node_count).astype(np.float64)
        heaviest = IndependentSetSolver().solve(graph, weights)
        assert heaviest.tolist() in free
        assert weights[heaviest].sum() == max(weights[nodes].sum() for nodes in free)
        assert IndependentSetSolver().solve(graph).size == max(map(len, free))


def test_clique_in_a_large_sparse_graph() -> None:
    graph = random_graph(3000, 9000, EdgeDirection.UNDIRECTED, 1)
    planted = np.arange(100, 108)
    lows, highs = np.triu_indices(planted.size, 1)
    edges = graph.edges()
    joined = AdjacencyMatrix.from_edges(
        3000,
        np.concatenate([edges.sources, planted[lows]]),
        np.concatenate([edges.targets, planted[highs]]),
        EdgeDirection.UNDIRECTED,
    )
    np.testing.assert_array_equal(MaximumCliqueFinder().find(joined), planted)


def test_colorings_match_brute_force() -> None:
    rng = np.random.default_rng(2)
    for _ in range(40):
        node_count = int(rng.integers(1, 7))
        graph = small_graph(rng, node_count, 0.6, False).without_self_loops()
        edges = graph.edges()
        fewest = min(
            len(set(colors))
            for colors in product(range(node_count), repeat=node_count)
            if not np.any(np.array(colors)[edges.sources] == np.array(colors)[edges.targets])
        )
        for method in NodeColoringMethod:
            coloring = NodeColorer(method).color(graph)
            assert not np.any(coloring.labels[edges.sources] == coloring.labels[edges.targets])
            assert coloring.count >= fewest
        assert NodeColorer(NodeColoringMethod.INTEGER_PROGRAM).color(graph).count == fewest


def test_exact_coloring_beats_the_clique_bound_where_it_must() -> None:
    # Groetzsch's graph has no triangle but needs four colors.
    cycle = [(node, (node + 1) % 5) for node in range(5)]
    copies = [(5 + node, other) for a, b in cycle for node, other in ((a, b), (b, a))]
    pairs = np.array([*cycle, *copies, *((5 + node, 10) for node in range(5))])
    graph = AdjacencyMatrix.from_edges(11, pairs[:, 0], pairs[:, 1], EdgeDirection.UNDIRECTED)
    assert MaximumCliqueFinder().find(graph).size == 2
    assert NodeColorer(NodeColoringMethod.INTEGER_PROGRAM).color(graph).count == 4


def test_rejects_graphs_they_do_not_define() -> None:
    directed = AdjacencyMatrix.from_edges(2, [0], [1])
    with pytest.raises(ValueError, match="undirected"):
        MaximumCliqueFinder().find(directed)
    with pytest.raises(ValueError, match="undirected"):
        IndependentSetSolver().solve(directed)
    with pytest.raises(ValueError, match="undirected"):
        NodeColorer().color(directed)
    with pytest.raises(ValueError, match="edge to itself"):
        NodeColorer().color(AdjacencyMatrix.from_edges(1, [0], [0]))
    with pytest.raises(ValueError, match="one per node"):
        IndependentSetSolver().solve(directed.symmetrized(), [1.0])
