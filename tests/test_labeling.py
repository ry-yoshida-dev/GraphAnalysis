import itertools
from dataclasses import dataclass
from typing import override

import numpy as np
import pytest
from array_type import FloatArray, IndexArray

from graph_analysis import (
    AdjacencyMatrix,
    EdgeDirection,
    WeightMatrix,
)
from graph_analysis.algorithms import (
    AlphaExpansion,
    LabelCosts,
    PairwiseCost,
    PottsCost,
    TerminalCutSolver,
)

from .conftest import random_graph


def potts_energy(graph: AdjacencyMatrix, costs: np.ndarray, labels: np.ndarray) -> float:
    edges = graph.edges()
    is_pair = edges.sources != edges.targets
    is_cut = labels[edges.sources[is_pair]] != labels[edges.targets[is_pair]]
    data = costs[np.arange(len(labels)), labels]
    return float(np.sum(data) + np.sum(edges.weights[is_pair][is_cut]))


@dataclass(frozen=True, eq=False)
class TruncatedLinearCost(PairwiseCost):
    weights: FloatArray
    limit: int

    @override
    def costs(
        self, edges: IndexArray, first_labels: IndexArray, second_labels: IndexArray
    ) -> FloatArray:
        distances = np.minimum(np.abs(first_labels - second_labels), self.limit)
        return self.weights[edges] * distances


def pairwise_energy(
    graph: AdjacencyMatrix, costs: np.ndarray, labels: np.ndarray, pairwise: PairwiseCost
) -> float:
    edges = graph.edges()
    is_pair = edges.sources != edges.targets
    first, second = edges.sources[is_pair], edges.targets[is_pair]
    data = costs[np.arange(len(labels)), labels]
    terms = pairwise.costs(np.arange(len(first)), labels[first], labels[second])
    return float(np.sum(data) + np.sum(terms))


def cut_capacity(
    graph: AdjacencyMatrix, sources: np.ndarray, sinks: np.ndarray, is_source: np.ndarray
) -> float:
    rows, columns = graph.row_and_column_indices()
    crossing = is_source[rows] & ~is_source[columns]
    weights = graph.sparse.data
    return float(np.sum(sources[~is_source]) + np.sum(sinks[is_source]) + np.sum(weights[crossing]))


def test_terminal_cut_matches_brute_force(direction: EdgeDirection) -> None:
    rng = np.random.default_rng(3)
    for seed in range(5):
        graph = random_graph(8, 20, direction, seed)
        sources = rng.uniform(0.0, 3.0, 8)
        sinks = rng.uniform(0.0, 3.0, 8)
        cut = TerminalCutSolver().solve(graph, sources, sinks)
        best = min(
            cut_capacity(graph, sources, sinks, np.array(sides, dtype=np.bool_))
            for sides in itertools.product([False, True], repeat=8)
        )
        assert cut_capacity(graph, sources, sinks, cut.is_source_side) == pytest.approx(
            best, rel=1e-6
        )
        assert cut.value == pytest.approx(best, rel=1e-6, abs=1e-6)
        np.testing.assert_array_equal(cut.is_sink_side, ~cut.is_source_side)


def test_terminal_cut_validation() -> None:
    graph = WeightMatrix.from_edges(2, [0], [1], [1.0])
    with pytest.raises(ValueError, match="shape"):
        _ = TerminalCutSolver().solve(graph, [1.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="non-negative"):
        _ = TerminalCutSolver().solve(graph, [-1.0, 0.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="positive capacity"):
        _ = TerminalCutSolver().solve(graph, [0.0, 0.0], [0.0, 0.0])


def test_alpha_expansion_is_within_twice_the_optimum() -> None:
    rng = np.random.default_rng(7)
    for seed in range(6):
        graph = random_graph(7, 14, EdgeDirection.UNDIRECTED, seed, 0.2, 1.5)
        costs = rng.uniform(0.0, 2.0, (7, 3))
        result = AlphaExpansion(cycle_tolerance=0.0).solve(graph, LabelCosts.from_dense(costs))
        optimum = min(
            potts_energy(graph, costs, np.array(labels))
            for labels in itertools.product(range(3), repeat=7)
        )
        assert result.energy == pytest.approx(potts_energy(graph, costs, result.labels))
        assert optimum - 1e-9 <= result.energy <= 2.0 * optimum + 1e-9
        # No single expansion improves the result.
        for label in range(3):
            for switched in itertools.product([False, True], repeat=7):
                moved = np.where(np.array(switched), label, result.labels)
                assert potts_energy(graph, costs, moved) >= result.energy - 1e-6


def test_alpha_expansion_minimizes_a_metric(direction: EdgeDirection) -> None:
    rng = np.random.default_rng(11)
    for seed in range(4):
        graph = random_graph(6, 12, direction, seed, 0.2, 1.5)
        edges = graph.edges()
        is_pair = edges.sources != edges.targets
        pairwise = TruncatedLinearCost(np.asarray(edges.weights[is_pair]), limit=2)
        costs = rng.uniform(0.0, 3.0, (6, 4))
        result = AlphaExpansion(cycle_tolerance=0.0).solve(
            graph, LabelCosts.from_dense(costs), pairwise=pairwise
        )
        optimum = min(
            pairwise_energy(graph, costs, np.array(labels), pairwise)
            for labels in itertools.product(range(4), repeat=6)
        )
        assert result.energy == pytest.approx(
            pairwise_energy(graph, costs, result.labels, pairwise)
        )
        # The truncated linear metric has distances 1 and 2: within 2 * 2 of the optimum.
        assert optimum - 1e-9 <= result.energy <= 4.0 * optimum + 1e-9
        # Every move is an exact minimum cut for a metric, so none improves the result.
        for label in range(4):
            for switched in itertools.product([False, True], repeat=6):
                moved = np.where(np.array(switched), label, result.labels)
                assert pairwise_energy(graph, costs, moved, pairwise) >= result.energy - 1e-6


def test_potts_cost_equals_the_default() -> None:
    rng = np.random.default_rng(5)
    graph = random_graph(30, 80, EdgeDirection.UNDIRECTED, 2, 0.2, 1.5)
    edges = graph.edges()
    is_pair = edges.sources != edges.targets
    costs = LabelCosts.from_dense(rng.uniform(0.0, 2.0, (30, 4)))
    expansion = AlphaExpansion(cycle_tolerance=0.0)
    default = expansion.solve(graph, costs)
    potts = expansion.solve(graph, costs, pairwise=PottsCost(np.asarray(edges.weights[is_pair])))
    np.testing.assert_array_equal(potts.labels, default.labels)
    assert potts.energy == pytest.approx(default.energy)


def test_alpha_expansion_denoises_a_grid() -> None:
    rng = np.random.default_rng(0)
    side = 40
    truth = (np.arange(side)[:, None] // 10 + np.arange(side)[None, :] // 20) % 3
    noisy = np.where(rng.random((side, side)) < 0.25, rng.integers(0, 3, (side, side)), truth)
    costs = np.where(np.arange(3)[None, :] == noisy.reshape(-1, 1), 0.0, 1.0)
    index = np.arange(side * side).reshape(side, side)
    sources = np.concatenate([index[:, :-1].ravel(), index[:-1].ravel()])
    targets = np.concatenate([index[:, 1:].ravel(), index[1:].ravel()])
    graph = WeightMatrix.from_edges(
        side * side, sources, targets, np.full(len(sources), 0.6), EdgeDirection.UNDIRECTED
    )
    result = AlphaExpansion().solve(graph, LabelCosts.from_dense(costs))
    noisy_errors = np.count_nonzero(noisy.ravel() != truth.ravel())
    errors = np.count_nonzero(result.labels != truth.ravel())
    assert errors < 0.1 * noisy_errors


def test_nodes_without_labels_stay_unlabeled() -> None:
    graph = WeightMatrix.from_edges(3, [0, 1], [1, 2], [5.0, 5.0], EdgeDirection.UNDIRECTED)
    costs = LabelCosts(np.array([0, 0, 2]), np.array([0, 1, 1]), np.array([0.0, 1.0, 0.0]), 3, 2)
    result = AlphaExpansion().solve(graph, costs)
    np.testing.assert_array_equal(result.labels, [0, -1, 1])
    assert result.energy == pytest.approx(10.0)


def test_label_costs() -> None:
    costs = LabelCosts.from_dense([[1.0, np.inf, 0.5], [np.inf, np.inf, np.inf], [2.0, 2.0, 3.0]])
    np.testing.assert_array_equal(costs.minimum_labels(), [2, -1, 0])
    np.testing.assert_array_equal(costs.label_starts, [0, 2, 3, 5])
    np.testing.assert_allclose(costs.costs_of(np.array([0, -1, 1])), [1.0, 0.0, 2.0])
    for array in (costs.nodes, costs.labels, costs.costs):
        assert not array.flags.writeable
    with pytest.raises(ValueError, match="one of its labels"):
        _ = costs.costs_of(np.array([1, -1, 1]))
    with pytest.raises(ValueError, match="once"):
        _ = LabelCosts(np.array([0, 0]), np.array([1, 1]), np.array([0.0, 1.0]), 1, 2)
    with pytest.raises(ValueError, match="finite"):
        _ = LabelCosts(np.array([0]), np.array([0]), np.array([np.nan]), 1, 1)
    with pytest.raises(ValueError, match="positive infinity"):
        _ = LabelCosts.from_dense([[-np.inf]])
    with pytest.raises(ValueError, match="non-negative"):
        _ = AlphaExpansion(max_cycles=-1)
