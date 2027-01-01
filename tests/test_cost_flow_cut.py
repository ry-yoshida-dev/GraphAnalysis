import numpy as np
import pytest
from array_type import IntegerArray

from graph_analysis import EdgeDirection, WeightMatrix
from graph_analysis.algorithms import GlobalCutMethod, GlobalCutSolver, MinimumCostFlowSolver

from .networkx_reference import NetworkxReference
from .random_cases import small_graph


def _with_weights(graph: WeightMatrix, weights: IntegerArray) -> WeightMatrix:
    rows, columns = graph.row_and_column_indices()
    return WeightMatrix.from_edges(graph.node_count, rows, columns, weights)


def test_minimum_cost_flow_matches_networkx() -> None:
    rng = np.random.default_rng(0)
    feasible_count = 0
    for _ in range(80):
        node_count = int(rng.integers(3, 9))
        graph = small_graph(rng, node_count, 0.6, True, -2)
        capacities = _with_weights(graph, rng.integers(0, 9, graph.stored_count))
        supplies = rng.integers(-3, 4, node_count)
        supplies[-1] -= supplies.sum()
        expected = NetworkxReference(graph).minimum_cost_flow(supplies, capacities)
        if expected is None:
            with pytest.raises(ValueError, match="no flow meets"):
                MinimumCostFlowSolver().solve(graph, supplies, capacities)
            continue
        result = MinimumCostFlowSolver().solve(graph, supplies, capacities)
        flow = result.flow_matrix.toarray()
        assert result.total_cost == pytest.approx(expected)
        np.testing.assert_array_equal(flow.sum(axis=1) - flow.sum(axis=0), supplies)
        rows, columns = graph.row_and_column_indices()
        flows = flow[rows, columns]
        assert np.all(flows <= capacities.sparse.data)
        # Complementary slackness, which proves the flow optimal without a reference.
        prices = result.potentials
        reduced_costs = graph.sparse.data + prices[rows] - prices[columns]
        assert np.all(reduced_costs[flows < capacities.sparse.data] > -1e-9)
        assert np.all(reduced_costs[flows > 0.0] < 1e-9)
        feasible_count += 1
    assert feasible_count > 20


def test_minimum_cost_flow_takes_real_amounts_without_capacities() -> None:
    graph = WeightMatrix.from_edges(3, [0, 1, 0], [1, 2, 2], [1.0, 1.0, 2.5])
    result = MinimumCostFlowSolver().solve(graph, [1.5, 0.0, -1.5])
    assert result.total_cost == pytest.approx(3.0)


def test_minimum_cost_flow_rejects_unsolvable_problems() -> None:
    cycle = WeightMatrix.from_edges(3, [0, 1, 2], [1, 2, 0], [-1.0, -1.0, -1.0])
    solver = MinimumCostFlowSolver()
    with pytest.raises(ValueError, match="negative cost"):
        solver.solve(cycle, [0, 0, 0])
    with pytest.raises(ValueError, match="add up to zero"):
        solver.solve(cycle, [1, 0, 0])
    with pytest.raises(ValueError, match="shape"):
        solver.solve(cycle, [1, -1])
    with pytest.raises(ValueError, match="exactly the edges"):
        solver.solve(cycle, [0, 0, 0], cycle.transposed())
    with pytest.raises(ValueError, match="non-negative"):
        solver.solve(cycle, [0, 0, 0], cycle)
    with pytest.raises(ValueError, match="no edges"):
        solver.solve(WeightMatrix.from_edges(2, [], [], []), [0.25, -0.25])


@pytest.mark.parametrize("method", list(GlobalCutMethod), ids=lambda method: method.name)
def test_global_cut_matches_brute_force(method: GlobalCutMethod) -> None:
    rng = np.random.default_rng(1)
    for _ in range(40):
        node_count = int(rng.integers(2, 9))
        graph = small_graph(rng, node_count, float(rng.choice([0.4, 1.0])), False)
        dense = graph.to_dense()
        sides = [
            np.array([True, *(bits >> node & 1 for node in range(node_count - 1))], dtype=np.bool_)
            for bits in range(2 ** (node_count - 1) - 1)
        ]
        lightest = min(float(dense[side][:, ~side].sum()) for side in sides)
        cut = GlobalCutSolver(method).solve(graph)
        side = cut.is_first_side
        assert side[0] and not side.all()
        assert cut.value == dense[side][:, ~side].sum() == lightest
        assert cut.value == cut.cut_edges.weights.sum()


def test_global_cut_rejects_graphs_it_does_not_define() -> None:
    with pytest.raises(ValueError, match="undirected"):
        GlobalCutSolver().solve(WeightMatrix.from_edges(2, [0], [1], [1.0]))
    with pytest.raises(ValueError, match="two nodes"):
        GlobalCutSolver().solve(WeightMatrix.from_edges(1, [], [], []))
    with pytest.raises(ValueError, match="non-negative"):
        GlobalCutSolver().solve(
            WeightMatrix.from_edges(2, [0], [1], [-1.0], EdgeDirection.UNDIRECTED)
        )
