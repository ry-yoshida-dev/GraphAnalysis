from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from numpy.typing import ArrayLike
from scipy.sparse import csr_array

from ....matrix.coordinates import coordinate_matrix
from ....matrix.matrices.adjacency import AdjacencyMatrix
from ....matrix.type_alias import SparseMatrix
from ...mathematical_program import LinearProgram, LinearProgramStatus
from .result import MinimumCostFlow

RELATIVE_BALANCE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class MinimumCostFlowSolver:
    """
    Cheapest flow from nodes with a supply to nodes with a demand, with edge weights as costs.

    A linear program, solved by the simplex method of HiGHS, so costs and capacities may be
    real numbers. Whole supplies and capacities give whole flows. To send as much as possible
    from one node to another, ask :class:`MaximumFlowSolver` for the amount first.
    """

    def solve(
        self,
        costs: AdjacencyMatrix,
        supplies: ArrayLike,
        capacities: AdjacencyMatrix | None = None,
    ) -> MinimumCostFlow:
        """
        Compute the cheapest flow.

        Parameters
        ----------
        costs : AdjacencyMatrix
            Graph whose edge weights are the cost of one unit of flow. An undirected edge
            carries flow either way.
        supplies : ArrayLike
            What each node sends out more than it takes in, negative for a demand, with shape
            ``(N,)``. They add up to zero.
        capacities : AdjacencyMatrix | None
            Largest flow on each edge, non-negative, for exactly the edges of ``costs``. An
            undirected edge has its capacity in each direction. ``None`` sets no limit.

        Returns
        -------
        MinimumCostFlow
            The flow.

        Raises
        ------
        ValueError
            If the supplies are not one finite number per node or do not add up to zero, the
            capacities are negative or not on the edges of ``costs``, no flow meets the supplies
            within the capacities, or a cycle of negative cost without capacities makes ever
            cheaper flows.
        """
        supply_array = np.asarray(supplies, dtype=np.float64)
        if supply_array.shape != (costs.node_count,):
            raise ValueError(
                f"supplies must have shape ({costs.node_count},), got {supply_array.shape}"
            )
        if not np.all(np.isfinite(supply_array)):
            raise ValueError("supplies must be finite")
        supplied = float(np.abs(supply_array).sum())
        if abs(float(supply_array.sum())) > RELATIVE_BALANCE_TOLERANCE * supplied:
            raise ValueError(f"supplies must add up to zero, got {supply_array.sum()}")
        limits = self._limits(costs, capacities)
        if costs.stored_count == 0:
            if supplied > 0.0:
                raise ValueError("no flow meets the supplies: the graph has no edges")
            empty = coordinate_matrix([], [], [], costs.shape)
            return MinimumCostFlow(0.0, empty, np.zeros(costs.node_count))
        flow, potentials = self._cheapest_flow(costs, supply_array, limits)
        is_positive = flow > 0.0
        rows, columns = costs.row_and_column_indices()
        return MinimumCostFlow(
            total_cost=float(costs.sparse.data @ flow),
            flow_matrix=coordinate_matrix(
                flow[is_positive], rows[is_positive], columns[is_positive], costs.shape
            ),
            potentials=potentials,
        )

    @staticmethod
    def _limits(costs: AdjacencyMatrix, capacities: AdjacencyMatrix | None) -> Float64Array:
        if capacities is None:
            return np.full(costs.stored_count, np.inf)
        is_same_edges = (
            capacities.shape == costs.shape
            and np.array_equal(capacities.sparse.indptr, costs.sparse.indptr)
            and np.array_equal(capacities.sparse.indices, costs.sparse.indices)
        )
        if not is_same_edges:
            raise ValueError("capacities must be given for exactly the edges of costs")
        if not capacities.is_nonnegative:
            raise ValueError("capacities must be non-negative")
        return np.asarray(capacities.sparse.data, dtype=np.float64)

    @staticmethod
    def _cheapest_flow(
        costs: AdjacencyMatrix, supplies: Float64Array, limits: Float64Array
    ) -> tuple[Float64Array, Float64Array]:
        rows, columns = costs.row_and_column_indices()
        edges = np.arange(costs.stored_count)
        balance: SparseMatrix = csr_array(
            (
                np.concatenate([np.ones(edges.size), -np.ones(edges.size)]),
                (np.concatenate([rows, columns]), np.concatenate([edges, edges])),
            ),
            shape=(costs.node_count, edges.size),
        )
        # HiGHS works to absolute tolerances, so amounts are scaled to about one.
        finite_limits = limits[np.isfinite(limits)]
        amount_scale = (
            max(float(np.abs(supplies).max()), float(finite_limits.max(initial=0.0))) or 1.0
        )
        weights = np.asarray(costs.sparse.data, dtype=np.float64)
        outcome = LinearProgram(
            weights, limits / amount_scale, balance, supplies / amount_scale
        ).minimize()
        if outcome.status is LinearProgramStatus.INFEASIBLE:
            raise ValueError("no flow meets the supplies within the capacities")
        if outcome.status is LinearProgramStatus.UNBOUNDED:
            raise ValueError("a cycle of negative cost has no capacity, so no flow is the cheapest")
        flow = outcome.values * amount_scale
        is_whole = np.array_equal(supplies, np.round(supplies)) and np.array_equal(
            finite_limits, np.round(finite_limits)
        )
        if is_whole:
            # The vertices of this polytope are whole; only rounding errors differ from them.
            flow = np.round(flow)
        return flow, -outcome.prices
