from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from parameter_validator import ParameterValidator
from scipy.sparse import csgraph, csr_array

from ....matrix.edges.edge_list import EdgeList
from ....matrix.matrices.adjacency import AdjacencyMatrix
from ....matrix.type_alias import SparseMatrix
from ....node_selection import selected_nodes
from ..method import MaximumFlowMethod
from .result import MaximumFlow

MAXIMUM_CAPACITY = int(np.iinfo(np.int32).max)


@dataclass(frozen=True)
class MaximumFlowSolver:
    """
    Maximum flow and minimum cut between two nodes, with edge weights as capacities.

    SciPy's solvers work on 32-bit integer capacities, which keeps them exact. Scale real
    capacities to integers first, such as by ``1000`` for three decimals.

    Attributes
    ----------
    method : MaximumFlowMethod
        Algorithm to use.
    """

    method: MaximumFlowMethod = MaximumFlowMethod.DINIC

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(MaximumFlowMethod, method=self.method)

    def solve(self, adjacency: AdjacencyMatrix, source: int, sink: int) -> MaximumFlow:
        """
        Compute a maximum flow.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph whose edge weights are non-negative integer capacities. An undirected edge
            carries flow either way up to its capacity.
        source : int
            Node the flow leaves.
        sink : int
            Node the flow enters, other than ``source``.

        Returns
        -------
        MaximumFlow
            The flow and a minimum cut.

        Raises
        ------
        ValueError
            If a node is out of range, the source is the sink, a capacity is negative or
            fractional, or the capacities of an edge and its reverse sum beyond the 32-bit
            range.
        """
        endpoints = selected_nodes([source, sink], adjacency.node_count)
        if endpoints[0] == endpoints[1]:
            raise ValueError("source and sink must differ")
        weights = adjacency.sparse
        data = weights.data
        if data.size > 0 and (data.min() < 0.0 or np.any(data != np.round(data))):
            raise ValueError("capacities must be non-negative integers; scale real ones first")
        # SciPy keeps residual capacities in 32 bits, and the residual capacity of an edge
        # reaches its own capacity plus that of the reverse edge.
        paired = (weights + weights.T).tocsr()
        if paired.nnz > 0 and float(paired.data.max()) > MAXIMUM_CAPACITY:
            raise ValueError(
                f"the capacities of an edge and its reverse must sum to at most "
                f"{MAXIMUM_CAPACITY}; scale the capacities down first"
            )
        # SciPy's flow code asks for writable index buffers, and canonical ones are read-only.
        capacities = csr_array(
            (data.astype(np.int32), weights.indices.copy(), weights.indptr.copy()),
            shape=weights.shape,
        )
        result = csgraph.maximum_flow(
            capacities, int(endpoints[0]), int(endpoints[1]), method=self.method.scipy_code
        )
        net_flow: SparseMatrix = result.flow.astype(np.float64)
        residual: SparseMatrix = csr_array(weights - net_flow)
        residual.data[residual.data <= 0.0] = 0.0
        residual.eliminate_zeros()
        reached = csgraph.breadth_first_order(
            residual, int(endpoints[0]), directed=True, return_predecessors=False
        )
        is_source_side = np.zeros(adjacency.node_count, dtype=np.bool_)
        is_source_side[reached] = True
        positive_flow: SparseMatrix = csr_array(net_flow.multiply(net_flow > 0.0))
        positive_flow.eliminate_zeros()
        return MaximumFlow(
            value=int(result.flow_value),
            flow_matrix=positive_flow,
            is_source_side=is_source_side,
            cut_edges=_cut_edges(adjacency, is_source_side),
        )


def _cut_edges(
    adjacency: AdjacencyMatrix, is_source_side: np.ndarray[tuple[int], np.dtype[np.bool_]]
) -> EdgeList:
    rows, columns = adjacency.row_and_column_indices()
    is_cut = is_source_side[rows] & ~is_source_side[columns]
    return EdgeList(rows[is_cut], columns[is_cut], adjacency.sparse.data[is_cut].copy())
