from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator

from ....matrix.matrices.adjacency import AdjacencyMatrix
from ....matrix.matrices.weight import WeightMatrix
from ..maximum_flow.solver import MaximumFlowSolver
from ..method import MaximumFlowMethod
from .result import TerminalCut

FLOW_LIMIT = 2**30
"""Largest total flow after scaling; an edge and its reverse stay within 32 bits."""


@dataclass(frozen=True)
class TerminalCutSolver:
    """
    Minimum cut of a graph whose nodes also connect to a source and a sink terminal.

    This is the s-t graph of energy minimization by graph cuts (Kolmogorov and Zabih,
    2004): edge weights are real capacities between nodes, and every node has a
    capacity from the source and one to the sink. Capacities are scaled so that the
    largest possible flow is ``2**30`` and rounded, for the exact integer maximum flow
    of :class:`MaximumFlowSolver`. Every edge between nodes keeps at least one unit, a
    negligible capacity that keeps the cut unique where capacities vanish. The cut is
    the one with the smallest source side.

    Attributes
    ----------
    method : MaximumFlowMethod
        Maximum flow algorithm.
    """

    method: MaximumFlowMethod = MaximumFlowMethod.DINIC

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(MaximumFlowMethod, method=self.method)

    def solve(
        self, adjacency: AdjacencyMatrix, source_capacities: ArrayLike, sink_capacities: ArrayLike
    ) -> TerminalCut:
        """
        Compute a minimum cut.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph whose edge weights are non-negative real capacities. An undirected edge
            carries flow either way up to its capacity.
        source_capacities : ArrayLike
            Capacity from the source to every node, with shape ``(N,)``.
        sink_capacities : ArrayLike
            Capacity from every node to the sink, with shape ``(N,)``.

        Returns
        -------
        TerminalCut
            The cut and its capacity.

        Raises
        ------
        ValueError
            If a capacity is negative or not finite, a terminal array has the wrong
            shape, or the terminal capacities are all zero.
        """
        count = adjacency.node_count
        sources: FloatArray = np.asarray(source_capacities, dtype=np.float64)
        sinks: FloatArray = np.asarray(sink_capacities, dtype=np.float64)
        if sources.shape != (count,) or sinks.shape != (count,):
            raise ValueError(f"terminal capacities must have shape ({count},)")
        weights = adjacency.sparse.data
        terminals = np.concatenate([sources, sinks])
        if not (np.all(np.isfinite(terminals)) and np.all(np.isfinite(weights))):
            raise ValueError("capacities must be finite")
        if np.any(terminals < 0.0) or np.any(weights < 0.0):
            raise ValueError("capacities must be non-negative")
        total = max(float(np.sum(sources)), float(np.sum(sinks)))
        if not total > 0.0:
            raise ValueError("the terminals need positive capacity")
        rows, columns = adjacency.row_and_column_indices()
        source, sink = count, count + 1
        nodes = np.arange(count, dtype=np.intp)
        scale = FLOW_LIMIT / total
        edges = np.maximum(np.rint(weights * scale), 1.0)
        capacities = np.minimum(np.concatenate([edges, np.rint(terminals * scale)]), FLOW_LIMIT - 1)
        all_rows = np.concatenate([rows, np.full(count, source), nodes])
        all_columns = np.concatenate([columns, nodes, np.full(count, sink)])
        is_used = np.logical_and(capacities > 0.0, all_rows != all_columns)
        network = WeightMatrix.from_edges(
            count + 2, all_rows[is_used], all_columns[is_used], capacities[is_used]
        )
        flow = MaximumFlowSolver(self.method).solve(network, source, sink)
        return TerminalCut(
            value=flow.value / scale, is_source_side=flow.is_source_side[:count].copy()
        )
