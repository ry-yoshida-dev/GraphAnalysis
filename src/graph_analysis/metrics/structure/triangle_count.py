from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, IndexArray
from parameter_validator import ParameterValidator

from ...matrix.coordinates import coordinate_matrix, row_columns, stored_coordinates
from ...matrix.matrices.adjacency import AdjacencyMatrix


@dataclass(frozen=True)
class TriangleCount:
    """
    Number of triangles each node belongs to, ignoring weights and self-loops.

    Orients every edge from the endpoint of lower degree to the one of higher degree and
    enumerates the wedges ``a -> b -> c`` of that orientation, each closed by ``a -> c``
    exactly once per triangle. A node's out-degree is then at most ``sqrt(2 M)``, so the
    wedges, and the time, are ``O(M^1.5)`` however skewed the degrees, as in a star.

    Attributes
    ----------
    max_block_wedge_count : int
        Most wedges enumerated at once, positive, which bounds the memory. A single middle
        node with more wedges forms a block of its own.
    """

    max_block_wedge_count: int = 10_000_000

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(max_block_wedge_count=self.max_block_wedge_count)
        if self.max_block_wedge_count < 1:
            raise ValueError(
                f"max_block_wedge_count must be positive, got {self.max_block_wedge_count}"
            )

    def compute(self, adjacency: AdjacencyMatrix) -> IndexArray:
        """
        Count the triangles at every node.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Undirected graph.

        Returns
        -------
        IndexArray
            Triangles containing each node, with shape ``(N,)``.

        Raises
        ------
        ValueError
            If the graph is directed.
        """
        if not adjacency.is_symmetric:
            raise ValueError("triangles are counted here in undirected graphs; call symmetrized()")
        node_count = adjacency.node_count
        neighbors = adjacency.to_adjacency().without_self_loops().sparse
        degrees = np.diff(neighbors.indptr)
        rank = np.empty(node_count, dtype=np.int64)
        rank[np.lexsort((np.arange(node_count), degrees))] = np.arange(node_count)
        rows, columns = stored_coordinates(neighbors)
        is_upward = rank[rows] < rank[columns]
        ones = np.ones(int(is_upward.sum()))
        shape = (node_count, node_count)
        upward = coordinate_matrix(ones, rows[is_upward], columns[is_upward], shape)
        downward = coordinate_matrix(ones, columns[is_upward], rows[is_upward], shape)
        upward_rows, upward_columns = stored_coordinates(upward)
        keys = upward_rows.astype(np.int64) * node_count + upward_columns
        out_degrees = np.diff(upward.indptr).astype(np.int64)
        in_degrees = np.diff(downward.indptr).astype(np.int64)
        wedge_counts = (in_degrees * out_degrees).astype(np.float64)
        counts = np.zeros(node_count, dtype=np.int64)
        bounds = self._block_bounds(wedge_counts, self.max_block_wedge_count)
        for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
            middles = start + np.flatnonzero(wedge_counts[start:stop] > 0.0)
            if middles.size == 0:
                continue
            lows = row_columns(downward, middles)
            low_middles = np.repeat(middles, in_degrees[middles])
            repeats = out_degrees[low_middles]
            wedge_lows = np.repeat(lows, repeats)
            wedge_middles = np.repeat(low_middles, repeats)
            local = np.arange(int(repeats.sum())) - np.repeat(np.cumsum(repeats) - repeats, repeats)
            wedge_highs = upward.indices[upward.indptr[wedge_middles] + local].astype(np.int64)
            wedge_keys = wedge_lows * node_count + wedge_highs
            positions = np.minimum(np.searchsorted(keys, wedge_keys), max(keys.size - 1, 0))
            is_closed = keys[positions] == wedge_keys if keys.size > 0 else wedge_keys < 0
            for corner in (wedge_lows, wedge_middles, wedge_highs):
                counts += np.bincount(corner[is_closed], minlength=node_count)
        return counts.astype(np.intp)

    def total(self, adjacency: AdjacencyMatrix) -> int:
        """
        Count the triangles of the whole graph.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Undirected graph.

        Returns
        -------
        int
            Number of triangles.

        Raises
        ------
        ValueError
            If the graph is directed.
        """
        return int(self.compute(adjacency).sum()) // 3

    @staticmethod
    def _block_bounds(wedge_counts: Float64Array, budget: int) -> list[int]:
        # Greedy node blocks whose wedge counts sum to at most the budget.
        bounds = [0]
        cumulative = np.cumsum(wedge_counts)
        size = wedge_counts.size
        while bounds[-1] < size:
            start = bounds[-1]
            offset = cumulative[start - 1] if start > 0 else 0.0
            stop = int(np.searchsorted(cumulative, offset + budget, side="right"))
            bounds.append(max(stop, start + 1))
        return bounds
