from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Int64Array
from parameter_validator import ParameterValidator

from ....graphs.edges.direction import EdgeDirection
from ....graphs.graph import Graph
from ....graphs.nodes.partition import NodePartition
from ..graph_model import GraphModel
from ..pair_sampling import sampled_pair_indices, sampled_pairs_within, validated_node_count


@dataclass(frozen=True)
class StochasticBlockGraphModel(GraphModel):
    """
    Nodes in blocks, each pair an edge independently with a probability set by its blocks.

    The standard benchmark for community detection. Drawn exactly in ``O(N + M + B^2)``,
    block pair by block pair. Edges weigh one; there are no self-loops.

    Attributes
    ----------
    block_sizes : tuple[int, ...]
        Number of nodes in each block; nodes are numbered block by block.
    edge_probabilities : tuple[tuple[float, ...], ...]
        ``edge_probabilities[a][b]`` is the chance of a pair from block ``a`` to block
        ``b``, in ``[0, 1]``. Symmetric for an undirected graph.
    direction : EdgeDirection
        Whether the graph is directed.
    random_seed : int | None
        Seed of the draws, for reproducible graphs. ``None`` draws a fresh graph each call.
    """

    block_sizes: tuple[int, ...]
    edge_probabilities: tuple[tuple[float, ...], ...]
    direction: EdgeDirection = EdgeDirection.UNDIRECTED
    random_seed: int | None = 0

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(
            tuple, block_sizes=self.block_sizes, edge_probabilities=self.edge_probabilities
        )
        ParameterValidator.require_integers(
            **{f"block_sizes[{index}]": size for index, size in enumerate(self.block_sizes)}
        )
        ParameterValidator.require_instances(EdgeDirection, direction=self.direction)
        ParameterValidator.require_seeds(random_seed=self.random_seed)
        if any(size < 0 for size in self.block_sizes):
            raise ValueError(f"block sizes must be non-negative, got {self.block_sizes}")
        validated_node_count(sum(self.block_sizes))
        block_count = len(self.block_sizes)
        probabilities = np.asarray(self.edge_probabilities, dtype=np.float64)
        if block_count == 0 and probabilities.size == 0:
            probabilities = probabilities.reshape(0, 0)
        if probabilities.shape != (block_count, block_count):
            raise ValueError(
                f"edge_probabilities must be {block_count} x {block_count}, got "
                f"{probabilities.shape}"
            )
        if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
            raise ValueError("edge probabilities must lie in [0, 1]")
        if not self.direction.is_directed and not np.array_equal(probabilities, probabilities.T):
            raise ValueError("edge probabilities of an undirected graph must be symmetric")

    @property
    def blocks(self) -> NodePartition:
        """
        Block of every node, the planted partition.

        Returns
        -------
        NodePartition
            The blocks; empty blocks have no label.
        """
        labels = np.repeat(np.arange(len(self.block_sizes)), self.block_sizes)
        return NodePartition.from_labels(labels)

    def generate(self) -> Graph:
        """
        Draw a graph.

        Returns
        -------
        Graph
            The graph.
        """
        rng = np.random.default_rng(self.random_seed)
        starts = np.concatenate([[0], np.cumsum(self.block_sizes)]).astype(np.int64)
        all_rows: list[Int64Array] = []
        all_columns: list[Int64Array] = []
        is_directed = self.direction.is_directed
        for source_block, source_size in enumerate(self.block_sizes):
            for target_block, target_size in enumerate(self.block_sizes):
                if not is_directed and target_block < source_block:
                    continue
                probability = self.edge_probabilities[source_block][target_block]
                if source_block != target_block:
                    indices = sampled_pair_indices(source_size * target_size, probability, rng)
                    rows, columns = np.divmod(indices, max(target_size, 1))
                else:
                    rows, columns = sampled_pairs_within(source_size, probability, is_directed, rng)
                all_rows.append(rows + starts[source_block])
                all_columns.append(columns + starts[target_block])
        node_count = int(starts[-1])
        rows = np.concatenate(all_rows) if all_rows else np.empty(0, dtype=np.int64)
        columns = np.concatenate(all_columns) if all_columns else np.empty(0, dtype=np.int64)
        return Graph.from_edges(node_count, rows, columns, direction=self.direction)
