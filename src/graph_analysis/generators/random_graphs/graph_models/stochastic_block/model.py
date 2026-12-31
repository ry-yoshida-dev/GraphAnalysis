from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from array_type import Int64Array
from parameter_validator import ParameterValidator

from .....algorithms.node_partition import NodePartition
from .....matrix.edges.direction import EdgeDirection
from .....matrix.matrices.adjacency import AdjacencyMatrix
from ...graph_model import GraphModel
from ...method import GraphModelMethod
from ...node_pairs import NodePairs
from ...pair_sampler import PairSampler
from .node_block import NodeBlock


@dataclass(frozen=True)
class StochasticBlockGraphModel(GraphModel, method=GraphModelMethod.STOCHASTIC_BLOCK):
    """
    Nodes in blocks, each pair an edge independently with a probability set by its blocks.

    The standard benchmark for community detection. Drawn exactly in ``O(N + M + B^2)``,
    block pair by block pair. Edges weigh one; there are no self-loops.

    Attributes
    ----------
    node_blocks : tuple[NodeBlock, ...]
        The blocks, each with its size and its edge probabilities toward every block; nodes
        are numbered block by block. The probabilities are symmetric for an undirected
        graph.
    direction : EdgeDirection
        Whether the graph is directed.
    random_seed : int | None
        Seed of the draws, for reproducible graphs. ``None`` draws a fresh graph each call.
    """

    node_blocks: tuple[NodeBlock, ...]
    direction: EdgeDirection = EdgeDirection.UNDIRECTED
    random_seed: int | None = 0

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(tuple, node_blocks=self.node_blocks)
        ParameterValidator.require_instances(
            NodeBlock,
            **{f"node_blocks[{index}]": block for index, block in enumerate(self.node_blocks)},
        )
        ParameterValidator.require_instances(EdgeDirection, direction=self.direction)
        ParameterValidator.require_seeds(random_seed=self.random_seed)
        self._validate_node_count(sum(self.block_sizes))
        block_count = len(self.node_blocks)
        if any(len(block.edge_probabilities) != block_count for block in self.node_blocks):
            raise ValueError(f"every block needs one edge probability per block, {block_count}")
        probabilities = np.asarray(self.edge_probabilities, dtype=np.float64).reshape(
            block_count, block_count
        )
        if not self.direction.is_directed and not np.array_equal(probabilities, probabilities.T):
            raise ValueError("edge probabilities of an undirected graph must be symmetric")

    @classmethod
    def from_matrix(
        cls,
        block_sizes: Sequence[int],
        edge_probabilities: Sequence[Sequence[float]],
        direction: EdgeDirection = EdgeDirection.UNDIRECTED,
        random_seed: int | None = 0,
    ) -> StochasticBlockGraphModel:
        """
        Build the model from block sizes and a matrix of edge probabilities.

        Parameters
        ----------
        block_sizes : Sequence[int]
            Number of nodes in each block.
        edge_probabilities : Sequence[Sequence[float]]
            ``edge_probabilities[a][b]`` is the chance of a pair from block ``a`` to block
            ``b``.
        direction : EdgeDirection
            Whether the graph is directed.
        random_seed : int | None
            Seed of the draws.

        Returns
        -------
        StochasticBlockGraphModel
            The model.

        Raises
        ------
        ValueError
            If there is not one row of probabilities per block.
        """
        if len(block_sizes) != len(edge_probabilities):
            raise ValueError(
                f"edge_probabilities must have one row per block, got {len(edge_probabilities)} "
                f"rows for {len(block_sizes)} blocks"
            )
        blocks = tuple(
            NodeBlock(size, tuple(row))
            for size, row in zip(block_sizes, edge_probabilities, strict=True)
        )
        return cls(blocks, direction, random_seed)

    @property
    def block_sizes(self) -> tuple[int, ...]:
        """
        Number of nodes in each block.

        Returns
        -------
        tuple[int, ...]
            The sizes, in block order.
        """
        return tuple(block.size for block in self.node_blocks)

    @property
    def edge_probabilities(self) -> tuple[tuple[float, ...], ...]:
        """
        The matrix of edge probabilities between blocks.

        Returns
        -------
        tuple[tuple[float, ...], ...]
            ``edge_probabilities[a][b]``, the chance of a pair from block ``a`` to ``b``.
        """
        return tuple(block.edge_probabilities for block in self.node_blocks)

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

    def generate(self) -> AdjacencyMatrix:
        """
        Draw a graph.

        Returns
        -------
        AdjacencyMatrix
            The graph.
        """
        sampler = PairSampler(np.random.default_rng(self.random_seed))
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
                    indices = sampler.sample(source_size * target_size, probability)
                    rows, columns = np.divmod(indices, max(target_size, 1))
                else:
                    pairs = NodePairs(source_size, is_directed)
                    rows, columns = pairs.locate(sampler.sample(pairs.count, probability))
                all_rows.append(rows + starts[source_block])
                all_columns.append(columns + starts[target_block])
        node_count = int(starts[-1])
        rows = np.concatenate(all_rows) if all_rows else np.empty(0, dtype=np.int64)
        columns = np.concatenate(all_columns) if all_columns else np.empty(0, dtype=np.int64)
        return AdjacencyMatrix.from_edges(node_count, rows, columns, direction=self.direction)
