from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

from numpy.typing import ArrayLike

from ..matrix import AdjacencyMatrix, EdgeDirection, EdgeMergeRule, WeightMatrix
from .node_labels import NodeLabels


@dataclass(frozen=True)
class LabeledMatrix[T: Hashable]:
    """
    A graph together with the labels of its nodes.

    Run algorithms on :attr:`adjacency`, then translate the node indices in their results with
    :attr:`labels`.

    Attributes
    ----------
    adjacency : AdjacencyMatrix
        The graph, a :class:`WeightMatrix` when it has weights.
    labels : NodeLabels[T]
        Label of each node of the graph.
    """

    adjacency: AdjacencyMatrix
    labels: NodeLabels[T]

    def __post_init__(self) -> None:
        if self.labels.node_count != self.adjacency.node_count:
            raise ValueError(
                f"there must be one label per node: {self.labels.node_count} labels for "
                f"{self.adjacency.node_count} nodes"
            )

    @classmethod
    def from_edges[U: Hashable](
        cls,
        sources: Sequence[U],
        targets: Sequence[U],
        weights: ArrayLike | None = None,
        direction: EdgeDirection = EdgeDirection.DIRECTED,
        merge_rule: EdgeMergeRule = EdgeMergeRule.SUM,
        labels: NodeLabels[U] | None = None,
    ) -> LabeledMatrix[U]:
        """
        Build a graph from edges between labeled nodes.

        Parameters
        ----------
        sources : Sequence[U]
            Source label of each edge.
        targets : Sequence[U]
            Target label of each edge.
        weights : ArrayLike | None
            Weight of each edge. ``None`` builds a graph without weights.
        direction : EdgeDirection
            Whether the edges have a direction.
        merge_rule : EdgeMergeRule
            How the weights of repeated edges combine.
        labels : NodeLabels[U] | None
            The nodes, in node order, which may include nodes without edges. ``None`` takes
            the endpoints of the edges in the order they first appear.

        Returns
        -------
        LabeledMatrix[U]
            The graph and its labels.

        Raises
        ------
        ValueError
            If an endpoint is missing from ``labels``, or the edge sequences differ in
            length.
        """
        if len(sources) != len(targets):
            raise ValueError(
                f"sources and targets must have the same length, got {len(sources)} and "
                f"{len(targets)}"
            )
        node_labels = labels if labels is not None else NodeLabels.from_edges(sources, targets)
        count = node_labels.node_count
        source_nodes, target_nodes = node_labels.indices(sources), node_labels.indices(targets)
        if weights is None:
            adjacency = AdjacencyMatrix.from_edges(count, source_nodes, target_nodes, direction)
            return LabeledMatrix(adjacency, node_labels)
        weighted = WeightMatrix.from_edges(
            count, source_nodes, target_nodes, weights, direction, merge_rule
        )
        return LabeledMatrix(weighted, node_labels)

    def restricted(self, labels: Sequence[T]) -> LabeledMatrix[T]:
        """
        Keep the named nodes and the edges among them.

        Parameters
        ----------
        labels : Sequence[T]
            Distinct labels of the nodes to keep; the subgraph numbers them in this order.

        Returns
        -------
        LabeledMatrix[T]
            The induced subgraph with its labels.

        Raises
        ------
        ValueError
            If a label is unknown or repeated.
        """
        return self.restricted_to_nodes(self.labels.indices(labels))

    def restricted_to_nodes(self, nodes: ArrayLike) -> LabeledMatrix[T]:
        """
        Keep the nodes at the given indices and the edges among them.

        Suits node sets that algorithms return as indices, such as
        :meth:`NodePartition.largest` or :meth:`CoreNumber.core`.

        Parameters
        ----------
        nodes : ArrayLike
            Distinct node indices; node ``nodes[i]`` becomes node ``i`` of the subgraph.

        Returns
        -------
        LabeledMatrix[T]
            The induced subgraph with its labels.

        Raises
        ------
        ValueError
            If an index is out of range or repeated.
        """
        return LabeledMatrix(self.adjacency.restricted(nodes), self.labels.restricted(nodes))
