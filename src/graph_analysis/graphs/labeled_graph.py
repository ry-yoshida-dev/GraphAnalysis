from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

from numpy.typing import ArrayLike

from .edge_direction import EdgeDirection
from .edge_merge_rule import EdgeMergeRule
from .graph import Graph
from .node_labels import NodeLabels


@dataclass(frozen=True)
class LabeledGraph[T: Hashable]:
    """
    A graph together with the labels of its nodes.

    Run algorithms on :attr:`graph`, then translate the node indices in their results with
    :attr:`labels`.

    Attributes
    ----------
    graph : Graph
        The graph.
    labels : NodeLabels[T]
        Label of each node of the graph.
    """

    graph: Graph
    labels: NodeLabels[T]

    def __post_init__(self) -> None:
        if self.labels.node_count != self.graph.node_count:
            raise ValueError(
                f"there must be one label per node: {self.labels.node_count} labels for "
                f"{self.graph.node_count} nodes"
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
    ) -> LabeledGraph[U]:
        """
        Build a graph from edges between labeled nodes.

        Parameters
        ----------
        sources : Sequence[U]
            Source label of each edge.
        targets : Sequence[U]
            Target label of each edge.
        weights : ArrayLike | None
            Weight of each edge. ``None`` gives every edge weight one.
        direction : EdgeDirection
            Whether the edges have a direction.
        merge_rule : EdgeMergeRule
            How the weights of repeated edges combine.
        labels : NodeLabels[U] | None
            The nodes, in node order, which may include nodes without edges. ``None`` takes
            the endpoints of the edges in the order they first appear.

        Returns
        -------
        LabeledGraph[U]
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
        graph = Graph.from_edges(
            node_labels.node_count,
            node_labels.indices(sources),
            node_labels.indices(targets),
            weights,
            direction,
            merge_rule,
        )
        return LabeledGraph(graph, node_labels)
