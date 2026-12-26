from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray, IndexArray
from numpy.typing import ArrayLike


@dataclass(frozen=True, eq=False)
class LabelCosts:
    """
    The labels each node may take, with the cost of each, held sparsely.

    Entries are sorted by label, then node, so the entries of one label are a slice.
    A node without entries takes no label.

    Attributes
    ----------
    nodes : IndexArray
        Node of every entry, with shape ``(K,)``.
    labels : IndexArray
        Label of every entry, with shape ``(K,)``.
    costs : FloatArray
        Finite cost of every entry, with shape ``(K,)``.
    node_count : int
        Number of nodes N.
    label_count : int
        Number of labels L.

    Raises
    ------
    ValueError
        If the arrays differ in shape, an index is out of range, a cost is not finite,
        or a node has the same label twice.
    """

    nodes: IndexArray
    labels: IndexArray
    costs: FloatArray
    node_count: int
    label_count: int

    def __post_init__(self) -> None:
        nodes = np.asarray(self.nodes, dtype=np.intp).reshape(-1)
        labels = np.asarray(self.labels, dtype=np.intp).reshape(-1)
        costs = np.asarray(self.costs, dtype=np.float64).reshape(-1)
        if self.node_count < 0 or self.label_count < 0:
            raise ValueError("node and label counts must be non-negative")
        if not len(nodes) == len(labels) == len(costs):
            raise ValueError("nodes, labels and costs must have the same length")
        if np.any(nodes < 0) or np.any(nodes >= self.node_count):
            raise ValueError("nodes must be in [0, node_count)")
        if np.any(labels < 0) or np.any(labels >= self.label_count):
            raise ValueError("labels must be in [0, label_count)")
        if not np.all(np.isfinite(costs)):
            raise ValueError("costs must be finite")
        order = np.lexsort((nodes, labels))
        nodes, labels, costs = nodes[order], labels[order], costs[order]
        is_repeated = np.logical_and(
            np.equal(nodes[1:], nodes[:-1]), np.equal(labels[1:], labels[:-1])
        )
        if np.any(is_repeated):
            raise ValueError("a node may have each label once")
        for array in (nodes, labels, costs):
            array.setflags(write=False)
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "costs", costs)

    @classmethod
    def from_dense(cls, costs: ArrayLike) -> LabelCosts:
        """
        Build the costs from a dense array.

        Parameters
        ----------
        costs : ArrayLike
            Cost of every label at every node, with shape ``(N, L)``; positive infinity
            forbids the label.

        Returns
        -------
        LabelCosts
            The allowed entries.

        Raises
        ------
        ValueError
            If the array is not two-dimensional or holds NaN or negative infinity.
        """
        dense: FloatArray = np.asarray(costs, dtype=np.float64)
        if dense.ndim != 2:
            raise ValueError("costs must have shape (N, L)")
        if np.any(np.isnan(dense)) or np.any(np.isneginf(dense)):
            raise ValueError("costs must be finite or positive infinity")
        nodes, labels = np.nonzero(np.isfinite(dense))
        return cls(nodes, labels, dense[nodes, labels], len(dense), int(np.size(dense, 1)))

    @property
    def label_starts(self) -> IndexArray:
        """
        Where the entries of every label start, with an end at ``K``.

        Returns
        -------
        IndexArray
            Offsets with shape ``(L + 1,)``.
        """
        return np.searchsorted(self.labels, np.arange(self.label_count + 1)).astype(np.intp)

    def minimum_labels(self) -> IndexArray:
        """
        Return the label of least cost at every node, the lowest on ties.

        Returns
        -------
        IndexArray
            Labels with shape ``(N,)``; -1 for nodes without entries.
        """
        order = np.lexsort((self.labels, self.costs, self.nodes))
        nodes = self.nodes[order]
        is_first = np.ones(len(nodes), dtype=np.bool_)
        is_first[1:] = np.not_equal(nodes[1:], nodes[:-1])
        result = np.full(self.node_count, -1, dtype=np.intp)
        result[nodes[is_first]] = self.labels[order][is_first]
        return result

    def costs_of(self, labels: IndexArray) -> FloatArray:
        """
        Return the cost of a labeling at every node.

        Parameters
        ----------
        labels : IndexArray
            Label of every node, with shape ``(N,)``; -1 for none, which costs nothing.

        Returns
        -------
        FloatArray
            Costs with shape ``(N,)``.

        Raises
        ------
        ValueError
            If a node takes a label it has no entry for, or no label while it has one.
        """
        chosen = np.asarray(labels, dtype=np.intp)
        if chosen.shape != (self.node_count,):
            raise ValueError(f"labels must have shape ({self.node_count},)")
        is_chosen = np.equal(chosen[self.nodes], self.labels)
        result = np.zeros(self.node_count, dtype=np.float64)
        result[self.nodes[is_chosen]] = self.costs[is_chosen]
        is_labeled = np.zeros(self.node_count, dtype=np.bool_)
        is_labeled[self.nodes[is_chosen]] = True
        has_entries = np.zeros(self.node_count, dtype=np.bool_)
        has_entries[self.nodes] = True
        if np.any(np.not_equal(is_labeled, has_entries)) or np.any(
            np.logical_and(~has_entries, chosen >= 0)
        ):
            raise ValueError("every node with entries must take one of its labels")
        return result
