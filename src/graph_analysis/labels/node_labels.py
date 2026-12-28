from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, Sequence
from itertools import chain
from typing import TYPE_CHECKING, overload

import numpy as np
from array_type import IndexArray
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    # The algorithms import this package.
    from ..algorithms.node_partition import NodePartition


class NodeLabels[T: Hashable]:
    """
    Names of the nodes of a graph, mapped to and from the node indices ``0`` to ``N - 1``.

    Graphs and algorithms work on indices only; this translates the labels of real data,
    such as strings or IDs, at the boundary.

    Parameters
    ----------
    labels : Iterable[T]
        Label of each node, in node order; distinct.

    Raises
    ------
    ValueError
        If two nodes share a label.
    """

    def __init__(self, labels: Iterable[T]) -> None:
        self._labels: tuple[T, ...] = tuple(labels)
        self._indices: dict[T, int] = {label: index for index, label in enumerate(self._labels)}
        if len(self._indices) != len(self._labels):
            raise ValueError("node labels must be distinct")

    @classmethod
    def from_edges[U: Hashable](cls, sources: Iterable[U], targets: Iterable[U]) -> NodeLabels[U]:
        """
        Collect the labels of the endpoints of edges.

        Parameters
        ----------
        sources : Iterable[U]
            Source label of each edge.
        targets : Iterable[U]
            Target label of each edge.

        Returns
        -------
        NodeLabels[U]
            The distinct labels, numbered in the order they first appear, edge by edge and
            source before target.
        """
        return NodeLabels(dict.fromkeys(chain.from_iterable(zip(sources, targets, strict=True))))

    @property
    def node_count(self) -> int:
        """
        Number of labeled nodes.

        Returns
        -------
        int
            The count.
        """
        return len(self._labels)

    @property
    def labels(self) -> tuple[T, ...]:
        """
        Label of every node, in node order.

        Returns
        -------
        tuple[T, ...]
            The labels.
        """
        return self._labels

    def __len__(self) -> int:
        return len(self._labels)

    def __iter__(self) -> Iterator[T]:
        return iter(self._labels)

    def __contains__(self, label: object) -> bool:
        return label in self._indices

    def __repr__(self) -> str:
        return f"NodeLabels(node_count={self.node_count})"

    def index(self, label: T) -> int:
        """
        Node of one label.

        Parameters
        ----------
        label : T
            The label.

        Returns
        -------
        int
            The node index.

        Raises
        ------
        ValueError
            If no node has the label.
        """
        if label not in self._indices:
            raise ValueError(f"no node is labeled {label!r}")
        return self._indices[label]

    def indices(self, labels: Sequence[T]) -> IndexArray:
        """
        Nodes of several labels.

        Parameters
        ----------
        labels : Sequence[T]
            The labels.

        Returns
        -------
        IndexArray
            The node indices, in the order of ``labels``.

        Raises
        ------
        ValueError
            If a label belongs to no node.
        """
        positions = self._indices
        indices = np.fromiter((positions.get(label, -1) for label in labels), dtype=np.intp)
        if np.any(indices < 0):
            missing = [label for label in labels if label not in positions]
            raise ValueError(f"no node is labeled {missing[0]!r}")
        return indices

    def label(self, index: int) -> T:
        """
        Label of one node.

        Parameters
        ----------
        index : int
            Node index in ``[0, N)``.

        Returns
        -------
        T
            The label.

        Raises
        ------
        ValueError
            If ``index`` is out of range.
        """
        if not 0 <= index < self.node_count:
            raise ValueError(f"index must lie in [0, {self.node_count}), got {index}")
        return self._labels[index]

    def labels_of(self, indices: ArrayLike) -> list[T]:
        """
        Labels of several nodes, such as a path or a component.

        Parameters
        ----------
        indices : ArrayLike
            Node indices in ``[0, N)``.

        Returns
        -------
        list[T]
            The labels, in the order of ``indices``.

        Raises
        ------
        ValueError
            If an index is out of range.
        """
        index_array = np.asarray(indices, dtype=np.intp).ravel()
        if index_array.size > 0 and (index_array.min() < 0 or index_array.max() >= self.node_count):
            raise ValueError(f"indices must lie in [0, {self.node_count})")
        labels = self._labels
        return [labels[index] for index in index_array.tolist()]

    def restricted(self, indices: ArrayLike) -> NodeLabels[T]:
        """
        Labels of the nodes a subgraph keeps.

        Parameters
        ----------
        indices : ArrayLike
            Distinct node indices in ``[0, N)``; node ``indices[i]`` becomes node ``i``.

        Returns
        -------
        NodeLabels[T]
            The labels of the kept nodes, in the order of ``indices``.

        Raises
        ------
        ValueError
            If an index is out of range or repeated.
        """
        return NodeLabels(self.labels_of(indices))

    @overload
    def to_dict(self, values: NDArray[np.integer]) -> dict[T, int]: ...

    @overload
    def to_dict(self, values: NDArray[np.floating]) -> dict[T, float]: ...

    def to_dict(
        self, values: NDArray[np.integer] | NDArray[np.floating]
    ) -> dict[T, int] | dict[T, float]:
        """
        Key per-node values, such as centrality scores or core numbers, by label.

        Parameters
        ----------
        values : NDArray[np.integer] | NDArray[np.floating]
            One value per node, with shape ``(N,)``.

        Returns
        -------
        dict[T, int] | dict[T, float]
            The value of each label, integers for integer values and floats otherwise.

        Raises
        ------
        ValueError
            If there is not one value per node.
        """
        if values.shape != (self.node_count,):
            raise ValueError(f"values must have shape ({self.node_count},), got {values.shape}")
        if np.issubdtype(values.dtype, np.integer):
            integers: list[int] = values.astype(np.int64).tolist()
            return dict(zip(self._labels, integers, strict=True))
        floats: list[float] = values.astype(np.float64).tolist()
        return dict(zip(self._labels, floats, strict=True))

    def groups(self, partition: NodePartition) -> list[list[T]]:
        """
        Labels of each group of a partition, such as communities or components.

        Parameters
        ----------
        partition : NodePartition
            Partition of these nodes.

        Returns
        -------
        list[list[T]]
            The labels of each group, groups in label order and nodes ascending.

        Raises
        ------
        ValueError
            If the partition does not cover these nodes.
        """
        partition.check_covers(self.node_count)
        labels = self._labels
        return [[labels[node] for node in members.tolist()] for members in partition.all_members()]
