from __future__ import annotations

from dataclasses import dataclass

from array_type import FloatArray, IndexArray


@dataclass(frozen=True)
class EdgeList:
    """
    The edges of a graph as three aligned arrays.

    Attributes
    ----------
    sources : IndexArray
        Node each edge starts from, with shape ``(M,)``.
    targets : IndexArray
        Node each edge ends at, with shape ``(M,)``. For an undirected graph each edge is
        listed once, with ``sources <= targets``.
    weights : FloatArray
        Weight of each edge, with shape ``(M,)``.
    """

    sources: IndexArray
    targets: IndexArray
    weights: FloatArray

    def __post_init__(self) -> None:
        if not (self.sources.shape == self.targets.shape == self.weights.shape):
            raise ValueError(
                f"sources, targets and weights must have the same shape, got "
                f"{self.sources.shape}, {self.targets.shape} and {self.weights.shape}"
            )
        if self.sources.ndim != 1:
            raise ValueError(f"edge arrays must be one-dimensional, got {self.sources.ndim}")

    @property
    def edge_count(self) -> int:
        """
        Number of edges.

        Returns
        -------
        int
            Length of the arrays.
        """
        return int(self.sources.shape[0])
