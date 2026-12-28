from __future__ import annotations

from typing import Protocol


class IgraphClustering(Protocol):
    """The part of ``igraph.VertexClustering`` this package reads."""

    @property
    def membership(self) -> list[int]:
        """Cluster of every vertex."""
        ...
