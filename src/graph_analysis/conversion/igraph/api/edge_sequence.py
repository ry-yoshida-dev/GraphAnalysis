from __future__ import annotations

from typing import Protocol


class IgraphEdgeSequence(Protocol):
    """The part of ``igraph.EdgeSeq`` this package calls; python-igraph ships no types."""

    def attributes(self) -> list[str]:
        """Names of the edge attributes."""
        ...

    def __getitem__(self, name: str) -> list[float]:
        """Values of one edge attribute, in edge order."""
        ...
