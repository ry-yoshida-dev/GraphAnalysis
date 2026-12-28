from __future__ import annotations

from typing import Protocol


class IgraphLayout(Protocol):
    """The part of ``igraph.Layout`` this package reads."""

    @property
    def coords(self) -> list[list[float]]:
        """Coordinates of every vertex."""
        ...
