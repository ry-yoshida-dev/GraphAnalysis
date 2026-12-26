from __future__ import annotations

from typing import Protocol

from .igraph_graph import IgraphGraph


class IgraphGraphFactory(Protocol):
    """The constructor of ``igraph.Graph``, with the arguments this package passes."""

    def __call__(
        self,
        *,
        n: int,
        edges: list[tuple[int, int]],
        directed: bool,
        edge_attrs: dict[str, list[float]],
    ) -> IgraphGraph:
        """Build a graph."""
        ...
