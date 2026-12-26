from __future__ import annotations

from typing import Protocol

from .igraph_graph_factory import IgraphGraphFactory


class IgraphModule(Protocol):
    """The part of the ``igraph`` module this package calls."""

    @property
    def Graph(self) -> IgraphGraphFactory:  # noqa: N802 - mirrors igraph's name
        """The graph class."""
        ...
