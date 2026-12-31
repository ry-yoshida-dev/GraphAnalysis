from __future__ import annotations

from typing import Protocol

from .clustering import IgraphClustering
from .edge_sequence import IgraphEdgeSequence
from .layout import IgraphLayout


class IgraphGraph(Protocol):
    """The part of ``igraph.Graph`` this package calls; python-igraph ships no types."""

    @property
    def es(self) -> IgraphEdgeSequence:
        """Every edge, with its attributes."""
        ...

    def vcount(self) -> int:
        """Count the vertices."""
        ...

    def get_edgelist(self) -> list[tuple[int, int]]:
        """Endpoints of every edge."""
        ...

    def mincut(self, *, capacity: str | None = None) -> IgraphClustering:
        """Split the vertices by the lightest cut, with ``capacity`` naming an edge attribute."""
        ...

    def is_directed(self) -> bool:
        """Whether the edges have a direction."""
        ...

    def bridges(self) -> list[int]:
        """Ids of the edges whose removal disconnects the graph."""
        ...

    def articulation_points(self) -> list[int]:
        """Vertices whose removal disconnects the graph."""
        ...

    def betweenness(
        self,
        vertices: None = None,
        directed: bool = True,
        cutoff: float | None = None,
        weights: str | None = None,
    ) -> list[float]:
        """Betweenness of every vertex, with ``weights`` naming an edge attribute."""
        ...

    def community_leiden(
        self,
        objective_function: str = "CPM",
        weights: str | None = None,
        resolution: float = 1.0,
        beta: float = 0.01,
        initial_membership: list[int] | None = None,
        n_iterations: int = 2,
    ) -> IgraphClustering:
        """Communities by the Leiden algorithm, with ``weights`` naming an edge attribute."""
        ...

    def layout_fruchterman_reingold(
        self, weights: str | None = None, niter: int = 500
    ) -> IgraphLayout:
        """Force-directed positions, with ``weights`` naming an edge attribute."""
        ...

    def layout_sugiyama(
        self, *, hgap: float = 1.0, vgap: float = 1.0, maxiter: int = 100
    ) -> IgraphLayout:
        """Layered positions, followed by those of the bends of long edges."""
        ...
