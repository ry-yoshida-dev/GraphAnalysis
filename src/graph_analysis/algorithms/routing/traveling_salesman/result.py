from __future__ import annotations

from dataclasses import dataclass

from array_type import IndexArray


@dataclass(frozen=True)
class Tour:
    """
    A short way to visit a set of nodes.

    Attributes
    ----------
    stops : IndexArray
        The nodes to visit, in order, each once, with shape ``(S,)``.
    route : IndexArray
        Every node along the way, those only passed through included. A closed tour ends at the
        node it starts from.
    length : float
        Sum of the weights of the edges along the route.
    is_optimal : bool
        Whether the tour is proven to be the shortest.
    """

    stops: IndexArray
    route: IndexArray
    length: float
    is_optimal: bool
