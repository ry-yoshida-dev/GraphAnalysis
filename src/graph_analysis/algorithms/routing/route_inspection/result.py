from __future__ import annotations

from dataclasses import dataclass

from array_type import IndexArray


@dataclass(frozen=True)
class InspectionRoute:
    """
    A closed walk that uses every edge of a graph at least once.

    Attributes
    ----------
    route : IndexArray
        Nodes along the walk, which ends where it starts. Empty when the graph has no edge.
    length : float
        Sum of the weights of the edges walked.
    repeated_length : float
        Part of :attr:`length` spent on edges walked before.
    """

    route: IndexArray
    length: float
    repeated_length: float
