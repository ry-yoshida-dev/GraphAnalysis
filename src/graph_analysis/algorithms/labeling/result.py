from __future__ import annotations

from dataclasses import dataclass

from array_type import IndexArray


@dataclass(frozen=True)
class Labeling:
    """
    A label for every node and the energy it reaches.

    Attributes
    ----------
    labels : IndexArray
        Label of every node, with shape ``(N,)``; -1 for nodes that may take none.
    energy : float
        Data costs plus the weights of the edges whose ends differ in label.
    cycle_count : int
        Cycles over the labels that the minimization ran.
    """

    labels: IndexArray
    energy: float
    cycle_count: int
