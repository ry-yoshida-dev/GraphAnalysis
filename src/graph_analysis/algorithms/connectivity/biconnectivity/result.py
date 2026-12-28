from __future__ import annotations

from dataclasses import dataclass

from array_type import IndexArray

from ....matrix.edges.edge_list import EdgeList


@dataclass(frozen=True)
class Biconnectivity:
    """
    The edges and nodes whose removal disconnects an undirected graph.

    Attributes
    ----------
    bridges : EdgeList
        Edges whose removal increases the number of components, each once with the
        smaller node as source, sorted.
    articulation_points : IndexArray
        Nodes whose removal increases the number of components, ascending.
    """

    bridges: EdgeList
    articulation_points: IndexArray
