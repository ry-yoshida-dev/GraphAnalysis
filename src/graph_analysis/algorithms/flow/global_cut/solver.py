from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, IndexArray
from parameter_validator import ParameterValidator
from scipy.sparse import csgraph

from ....conversion import IgraphConverter
from ....matrix.edges.edge_list import EdgeList
from ....matrix.matrices.adjacency import AdjacencyMatrix
from .method import GlobalCutMethod
from .result import GlobalCut


@dataclass(frozen=True)
class GlobalCutSolver:
    """
    Minimum cut of an undirected graph over all ways to split its nodes in two.

    Unlike a maximum flow it needs no source and sink: it shows where a network comes apart
    most easily.

    Attributes
    ----------
    method : GlobalCutMethod
        Implementation to use.
    converter : IgraphConverter
        How the graph is handed to python-igraph by ``GlobalCutMethod.IGRAPH``.
    """

    method: GlobalCutMethod = GlobalCutMethod.STOER_WAGNER
    converter: IgraphConverter = field(default_factory=IgraphConverter)

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(GlobalCutMethod, method=self.method)
        ParameterValidator.require_instances(IgraphConverter, converter=self.converter)

    def solve(self, adjacency: AdjacencyMatrix) -> GlobalCut:
        """
        Find the minimum cut.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Undirected graph of at least two nodes whose edge weights are non-negative.
            Self-loops are never cut.

        Returns
        -------
        GlobalCut
            The cut.

        Raises
        ------
        ValueError
            If the graph is directed, has fewer than two nodes or has a negative weight.
        ModuleNotFoundError
            If ``GlobalCutMethod.IGRAPH`` is chosen and python-igraph is not installed.
        """
        if not adjacency.is_symmetric:
            raise ValueError("global cuts are defined here for undirected graphs")
        if adjacency.node_count < 2:
            raise ValueError("a cut needs at least two nodes")
        if not adjacency.is_nonnegative:
            raise ValueError("capacities must be non-negative")
        # Edges of weight zero hold nothing together.
        ties = adjacency.sparse.copy()
        ties.eliminate_zeros()
        count, labels = csgraph.connected_components(ties, directed=False)
        is_side: BoolArray
        if count > 1:
            component_labels: IndexArray = np.asarray(labels, dtype=np.intp)
            is_side = component_labels == component_labels[0]
        else:
            match self.method:
                case GlobalCutMethod.STOER_WAGNER:
                    is_side = self._stoer_wagner(adjacency)
                case GlobalCutMethod.IGRAPH:
                    is_side = self._igraph(adjacency)
        is_first_side = is_side if is_side[0] else ~is_side
        edges = adjacency.edges()
        is_cut = is_first_side[edges.sources] != is_first_side[edges.targets]
        cut_edges = EdgeList(edges.sources[is_cut], edges.targets[is_cut], edges.weights[is_cut])
        return GlobalCut(float(cut_edges.weights.sum()), is_first_side, cut_edges)

    def _igraph(self, adjacency: AdjacencyMatrix) -> BoolArray:
        converted = self.converter.to_igraph(adjacency)
        cut = converted.mincut(capacity=self.converter.weight_attribute)
        return np.equal(np.asarray(cut.membership, dtype=np.intp), 0)

    @staticmethod
    def _stoer_wagner(adjacency: AdjacencyMatrix) -> BoolArray:
        weights = adjacency.to_dense()
        node_count = adjacency.node_count
        np.fill_diagonal(weights, 0.0)
        # Row g holds which nodes have been merged into node g.
        members: BoolArray = np.eye(node_count, dtype=np.bool_)
        active = np.arange(node_count)
        best_value = np.inf
        best_side: BoolArray = members[0]
        while active.size > 1:
            # Order the merged nodes by how strongly each is tied to those before it. The last is
            # cut from all others by its ties, which is the minimum cut between the last two.
            ties = weights[active[0], active].copy()
            ties[0] = -np.inf
            previous = last = 0
            for remaining in range(active.size - 1, 0, -1):
                previous, last = last, int(np.argmax(ties))
                if remaining == 1:
                    break
                ties += weights[active[last], active]
                ties[last] = -np.inf
            value = float(ties[last])
            if value < best_value:
                best_value = value
                best_side = members[int(active[last])].copy()
            kept, merged = active[previous], active[last]
            members[kept] |= members[merged]
            weights[kept] += weights[merged]
            weights[:, kept] = weights[kept]
            weights[kept, kept] = 0.0
            active = np.delete(active, last)
        return best_side
