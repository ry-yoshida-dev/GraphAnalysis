from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array, IndexArray
from parameter_validator import ParameterValidator
from scipy.optimize import LinearConstraint
from scipy.sparse import csr_array

from ....conversion import NetworkxConverter
from ....matrix.edges.direction import EdgeDirection
from ....matrix.edges.edge_list import EdgeList
from ....matrix.matrices.adjacency import AdjacencyMatrix
from ....matrix.matrices.weight import WeightMatrix
from ...mathematical_program import BinaryProgram
from .method import GeneralMatchingMethod
from .objective import GeneralMatchingObjective
from .result import GeneralMatching


@dataclass(frozen=True)
class GeneralMatcher:
    """
    Optimal matchings of any undirected graph; :class:`BipartiteMatcher` is faster on two sides.

    Attributes
    ----------
    objective : GeneralMatchingObjective
        What the matching optimizes.
    method : GeneralMatchingMethod
        Algorithm to use.
    converter : NetworkxConverter
        How the graph is handed to NetworkX by ``GeneralMatchingMethod.BLOSSOM``.
    """

    objective: GeneralMatchingObjective = GeneralMatchingObjective.MAXIMUM_CARDINALITY
    method: GeneralMatchingMethod = GeneralMatchingMethod.INTEGER_PROGRAM
    converter: NetworkxConverter = field(default_factory=NetworkxConverter)

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(GeneralMatchingObjective, objective=self.objective)
        ParameterValidator.require_instances(GeneralMatchingMethod, method=self.method)
        ParameterValidator.require_instances(NetworkxConverter, converter=self.converter)

    def match(self, adjacency: AdjacencyMatrix) -> GeneralMatching:
        """
        Compute a matching.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Undirected graph to match. Self-loops are never matched.

        Returns
        -------
        GeneralMatching
            The optimal matching.

        Raises
        ------
        ValueError
            If the graph is directed, or a perfect matching is asked for and none exists.
        ModuleNotFoundError
            If ``GeneralMatchingMethod.BLOSSOM`` is chosen and NetworkX is not installed.
        """
        if not adjacency.is_symmetric:
            raise ValueError("matchings are defined here for undirected graphs; call symmetrized()")
        edges = adjacency.edges()
        is_loop = edges.sources == edges.targets
        edges = EdgeList(edges.sources[~is_loop], edges.targets[~is_loop], edges.weights[~is_loop])
        gains = self._gains(np.asarray(edges.weights, dtype=np.float64))
        node_count = adjacency.node_count
        match self.method:
            case GeneralMatchingMethod.INTEGER_PROGRAM:
                partners = self._solved(node_count, edges, gains)
            case GeneralMatchingMethod.BLOSSOM:
                partners = self._blossom(node_count, edges, gains)
        if self.objective.is_perfect and np.any(partners < 0):
            raise ValueError("the graph has no perfect matching")
        lows = np.flatnonzero(partners > np.arange(node_count))
        total_weight = float(adjacency.entries(lows, partners[lows]).sum())
        return GeneralMatching(partners, total_weight)

    def _gains(self, weights: Float64Array) -> Float64Array:
        match self.objective:
            case GeneralMatchingObjective.MAXIMUM_CARDINALITY:
                return np.ones(weights.size)
            case (
                GeneralMatchingObjective.MAXIMUM_WEIGHT
                | GeneralMatchingObjective.MAXIMUM_WEIGHT_PERFECT
            ):
                return weights
            case GeneralMatchingObjective.MINIMUM_WEIGHT_PERFECT:
                return -weights

    def _solved(self, node_count: int, edges: EdgeList, gains: Float64Array) -> IndexArray:
        partners = np.full(node_count, -1, dtype=np.intp)
        if edges.edge_count == 0:
            return partners
        columns = np.tile(np.arange(edges.edge_count), 2)
        incidence = csr_array(
            (
                np.ones(columns.size),
                (np.concatenate([edges.sources, edges.targets]), columns),
            ),
            shape=(node_count, edges.edge_count),
        )
        fewest = 1.0 if self.objective.is_perfect else 0.0
        is_chosen = BinaryProgram(-gains, [LinearConstraint(incidence, fewest, 1.0)]).minimize()
        if is_chosen is None:
            return partners
        sources, targets = edges.sources[is_chosen], edges.targets[is_chosen]
        partners[sources], partners[targets] = targets, sources
        return partners

    def _blossom(self, node_count: int, edges: EdgeList, gains: Float64Array) -> IndexArray:
        graph = WeightMatrix.from_edges(
            node_count, edges.sources, edges.targets, gains, EdgeDirection.UNDIRECTED
        )
        converted = self.converter.to_networkx(graph)
        import networkx

        # The stubs leave one parameter type unknown; the call itself is fully typed.
        matched = networkx.max_weight_matching(  # pyright: ignore[reportUnknownMemberType]
            converted,
            maxcardinality=self.objective.is_perfect,
            weight=self.converter.weight_attribute,
        )
        partners = np.full(node_count, -1, dtype=np.intp)
        for first, second in matched:
            partners[first], partners[second] = second, first
        return partners
