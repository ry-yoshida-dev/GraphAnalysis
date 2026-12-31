from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray, IndexArray
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator

from ...matrix.matrices.adjacency import AdjacencyMatrix
from ...matrix.matrices.weight import WeightMatrix
from ..flow.method import MaximumFlowMethod
from ..flow.terminal_cut.solver import TerminalCutSolver
from .costs import LabelCosts
from .edge_incidence import EdgeIncidence
from .pairwise import PairwiseCost
from .potts import PottsCost
from .result import Labeling


@dataclass(frozen=True)
class AlphaExpansion:
    """
    Labels of least energy found by alpha-expansion (Boykov et al., 2001).

    The energy sums the cost of every node's label and the pairwise cost of the labels at
    the ends of every edge: by default the Potts model, the edge's weight when its ends
    take different labels, where a node without a label differs from all. Each expansion
    move lets every node that may take a label switch to it at once, the best
    such move being a minimum cut (Kolmogorov and Zabih, 2004). A move is kept only if it
    lowers the energy. Moves repeat over the labels until every label in a row fails, a
    whole cycle lowers the energy by less than the tolerance, or the cycles run out. The
    result is within twice the optimum's energy for the Potts model, and within a constant
    factor for any metric.

    Attributes
    ----------
    max_cycles : int
        Largest number of cycles over the labels.
    cycle_tolerance : float
        Relative energy decrease of a cycle below which the moves stop; 0 runs until no
        move lowers the energy.
    method : MaximumFlowMethod
        Maximum flow algorithm of the moves.
    """

    max_cycles: int = 8
    cycle_tolerance: float = 1e-4
    method: MaximumFlowMethod = MaximumFlowMethod.DINIC

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(max_cycles=self.max_cycles)
        ParameterValidator.require_real_numbers(cycle_tolerance=self.cycle_tolerance)
        ParameterValidator.require_instances(MaximumFlowMethod, method=self.method)
        if self.max_cycles < 0:
            raise ValueError("max_cycles must be non-negative")
        if not self.cycle_tolerance >= 0.0:
            raise ValueError("cycle_tolerance must be non-negative")

    def solve(
        self,
        adjacency: AdjacencyMatrix,
        costs: LabelCosts,
        initial: ArrayLike | None = None,
        pairwise: PairwiseCost | None = None,
    ) -> Labeling:
        """
        Minimize the energy.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph whose edges carry the pairwise terms, listed as :meth:`AdjacencyMatrix.edges`
            lists them without self-loops; in a directed graph, the two directions of a
            pair of nodes are separate terms. Without a pairwise cost, the edge weights are
            the non-negative costs of a label change along each edge.
        costs : LabelCosts
            Allowed labels of every node with their costs.
        initial : ArrayLike | None
            Starting label of every node, with shape ``(N,)``, one of its allowed labels
            or -1 for nodes with none; ``None`` starts from the cheapest labels.
        pairwise : PairwiseCost | None
            Cost of the labels at the ends of every edge; ``None`` is the Potts model of
            the edge weights.

        Returns
        -------
        Labeling
            The labels and their energy.

        Raises
        ------
        ValueError
            If the graph and the costs differ in node count, a weight is negative, or the
            initial labels are not allowed.
        """
        if adjacency.node_count != costs.node_count:
            raise ValueError("the graph and the costs must have the same nodes")
        edges = adjacency.edges()
        is_pair = np.not_equal(edges.sources, edges.targets)
        first, second = edges.sources[is_pair], edges.targets[is_pair]
        weights: FloatArray = np.asarray(edges.weights[is_pair], dtype=np.float64)
        if pairwise is None and np.any(weights < 0.0):
            raise ValueError("edge weights must be non-negative")
        terms = PottsCost(weights) if pairwise is None else pairwise
        labels: IndexArray = (
            costs.minimum_labels() if initial is None else np.asarray(initial, dtype=np.intp).copy()
        )
        current = costs.costs_of(labels)
        energy = self._energy(current, labels, first, second, terms)
        incidence = EdgeIncidence.from_edges(first, second, costs.node_count)
        starts = costs.label_starts
        label_count = costs.label_count
        # Labels tried in a row without a move: once all fail, the labeling is final.
        failures = 0
        cycles = 0
        for _ in range(self.max_cycles):
            if failures >= label_count:
                break
            cycles += 1
            cycle_start = energy
            for label in range(label_count):
                if failures >= label_count:
                    break
                failures += 1
                entries = slice(starts.item(label), starts.item(label + 1))
                nodes = costs.nodes[entries]
                node_costs = costs.costs[entries]
                is_variable = np.not_equal(labels[nodes], label)
                nodes, node_costs = nodes[is_variable], node_costs[is_variable]
                if len(nodes) == 0:
                    continue
                switched = self._expand(
                    label, nodes, node_costs, labels, current, first, second, terms, incidence
                )
                if switched is None:
                    continue
                switched_nodes = nodes[switched]
                switched_costs = node_costs[switched]
                change = self._change(
                    label,
                    switched_nodes,
                    switched_costs,
                    labels,
                    current,
                    first,
                    second,
                    terms,
                    incidence,
                )
                # Only a decrease beyond rounding counts as a move.
                if change < -1e-12 * max(abs(energy), 1.0):
                    labels[switched_nodes] = label
                    current[switched_nodes] = switched_costs
                    energy += change
                    failures = 0
            if cycle_start - energy <= self.cycle_tolerance * abs(cycle_start):
                break
        # The running energy drifts by rounding; report it exactly.
        energy = self._energy(current, labels, first, second, terms)
        return Labeling(labels=labels, energy=energy, cycle_count=cycles)

    @staticmethod
    def _energy(
        current: FloatArray,
        labels: IndexArray,
        first: IndexArray,
        second: IndexArray,
        terms: PairwiseCost,
    ) -> float:
        """Return the data costs plus the pairwise costs."""
        edges = np.arange(len(first), dtype=np.intp)
        pair_costs = terms.costs(edges, labels[first], labels[second])
        return float(np.sum(current)) + float(np.sum(pair_costs))

    @staticmethod
    def _change(
        label: int,
        nodes: IndexArray,
        node_costs: FloatArray,
        labels: IndexArray,
        current: FloatArray,
        first: IndexArray,
        second: IndexArray,
        terms: PairwiseCost,
        incidence: EdgeIncidence,
    ) -> float:
        """Return the energy change of switching nodes to a label, from their edges."""
        edges = incidence.edges_of(nodes)
        incidence.marks[nodes] = True
        first_labels, second_labels = labels[first[edges]], labels[second[edges]]
        before = terms.costs(edges, first_labels, second_labels)
        after = terms.costs(
            edges,
            np.where(incidence.marks[first[edges]], label, first_labels),
            np.where(incidence.marks[second[edges]], label, second_labels),
        )
        incidence.marks[nodes] = False
        data = float(np.sum(node_costs)) - float(np.sum(current[nodes]))
        return data + float(np.sum(after)) - float(np.sum(before))

    def _expand(
        self,
        label: int,
        nodes: IndexArray,
        node_costs: FloatArray,
        labels: IndexArray,
        current: FloatArray,
        first: IndexArray,
        second: IndexArray,
        terms: PairwiseCost,
        incidence: EdgeIncidence,
    ) -> BoolArray | None:
        """
        Return which of the variable nodes the best expansion of a label switches.

        A node that may switch has x = 1 if it does. The pairwise term of an edge between
        two such nodes is
        E(x_i, x_j) = A + (C - A) x_i + (D - C) x_j + (B + C - A - D)(1 - x_i) x_j
        with A, B, C, D its values at (0, 0), (0, 1), (1, 0), (1, 1). The last term is an
        edge i -> j that the cut pays when i keeps and j switches; a negative coefficient
        is truncated to zero. Only the edges at the variable nodes enter the move.
        """
        count = len(nodes)
        index = incidence.index
        index[nodes] = np.arange(count, dtype=np.intp)
        edges = incidence.edges_of(nodes)
        edge_first, edge_second = first[edges], second[edges]
        first_index, second_index = index[edge_first], index[edge_second]
        index[nodes] = -1
        keep_costs = current[nodes].copy()
        switch_costs = node_costs.copy()
        first_labels, second_labels = labels[edge_first], labels[edge_second]
        # Edges with one variable end are costs of that end alone.
        for is_first_variable in (True, False):
            variable_index = first_index if is_first_variable else second_index
            fixed_index = second_index if is_first_variable else first_index
            chosen = np.flatnonzero(np.logical_and(variable_index >= 0, fixed_index < 0))
            ends = variable_index[chosen]
            switched = np.full(len(chosen), label, dtype=np.intp)
            kept_first, kept_second = first_labels[chosen], second_labels[chosen]
            if is_first_variable:
                switch = terms.costs(edges[chosen], switched, kept_second)
            else:
                switch = terms.costs(edges[chosen], kept_first, switched)
            keep_costs += np.bincount(
                ends, terms.costs(edges[chosen], kept_first, kept_second), minlength=count
            )
            switch_costs += np.bincount(ends, switch, minlength=count)
        chosen = np.flatnonzero(np.logical_and(first_index >= 0, second_index >= 0))
        i, j = first_index[chosen], second_index[chosen]
        pair_edges = edges[chosen]
        alphas = np.full(len(chosen), label, dtype=np.intp)
        both_first, both_second = first_labels[chosen], second_labels[chosen]
        a = terms.costs(pair_edges, both_first, both_second)
        b = terms.costs(pair_edges, both_first, alphas)
        c = terms.costs(pair_edges, alphas, both_second)
        d = terms.costs(pair_edges, alphas, alphas)
        # The constant A drops out; x_i and x_j carry C - A and D - C.
        switch_costs += np.bincount(i, c - a, minlength=count)
        switch_costs += np.bincount(j, d - c, minlength=count)
        lowest = np.minimum(keep_costs, switch_costs)
        switch_costs -= lowest
        keep_costs -= lowest
        if not (np.any(switch_costs > 0.0) or np.any(keep_costs > 0.0)):
            return None
        network = WeightMatrix.from_edges(count, i, j, np.maximum(b + c - a - d, 0.0))
        # The source side keeps: it pays the sink capacity, the keeping cost.
        cut = TerminalCutSolver(self.method).solve(network, switch_costs, keep_costs)
        switched_nodes = ~cut.is_source_side
        if not np.any(switched_nodes):
            return None
        return np.asarray(switched_nodes, dtype=np.bool_)
