from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray, IndexArray
from numpy.typing import ArrayLike

from ...graphs.graph import Graph
from ..flow.method import MaximumFlowMethod
from ..flow.terminal_solver import TerminalCutSolver
from .costs import LabelCosts
from .result import Labeling


@dataclass(frozen=True)
class AlphaExpansion:
    """
    Labels of least Potts energy found by alpha-expansion (Boykov et al., 2001).

    The energy sums the cost of every node's label and, for every edge whose ends take
    different labels, the edge's weight; a node without a label differs from all. Each
    expansion move lets every node that may take a label switch to it at once, the best
    such move being a minimum cut (Kolmogorov and Zabih, 2004). A move is kept only if it
    lowers the energy. Moves repeat over the labels until every label in a row fails, a
    whole cycle lowers the energy by less than the tolerance, or the cycles run out. The
    result is within twice the optimum's energy for non-negative weights.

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
        if self.max_cycles < 0:
            raise ValueError("max_cycles must be non-negative")
        if not self.cycle_tolerance >= 0.0:
            raise ValueError("cycle_tolerance must be non-negative")

    def solve(self, graph: Graph, costs: LabelCosts, initial: ArrayLike | None = None) -> Labeling:
        """
        Minimize the Potts energy.

        Parameters
        ----------
        graph : Graph
            Graph whose edge weights are the non-negative costs of a label change along
            each edge. Self-loops are ignored; in a directed graph, the two directions of
            a pair of nodes add up.
        costs : LabelCosts
            Allowed labels of every node with their costs.
        initial : ArrayLike | None
            Starting label of every node, with shape ``(N,)``, one of its allowed labels
            or -1 for nodes with none; ``None`` starts from the cheapest labels.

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
        if graph.node_count != costs.node_count:
            raise ValueError("the graph and the costs must have the same nodes")
        edges = graph.edges()
        is_pair = np.not_equal(edges.sources, edges.targets)
        first, second = edges.sources[is_pair], edges.targets[is_pair]
        weights: FloatArray = np.asarray(edges.weights[is_pair], dtype=np.float64)
        if np.any(weights < 0.0):
            raise ValueError("edge weights must be non-negative")
        labels: IndexArray = (
            costs.minimum_labels() if initial is None else np.asarray(initial, dtype=np.intp).copy()
        )
        current = costs.costs_of(labels)
        energy = self._energy(current, labels, first, second, weights)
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
                moved = self._expand(
                    label,
                    costs.nodes[entries],
                    costs.costs[entries],
                    labels,
                    current,
                    first,
                    second,
                    weights,
                )
                if moved is None:
                    continue
                new_labels, new_current = moved
                new_energy = self._energy(new_current, new_labels, first, second, weights)
                # Only a decrease beyond rounding counts as a move.
                if new_energy < energy - 1e-12 * max(abs(energy), 1.0):
                    labels, current, energy = new_labels, new_current, new_energy
                    failures = 0
            if cycle_start - energy <= self.cycle_tolerance * abs(cycle_start):
                break
        return Labeling(labels=labels, energy=energy, cycle_count=cycles)

    @staticmethod
    def _energy(
        current: FloatArray,
        labels: IndexArray,
        first: IndexArray,
        second: IndexArray,
        weights: FloatArray,
    ) -> float:
        """Return the data costs plus the weights of the edges across labels."""
        is_cut = np.not_equal(labels[first], labels[second])
        return float(np.sum(current)) + float(np.sum(weights[is_cut]))

    def _expand(
        self,
        label: int,
        nodes: IndexArray,
        node_costs: FloatArray,
        labels: IndexArray,
        current: FloatArray,
        first: IndexArray,
        second: IndexArray,
        weights: FloatArray,
    ) -> tuple[IndexArray, FloatArray] | None:
        """
        Return the labels and costs after the best expansion of a label, if any.

        A node that may switch has x = 1 if it does. The Potts term of an edge of weight
        w between two such nodes is
        E(x_i, x_j) = A + (C - A) x_i + (D - C) x_j + (B + C - A - D)(1 - x_i) x_j
        with A, B, C, D its values at (0, 0), (0, 1), (1, 0), (1, 1): A = w if their
        labels differ, B = C = w, D = 0. The last term is an edge i -> j that the cut
        pays when i keeps and j switches.
        """
        is_variable = np.not_equal(labels[nodes], label)
        nodes, node_costs = nodes[is_variable], node_costs[is_variable]
        count = len(nodes)
        if count == 0:
            return None
        index = np.full(len(labels), -1, dtype=np.intp)
        index[nodes] = np.arange(count, dtype=np.intp)
        keep_costs = current[nodes].copy()
        switch_costs = node_costs.copy()
        first_index, second_index = index[first], index[second]
        # Edges with one variable end are costs of that end alone.
        for variable, fixed, variable_index, fixed_index in (
            (first, second, first_index, second_index),
            (second, first, second_index, first_index),
        ):
            is_single = np.logical_and(variable_index >= 0, fixed_index < 0)
            ends = variable_index[is_single]
            fixed_labels = labels[fixed[is_single]]
            single_weights = weights[is_single]
            keep_costs += np.bincount(
                ends,
                single_weights * np.not_equal(labels[variable[is_single]], fixed_labels),
                minlength=count,
            )
            switch_costs += np.bincount(
                ends, single_weights * np.not_equal(label, fixed_labels), minlength=count
            )
        is_both = np.logical_and(first_index >= 0, second_index >= 0)
        i, j = first_index[is_both], second_index[is_both]
        both_weights = weights[is_both]
        kept = both_weights * np.not_equal(labels[first[is_both]], labels[second[is_both]])
        switch_costs += np.bincount(i, both_weights - kept, minlength=count)
        switch_costs -= np.bincount(j, both_weights, minlength=count)
        lowest = np.minimum(keep_costs, switch_costs)
        switch_costs -= lowest
        keep_costs -= lowest
        if not (np.any(switch_costs > 0.0) or np.any(keep_costs > 0.0)):
            return None
        network = Graph.from_edges(count, i, j, 2.0 * both_weights - kept)
        # The source side keeps: it pays the sink capacity, the keeping cost.
        cut = TerminalCutSolver(self.method).solve(network, switch_costs, keep_costs)
        switched = ~cut.is_source_side
        if not np.any(switched):
            return None
        new_labels = labels.copy()
        new_labels[nodes[switched]] = label
        new_current = current.copy()
        new_current[nodes[switched]] = node_costs[switched]
        return new_labels, new_current
