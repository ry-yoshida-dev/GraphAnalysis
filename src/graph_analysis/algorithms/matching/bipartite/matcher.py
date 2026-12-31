from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray
from parameter_validator import ParameterValidator
from scipy.sparse import csgraph, csr_array

from ....matrix.coordinates import coordinate_matrix
from ....matrix.matrices.biadjacency import BiadjacencyMatrix
from ....matrix.type_alias import SparseMatrix
from .objective import BipartiteMatchingObjective
from .result import BipartiteMatching

SMALLEST_POSITIVE = float(np.finfo(np.float64).smallest_subnormal)


@dataclass(frozen=True)
class BipartiteMatcher:
    """
    Optimal matchings of a bipartite graph.

    SciPy's assignment solver drops edges of weight zero. All full matchings have the same
    number of pairs, so adding one constant to every weight changes every total by the same
    amount; the weights are shifted to be positive before solving and the totals are
    reported in the original weights.

    Attributes
    ----------
    objective : BipartiteMatchingObjective
        What the matching optimizes.
    """

    objective: BipartiteMatchingObjective = BipartiteMatchingObjective.MAXIMUM_CARDINALITY

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(BipartiteMatchingObjective, objective=self.objective)

    def match(self, biadjacency: BiadjacencyMatrix) -> BipartiteMatching:
        """
        Compute a matching.

        Parameters
        ----------
        biadjacency : BiadjacencyMatrix
            Graph to match.

        Returns
        -------
        BipartiteMatching
            The optimal matching.

        Raises
        ------
        ValueError
            If a full matching is asked for and none exists.
        """
        matrix = biadjacency.sparse
        left_matches: IndexArray
        right_matches: IndexArray
        match self.objective:
            case BipartiteMatchingObjective.MAXIMUM_CARDINALITY:
                # "column" gives the right node matched to each left node.
                left_matches = csgraph.maximum_bipartite_matching(
                    matrix, perm_type="column"
                ).astype(np.intp)
                right_matches = self._inverse(left_matches, biadjacency.right_count)
            case BipartiteMatchingObjective.MINIMUM_WEIGHT_FULL:
                left_matches, right_matches = self._full_matching(matrix, is_maximized=False)
            case BipartiteMatchingObjective.MAXIMUM_WEIGHT_FULL:
                left_matches, right_matches = self._full_matching(matrix, is_maximized=True)
            case BipartiteMatchingObjective.MAXIMUM_WEIGHT:
                left_matches, right_matches = self._maximum_weight_matching(matrix)
        lefts = np.flatnonzero(left_matches >= 0)
        weights = biadjacency.entries(lefts, left_matches[lefts])
        return BipartiteMatching(left_matches, right_matches, float(weights.sum()))

    @staticmethod
    def _inverse(matches: IndexArray, size: int) -> IndexArray:
        inverse = np.full(size, -1, dtype=np.intp)
        is_matched = matches >= 0
        inverse[matches[is_matched]] = np.flatnonzero(is_matched)
        return inverse

    @staticmethod
    def _without_zero_weights(matrix: SparseMatrix) -> SparseMatrix:
        # SciPy drops explicitly stored zeros as non-edges. Raising them to the smallest
        # positive float keeps them as edges and leaves every other weight bit for bit, unlike
        # a shift of all weights, which rounds weights of very different magnitudes together.
        # It only breaks exact ties between matchings, in favor of fewer zero-weight edges.
        stored: SparseMatrix = csr_array(matrix, copy=True)
        stored.data = np.where(stored.data == 0.0, SMALLEST_POSITIVE, stored.data)
        return stored

    @staticmethod
    def _full_matching(matrix: SparseMatrix, is_maximized: bool) -> tuple[IndexArray, IndexArray]:
        left_count, right_count = matrix.shape
        if left_count == 0 or right_count == 0:
            return np.full(left_count, -1, dtype=np.intp), np.full(right_count, -1, dtype=np.intp)
        # Negation is exact, and SciPy accepts negative weights.
        oriented: SparseMatrix = csr_array(-matrix) if is_maximized else matrix
        rows, columns = csgraph.min_weight_full_bipartite_matching(
            BipartiteMatcher._without_zero_weights(oriented)
        )
        left_matches = np.full(left_count, -1, dtype=np.intp)
        left_matches[rows] = columns
        return left_matches, BipartiteMatcher._inverse(left_matches, right_count)

    @staticmethod
    def _maximum_weight_matching(matrix: SparseMatrix) -> tuple[IndexArray, IndexArray]:
        left_count, right_count = matrix.shape
        if left_count == 0 or right_count == 0:
            return np.full(left_count, -1, dtype=np.intp), np.full(right_count, -1, dtype=np.intp)
        # Left node i may pair with a stand-in right node instead, and right node j with a
        # stand-in left node, both at weight zero; stand-ins pair with each other wherever the
        # original pair is an edge, so that every matching of the original extends to a full one.
        extended = BipartiteMatcher._with_explicit_diagonals(matrix, left_count, right_count)
        left_matches, _ = BipartiteMatcher._full_matching(extended, is_maximized=True)
        matches = left_matches[:left_count]
        matches = np.where(matches < right_count, matches, -1).astype(np.intp)
        return matches, BipartiteMatcher._inverse(matches, right_count)

    @staticmethod
    def _with_explicit_diagonals(
        matrix: SparseMatrix, left_count: int, right_count: int
    ) -> SparseMatrix:
        original = matrix.tocoo()
        transposed = matrix.T.tocoo()
        left_nodes = np.arange(left_count)
        right_nodes = np.arange(right_count)
        rows = np.concatenate(
            [original.row, left_nodes, left_count + right_nodes, left_count + transposed.row]
        )
        columns = np.concatenate(
            [original.col, right_count + left_nodes, right_nodes, right_count + transposed.col]
        )
        values = np.concatenate(
            [original.data, np.zeros(left_count), np.zeros(right_count), np.zeros(transposed.nnz)]
        )
        size = left_count + right_count
        return coordinate_matrix(values, rows, columns, (size, size))
