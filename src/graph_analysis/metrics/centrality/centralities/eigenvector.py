from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator
from scipy.sparse.linalg import eigs, eigsh

from ....matrix.matrices.adjacency import AdjacencyMatrix
from ....matrix.type_alias import SparseMatrix
from ..centrality import Centrality
from ..method import CentralityMethod
from ..scaling import CentralityScaling
from ..spectral_radius import cyclic_nodes

# ARPACK's Arnoldi mode computes fewer eigenpairs than the matrix size minus one, and two
# are computed to check uniqueness; smaller graphs go dense.
MINIMUM_ARPACK_SIZE = 4


@dataclass(frozen=True)
class EigenvectorCentrality(Centrality, method=CentralityMethod.EIGENVECTOR):
    """
    A node is central when central nodes point to it: the Perron eigenvector of ``W^T``.

    Computed with ARPACK, Lanczos for undirected and Arnoldi for directed graphs. On a
    graph that is not strongly connected the eigenvector concentrates on the dominant
    component, and nodes that no cycle reaches score zero; Katz centrality or PageRank
    avoid that. When several components are equally dominant, such as two identical
    disconnected components, the dominant eigenvalue repeats and the eigenvector is not
    unique, so the scores are refused rather than returned for an arbitrary combination.

    Attributes
    ----------
    is_weighted : bool
        Whether edges pass on centrality in proportion to their weight. Weighted scores need
        non-negative weights.
    scaling : CentralityScaling
        How the eigenvector is scaled.
    tolerance : float
        Relative accuracy of the eigenvalue. Zero means machine precision.
    max_iterations : int | None
        Maximum number of ARPACK restarts. ``None`` lets ARPACK use ``10 N``.
    random_seed : int | None
        Seed of the starting vector, for reproducible results.
    is_uniqueness_checked : bool
        Whether to compute the second eigenvalue too and refuse a repeated dominant
        eigenvalue. On directed graphs this also refuses equally dominant components where
        one reaches the other, whose eigenvector is unique but numerically unreliable.
    degeneracy_tolerance : float
        Relative gap between the two largest eigenvalues below which they count as equal.
    """

    is_weighted: bool = True
    scaling: CentralityScaling = CentralityScaling.UNIT_LENGTH
    tolerance: float = 0.0
    max_iterations: int | None = None
    random_seed: int | None = 0
    is_uniqueness_checked: bool = True
    degeneracy_tolerance: float = 1e-8

    def __post_init__(self) -> None:
        ParameterValidator.require_booleans(
            is_weighted=self.is_weighted, is_uniqueness_checked=self.is_uniqueness_checked
        )
        ParameterValidator.require_instances(CentralityScaling, scaling=self.scaling)
        ParameterValidator.require_real_numbers(
            tolerance=self.tolerance, degeneracy_tolerance=self.degeneracy_tolerance
        )
        ParameterValidator.require_integers(max_iterations=self.max_iterations)
        ParameterValidator.require_seeds(random_seed=self.random_seed)
        if not self.degeneracy_tolerance >= 0.0:
            raise ValueError(
                f"degeneracy_tolerance must be non-negative, got {self.degeneracy_tolerance}"
            )
        if self.tolerance < 0.0:
            raise ValueError(f"tolerance must be non-negative, got {self.tolerance}")
        if self.max_iterations is not None and self.max_iterations < 1:
            raise ValueError(f"max_iterations must be positive, got {self.max_iterations}")

    def compute(self, adjacency: AdjacencyMatrix) -> Float64Array:
        """
        Score every node.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to analyze.

        Returns
        -------
        Float64Array
            Non-negative centrality of each node, with shape ``(N,)``. All zeros for a graph
            without a cycle of nonzero weights, such as a DAG or a graph without edges.

        Raises
        ------
        ValueError
            If the scores are weighted and a weight is negative, or the uniqueness check
            finds a repeated dominant eigenvalue.
        scipy.sparse.linalg.ArpackNoConvergence
            If ARPACK does not converge within ``max_iterations``.
        """
        if self.is_weighted and not adjacency.is_nonnegative:
            raise ValueError("eigenvector centrality needs non-negative weights")
        matrix = adjacency.sparse if self.is_weighted else adjacency.to_adjacency().sparse
        operator = matrix.T.tocsr()
        # Without a cycle of nonzero weights the Perron eigenvalue is zero.
        if cyclic_nodes(operator).size == 0:
            return np.zeros(adjacency.node_count, dtype=np.float64)
        values, vector = self._dominant_eigenpairs(operator, not adjacency.is_symmetric)
        if values.size > 1 and values[0] - values[1] <= self.degeneracy_tolerance * abs(values[0]):
            raise ValueError(
                "the dominant eigenvalue is repeated, so the eigenvector is not unique; this "
                "happens when several components are equally dominant. Compute the centrality "
                "per component, or use Katz centrality or PageRank"
            )
        vector = vector if vector.sum() >= 0.0 else -vector
        return self.scaling.apply(np.maximum(vector, 0.0))

    def _dominant_eigenpairs(
        self, matrix: SparseMatrix, is_directed: bool
    ) -> tuple[Float64Array, Float64Array]:
        # Real parts of the eigenvalues largest in real part, descending, and the Perron
        # vector of the first.
        size = matrix.shape[0]
        count = 2 if self.is_uniqueness_checked else 1
        if size < MINIMUM_ARPACK_SIZE:
            values, vectors = np.linalg.eig(matrix.toarray())
            order = np.argsort(-np.real(values), kind="stable")[:count]
            return (
                np.real(values[order]).astype(np.float64),
                np.real(vectors[:, order[0]]).astype(np.float64),
            )
        start = np.random.default_rng(self.random_seed).uniform(0.5, 1.0, size)
        if not is_directed:
            symmetric_values, symmetric_vectors = eigsh(
                matrix,
                k=count,
                which="LA",
                v0=start,
                tol=self.tolerance,
                maxiter=self.max_iterations,
            )
            order = np.argsort(-symmetric_values, kind="stable")
            return (
                np.asarray(symmetric_values[order], dtype=np.float64),
                np.asarray(symmetric_vectors[:, order[0]], dtype=np.float64),
            )
        values, vectors = eigs(
            matrix, k=count, which="LR", v0=start, tol=self.tolerance, maxiter=self.max_iterations
        )
        order = np.argsort(-np.real(values), kind="stable")
        return (
            np.real(values[order]).astype(np.float64),
            np.real(vectors[:, order[0]]).astype(np.float64),
        )
