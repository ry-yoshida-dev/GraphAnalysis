from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from scipy.sparse.linalg import eigs, eigsh

from ....graphs.graph import Graph
from ....matrices.type_alias import SparseMatrix
from ..centrality import Centrality
from ..scaling import CentralityScaling
from ..spectral_radius import cyclic_nodes

# ARPACK computes fewer eigenpairs than the matrix size minus one; smaller graphs go dense.
MINIMUM_ARPACK_SIZE = 3


@dataclass(frozen=True)
class EigenvectorCentrality(Centrality):
    """
    A node is central when central nodes point to it: the Perron eigenvector of ``W^T``.

    Computed with ARPACK, Lanczos for undirected and Arnoldi for directed graphs. On a
    graph that is not strongly connected the eigenvector concentrates on the dominant
    component, and nodes that no cycle reaches score zero; Katz centrality or PageRank
    avoid that.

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
    """

    is_weighted: bool = True
    scaling: CentralityScaling = CentralityScaling.UNIT_LENGTH
    tolerance: float = 0.0
    max_iterations: int | None = None
    random_seed: int | None = 0

    def __post_init__(self) -> None:
        if self.tolerance < 0.0:
            raise ValueError(f"tolerance must be non-negative, got {self.tolerance}")
        if self.max_iterations is not None and self.max_iterations < 1:
            raise ValueError(f"max_iterations must be positive, got {self.max_iterations}")

    def compute(self, graph: Graph) -> Float64Array:
        """
        Score every node.

        Parameters
        ----------
        graph : Graph
            Graph to analyze.

        Returns
        -------
        Float64Array
            Non-negative centrality of each node, with shape ``(N,)``. All zeros for a graph
            without a cycle of nonzero weights, such as a DAG or a graph without edges.

        Raises
        ------
        ValueError
            If the scores are weighted and a weight is negative.
        scipy.sparse.linalg.ArpackNoConvergence
            If ARPACK does not converge within ``max_iterations``.
        """
        if self.is_weighted and not graph.is_nonnegative:
            raise ValueError("eigenvector centrality needs non-negative weights")
        matrix = graph.weight_matrix.sparse if self.is_weighted else graph.adjacency_matrix.sparse
        operator = matrix.T.tocsr()
        # Without a cycle of nonzero weights the Perron eigenvalue is zero.
        if cyclic_nodes(operator).size == 0:
            return np.zeros(graph.node_count, dtype=np.float64)
        vector = self._perron_vector(operator, graph.is_directed)
        vector = vector if vector.sum() >= 0.0 else -vector
        return self.scaling.apply(np.maximum(vector, 0.0))

    def _perron_vector(self, matrix: SparseMatrix, is_directed: bool) -> Float64Array:
        size = matrix.shape[0]
        if size < MINIMUM_ARPACK_SIZE:
            values, vectors = np.linalg.eig(matrix.toarray())
            return np.real(vectors[:, int(np.argmax(np.real(values)))]).astype(np.float64)
        start = np.random.default_rng(self.random_seed).uniform(0.5, 1.0, size)
        if not is_directed:
            _, symmetric_vectors = eigsh(
                matrix, k=1, which="LA", v0=start, tol=self.tolerance, maxiter=self.max_iterations
            )
            return np.asarray(symmetric_vectors[:, 0], dtype=np.float64)
        _, vectors = eigs(
            matrix, k=1, which="LR", v0=start, tol=self.tolerance, maxiter=self.max_iterations
        )
        return np.real(vectors[:, 0]).astype(np.float64)
