from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from ...graphs.graph import Graph
from ...matrices.laplacian_normalization import LaplacianNormalization
from .decomposition import SpectralDecomposition
from .solving.parameters import EigenSolverParameters
from .spectrum_end import SpectrumEnd

FIEDLER_INDEX = 1


@dataclass(frozen=True)
class SpectralAnalyzer:
    """
    Eigenpairs of the Laplacian and adjacency matrices of an undirected graph.

    The random walk Laplacian is not symmetric, but it is similar to the symmetric one:
    both share their eigenvalues, and an eigenvector ``u`` of the symmetric Laplacian gives
    the random walk eigenvector ``D^(-1/2) u``. Its spectrum is computed that way, so every
    normalization runs through a symmetric solver.

    Attributes
    ----------
    normalization : LaplacianNormalization
        Scaling of the Laplacian.
    is_weighted : bool
        Whether to use the edge weights, or one for every edge.
    solver : EigenSolverParameters
        Eigen solver and its settings.
    """

    normalization: LaplacianNormalization = LaplacianNormalization.UNNORMALIZED
    is_weighted: bool = True
    solver: EigenSolverParameters = field(default_factory=EigenSolverParameters)

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(
            LaplacianNormalization, normalization=self.normalization
        )
        ParameterValidator.require_booleans(is_weighted=self.is_weighted)
        ParameterValidator.require_instances(EigenSolverParameters, solver=self.solver)

    def laplacian_spectrum(
        self, graph: Graph, count: int, end: SpectrumEnd = SpectrumEnd.SMALLEST
    ) -> SpectralDecomposition:
        """
        Eigenpairs of the Laplacian.

        Parameters
        ----------
        graph : Graph
            Undirected graph.
        count : int
            Number of eigenpairs, from one to the number of nodes.
        end : SpectrumEnd
            Which end of the spectrum.

        Returns
        -------
        SpectralDecomposition
            The eigenpairs, ascending. Random walk eigenvectors are scaled to unit length.

        Raises
        ------
        ValueError
            If the graph is directed or ``count`` is out of range for the solver.
        """
        _require_undirected(graph)
        is_random_walk = self.normalization is LaplacianNormalization.RANDOM_WALK
        normalization = LaplacianNormalization.SYMMETRIC if is_random_walk else self.normalization
        laplacian = graph.laplacian_matrix(normalization, is_weighted=self.is_weighted)
        lower_bound = 0.0 if laplacian.is_positive_semidefinite else None
        solver = self.solver.build_solver(graph.node_count, count)
        decomposition = solver.solve(laplacian.sparse, count, end, lower_bound)
        if not is_random_walk:
            return decomposition
        degrees = graph.degrees(is_weighted=self.is_weighted)
        # A node of degree zero has zero rows in both Laplacians, so its coordinate is kept.
        scale = np.divide(1.0, np.sqrt(degrees), out=np.ones_like(degrees), where=degrees > 0.0)
        vectors = decomposition.eigenvectors * scale[:, np.newaxis]
        norms = np.linalg.norm(vectors, axis=0)
        vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0.0)
        return SpectralDecomposition.from_unsorted(decomposition.eigenvalues, vectors)

    def adjacency_spectrum(
        self, graph: Graph, count: int, end: SpectrumEnd = SpectrumEnd.LARGEST
    ) -> SpectralDecomposition:
        """
        Eigenpairs of the weight matrix, or of the adjacency matrix when unweighted.

        Parameters
        ----------
        graph : Graph
            Undirected graph.
        count : int
            Number of eigenpairs, from one to the number of nodes.
        end : SpectrumEnd
            Which end of the spectrum.

        Returns
        -------
        SpectralDecomposition
            The eigenpairs, ascending.

        Raises
        ------
        ValueError
            If the graph is directed or ``count`` is out of range for the solver.
        """
        _require_undirected(graph)
        matrix = graph.weight_matrix.sparse if self.is_weighted else graph.adjacency_matrix.sparse
        solver = self.solver.build_solver(graph.node_count, count)
        return solver.solve(matrix, count, end)

    def algebraic_connectivity(self, graph: Graph) -> float:
        """
        Second-smallest Laplacian eigenvalue (Fiedler).

        Positive exactly when the graph is connected; the larger it is, the harder the
        graph is to cut apart.

        Parameters
        ----------
        graph : Graph
            Undirected graph with at least two nodes.

        Returns
        -------
        float
            The eigenvalue.

        Raises
        ------
        ValueError
            If the graph is directed or has fewer than two nodes.
        """
        return float(self._fiedler_pair(graph).eigenvalues[FIEDLER_INDEX])

    def fiedler_vector(self, graph: Graph) -> Float64Array:
        """
        Eigenvector of the second-smallest Laplacian eigenvalue.

        Its signs split the graph into two parts joined by few edges, an approximate
        minimum ratio cut; sorting the nodes by it gives a spectral ordering.

        Parameters
        ----------
        graph : Graph
            Undirected graph with at least two nodes.

        Returns
        -------
        Float64Array
            Unit vector with shape ``(N,)``.

        Raises
        ------
        ValueError
            If the graph is directed or has fewer than two nodes.
        """
        return self._fiedler_pair(graph).eigenvectors[:, FIEDLER_INDEX]

    def embedding(self, graph: Graph, dimension: int) -> Float64Array:
        """
        Spectral embedding of the nodes (Laplacian eigenmaps).

        Node ``v`` is placed at row ``v`` of the eigenvectors of the second to the
        ``dimension + 1``-th smallest Laplacian eigenvalues. The first eigenvector is
        dropped because it is constant on every component of a connected graph.

        Parameters
        ----------
        graph : Graph
            Undirected graph.
        dimension : int
            Number of coordinates per node, less than the number of nodes.

        Returns
        -------
        Float64Array
            Coordinates with shape ``(N, dimension)``.

        Raises
        ------
        ValueError
            If the graph is directed or ``dimension`` is out of range.
        """
        if not 1 <= dimension < graph.node_count:
            raise ValueError(f"dimension must lie in [1, {graph.node_count - 1}], got {dimension}")
        decomposition = self.laplacian_spectrum(graph, dimension + 1)
        return decomposition.eigenvectors[:, 1:]

    def _fiedler_pair(self, graph: Graph) -> SpectralDecomposition:
        if graph.node_count < FIEDLER_INDEX + 1:
            raise ValueError(f"the Fiedler pair needs at least 2 nodes, got {graph.node_count}")
        return self.laplacian_spectrum(graph, FIEDLER_INDEX + 1)


def _require_undirected(graph: Graph) -> None:
    if graph.is_directed:
        raise ValueError(
            "spectral analysis needs a symmetric matrix; call to_undirected() on the graph"
        )
