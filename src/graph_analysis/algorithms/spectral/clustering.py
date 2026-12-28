from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import IndexArray
from parameter_validator import ParameterValidator

from ...matrix.laplacian_normalization import LaplacianNormalization
from ...matrix.matrices.adjacency import AdjacencyMatrix
from .analyzer import SpectralAnalyzer
from .assignment.cluster_assigner import ClusterAssigner
from .assignment.config import ClusterAssignmentConfig
from .assignment.method import ClusterAssignmentMethod
from .solving.config import EigenSolverConfig
from .solving.method import EigenSolverMethod


@dataclass(frozen=True)
class SpectralClustering:
    """
    Partitions an undirected graph into clusters joined by few, light edges.

    Embeds the nodes in the eigenvectors of the ``cluster_count`` smallest Laplacian
    eigenvalues, then assigns the embedded nodes to clusters. With the symmetric Laplacian
    and row normalization this is the algorithm of Ng, Jordan and Weiss; with the random
    walk Laplacian it relaxes the normalized cut of Shi and Malik.

    Attributes
    ----------
    cluster_count : int
        Number of clusters, at least one.
    normalization : LaplacianNormalization
        Laplacian whose eigenvectors form the embedding.
    is_row_normalized : bool
        Whether to scale every embedded node to unit length before assignment, which makes
        the clusters of the symmetric Laplacian separable.
    is_weighted : bool
        Whether to use the edge weights, or one for every edge.
    assignment : ClusterAssignmentConfig
        How embedded nodes are assigned to clusters, and its parameters.
    solver : EigenSolverConfig
        Eigen solver and its parameters.
    """

    cluster_count: int
    normalization: LaplacianNormalization = LaplacianNormalization.SYMMETRIC
    is_row_normalized: bool = True
    is_weighted: bool = True
    assignment: ClusterAssignmentConfig = field(
        default_factory=lambda: ClusterAssignmentConfig(ClusterAssignmentMethod.KMEANS)
    )
    solver: EigenSolverConfig = field(
        default_factory=lambda: EigenSolverConfig(EigenSolverMethod.AUTO)
    )

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(cluster_count=self.cluster_count)
        ParameterValidator.require_instances(
            LaplacianNormalization, normalization=self.normalization
        )
        ParameterValidator.require_booleans(
            is_row_normalized=self.is_row_normalized, is_weighted=self.is_weighted
        )
        ParameterValidator.require_instances(ClusterAssignmentConfig, assignment=self.assignment)
        ParameterValidator.require_instances(EigenSolverConfig, solver=self.solver)
        if self.cluster_count < 1:
            raise ValueError(f"cluster_count must be positive, got {self.cluster_count}")

    @property
    def assigner(self) -> ClusterAssigner:
        """
        Assigner built from :attr:`assignment`.

        Returns
        -------
        ClusterAssigner
            The configured assigner.
        """
        return self.assignment.build()

    def fit(self, adjacency: AdjacencyMatrix) -> IndexArray:
        """
        Cluster the nodes.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Undirected graph with at least ``cluster_count`` nodes.

        Returns
        -------
        IndexArray
            Cluster of each node, from ``0`` to ``cluster_count - 1``, with shape ``(N,)``.

        Raises
        ------
        ValueError
            If the graph is directed or has fewer nodes than clusters.
        """
        if adjacency.node_count < self.cluster_count:
            raise ValueError(
                f"cannot form {self.cluster_count} clusters from {adjacency.node_count} nodes"
            )
        analyzer = SpectralAnalyzer(self.normalization, self.is_weighted, self.solver)
        embedding = analyzer.laplacian_spectrum(adjacency, self.cluster_count).eigenvectors
        if self.is_row_normalized:
            norms = np.linalg.norm(embedding, axis=1, keepdims=True)
            embedding = np.divide(embedding, norms, out=np.zeros_like(embedding), where=norms > 0.0)
        return self.assigner.assign(embedding, self.cluster_count)
