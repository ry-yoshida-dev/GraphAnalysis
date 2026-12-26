from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import IndexArray
from parameter_validator import ParameterValidator

from ...graphs.graph import Graph
from ...matrices.laplacian_normalization import LaplacianNormalization
from .analyzer import SpectralAnalyzer
from .assignment.cluster_assigner import ClusterAssigner
from .assignment.cluster_assigners import DiscretizationClusterAssigner, KMeansClusterAssigner
from .assignment.method import ClusterAssignment
from .solving.parameters import EigenSolverParameters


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
    assignment : ClusterAssignment
        How embedded nodes are assigned to clusters.
    kmeans : KMeansClusterAssigner
        Settings of k-means assignment.
    discretization : DiscretizationClusterAssigner
        Settings of discretization assignment.
    solver : EigenSolverParameters
        Eigen solver and its settings.
    """

    cluster_count: int
    normalization: LaplacianNormalization = LaplacianNormalization.SYMMETRIC
    is_row_normalized: bool = True
    is_weighted: bool = True
    assignment: ClusterAssignment = ClusterAssignment.KMEANS
    kmeans: KMeansClusterAssigner = field(default_factory=KMeansClusterAssigner)
    discretization: DiscretizationClusterAssigner = field(
        default_factory=DiscretizationClusterAssigner
    )
    solver: EigenSolverParameters = field(default_factory=EigenSolverParameters)

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(cluster_count=self.cluster_count)
        ParameterValidator.require_instances(
            LaplacianNormalization, normalization=self.normalization
        )
        ParameterValidator.require_booleans(
            is_row_normalized=self.is_row_normalized, is_weighted=self.is_weighted
        )
        ParameterValidator.require_instances(ClusterAssignment, assignment=self.assignment)
        ParameterValidator.require_instances(KMeansClusterAssigner, kmeans=self.kmeans)
        ParameterValidator.require_instances(
            DiscretizationClusterAssigner, discretization=self.discretization
        )
        ParameterValidator.require_instances(EigenSolverParameters, solver=self.solver)
        if self.cluster_count < 1:
            raise ValueError(f"cluster_count must be positive, got {self.cluster_count}")

    @property
    def assigner(self) -> ClusterAssigner:
        """
        Assigner selected by :attr:`assignment`.

        Returns
        -------
        ClusterAssigner
            The configured assigner.
        """
        match self.assignment:
            case ClusterAssignment.KMEANS:
                return self.kmeans
            case ClusterAssignment.DISCRETIZATION:
                return self.discretization

    def fit(self, graph: Graph) -> IndexArray:
        """
        Cluster the nodes.

        Parameters
        ----------
        graph : Graph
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
        if graph.node_count < self.cluster_count:
            raise ValueError(
                f"cannot form {self.cluster_count} clusters from {graph.node_count} nodes"
            )
        analyzer = SpectralAnalyzer(self.normalization, self.is_weighted, self.solver)
        embedding = analyzer.laplacian_spectrum(graph, self.cluster_count).eigenvectors
        if self.is_row_normalized:
            norms = np.linalg.norm(embedding, axis=1, keepdims=True)
            embedding = np.divide(embedding, norms, out=np.zeros_like(embedding), where=norms > 0.0)
        return self.assigner.assign(embedding, self.cluster_count)
