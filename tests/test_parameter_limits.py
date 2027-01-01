from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from graph_analysis.algorithms import (
    ArpackEigenSolver,
    AutomaticEigenSolver,
    DiscretizationClusterAssigner,
    IndependentSetSolver,
    KMeansClusterAssigner,
    LeidenCommunityDetector,
    LobpcgEigenSolver,
    LouvainCommunityDetector,
    NearestSourceFinder,
    NodeColorer,
    ShortestPathFinder,
    SpectralClustering,
    TopologicalSorter,
)
from graph_analysis.generators import (
    BarabasiAlbertGraphModel,
    EdgeWeighter,
    EdgeWeighting,
    ErdosRenyiGraphModel,
    KNearestNeighborGraphBuilder,
    MinkowskiDistance,
    NodeBlock,
    RadiusNeighborGraphBuilder,
)
from graph_analysis.layout import BipartiteLayout, ForceDirectedLayout, LayeredLayout, StressLayout
from graph_analysis.metrics import (
    ClosenessCentrality,
    CoreNumber,
    EigenvectorCentrality,
    IgraphBetweennessSolver,
    KatzCentrality,
    LinearSystemSolver,
    Modularity,
    NetworkxBetweennessSolver,
    PageRankCentrality,
    TriangleCount,
)
from graph_analysis.visualization import EdgeDrawer, LabelDrawer, NodeDrawer

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

# Settings, field, the last accepted value and the first rejected one.
LIMITS: list[tuple[DataclassInstance, str, float, float]] = [
    (ArpackEigenSolver(), "tolerance", 0.0, -1e-9),
    (ArpackEigenSolver(), "max_iterations", 1, 0),
    (ArpackEigenSolver(), "lanczos_vector_count", 2, 1),
    (ArpackEigenSolver(), "fill_ratio_limit", 1e-9, 0.0),
    (ArpackEigenSolver(), "relative_shift", 1e-9, 0.0),
    (AutomaticEigenSolver(), "dense_size_limit", 0, -1),
    (BarabasiAlbertGraphModel(100, 2), "attachment_count", 1, 0),
    (BarabasiAlbertGraphModel(100, 2), "attachment_count", 99, 100),
    (BipartiteLayout(), "iteration_count", 0, -1),
    (ClosenessCentrality(), "batch_size", 1, 0),
    (CoreNumber(), "minimum_batch_size", 1, 0),
    (DiscretizationClusterAssigner(), "restart_count", 1, 0),
    (DiscretizationClusterAssigner(), "max_iterations", 1, 0),
    (DiscretizationClusterAssigner(), "tolerance", 0.0, -1e-9),
    (EdgeDrawer(), "opacity", 0.0, -0.1),
    (EdgeDrawer(), "opacity", 1.0, 1.1),
    (EdgeDrawer(), "unhighlighted_opacity", 0.0, -0.1),
    (EdgeDrawer(), "unhighlighted_opacity", 1.0, 1.1),
    (EdgeDrawer(), "highlight_width", 0.0, -0.1),
    (EdgeDrawer(), "arrow_size", 1e-9, 0.0),
    (EdgeDrawer(), "width", 4.0, 4.1),
    (EdgeWeighter(EdgeWeighting.GAUSSIAN), "bandwidth", 1e-9, 0.0),
    (EigenvectorCentrality(), "tolerance", 0.0, -1e-9),
    (EigenvectorCentrality(), "max_iterations", 1, 0),
    (EigenvectorCentrality(), "degeneracy_tolerance", 0.0, -1e-9),
    (ErdosRenyiGraphModel(10, 0.5), "edge_probability", 0.0, -0.1),
    (ErdosRenyiGraphModel(10, 0.5), "edge_probability", 1.0, 1.1),
    (ForceDirectedLayout(), "iteration_count", 1, 0),
    (IgraphBetweennessSolver(1.0), "path_length_cutoff", 1e-9, 0.0),
    (IndependentSetSolver(), "time_limit_seconds", 1e-9, 0.0),
    (KMeansClusterAssigner(), "restart_count", 1, 0),
    (KMeansClusterAssigner(), "max_iterations", 1, 0),
    (KMeansClusterAssigner(), "tolerance", 0.0, -1e-9),
    (KNearestNeighborGraphBuilder(), "neighbor_count", 1, 0),
    (KatzCentrality(), "attenuation", 1e-9, 0.0),
    (KatzCentrality(), "bias", 1e-9, 0.0),
    (LabelDrawer(), "outline_width", 0.0, -0.1),
    (LayeredLayout(), "node_gap", 1e-9, 0.0),
    (LayeredLayout(), "max_iterations", 1, 0),
    (LeidenCommunityDetector(), "resolution", 1e-9, 0.0),
    (LeidenCommunityDetector(), "beta", 1e-9, 0.0),
    (LeidenCommunityDetector(), "iteration_count", 1, 0),
    (LinearSystemSolver(), "tolerance", 1e-15, 0.0),
    (LinearSystemSolver(), "max_iterations", 1, 0),
    (LinearSystemSolver(), "restart_length", 1, 0),
    (LinearSystemSolver(), "stagnation_ratio", 1.0, 1.1),
    (LobpcgEigenSolver(), "tolerance", 1e-15, 0.0),
    (LobpcgEigenSolver(), "max_iterations", 1, 0),
    (LouvainCommunityDetector(), "resolution", 1e-9, 0.0),
    (LouvainCommunityDetector(), "threshold", 1e-9, 0.0),
    (LouvainCommunityDetector(), "max_level", 1, 0),
    (MinkowskiDistance(), "order", 1.0, 0.9),
    (Modularity(), "resolution", 1e-9, 0.0),
    (NearestSourceFinder(), "distance_limit", 1e-9, 0.0),
    (NetworkxBetweennessSolver(), "sample_count", 1, 0),
    (NodeBlock(2, (0.5,)), "size", 0, -1),
    (NodeColorer(), "time_limit_seconds", 1e-9, 0.0),
    (NodeDrawer(), "outline_width", 0.0, -0.1),
    (NodeDrawer(), "highlight_width", 0.0, -0.1),
    (PageRankCentrality(), "damping", 0.0, -0.1),
    (PageRankCentrality(), "damping", 0.999, 1.0),
    (RadiusNeighborGraphBuilder(1.0), "radius", 1e-9, 0.0),
    (ShortestPathFinder(), "distance_limit", 1e-9, 0.0),
    (SpectralClustering(2), "cluster_count", 1, 0),
    (StressLayout(), "max_iterations", 1, 0),
    (StressLayout(), "tolerance", 0.0, -1e-9),
    (TopologicalSorter(), "minimum_batch_size", 1, 0),
    (TriangleCount(), "max_block_wedge_count", 1, 0),
]


@pytest.mark.parametrize(
    ("settings", "name", "accepted", "rejected"),
    LIMITS,
    ids=[f"{type(settings).__name__}-{name}-{bad}" for settings, name, _, bad in LIMITS],
)
def test_a_setting_is_accepted_up_to_its_limit(
    settings: DataclassInstance, name: str, accepted: float, rejected: float
) -> None:
    assert getattr(replace(settings, **{name: accepted}), name) == accepted
    with pytest.raises(ValueError, match=name):
        replace(settings, **{name: rejected})
