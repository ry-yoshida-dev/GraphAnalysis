from enum import Enum

import pytest
from dataclass_initializer import DataclassInitializer
from omegaconf import OmegaConf

from graph_analysis import (
    MethodConfig,
    MethodRegistry,
)
from graph_analysis.algorithms import (
    ArpackEigenSolver,
    ClusterAssignmentConfig,
    ClusterAssignmentMethod,
    CommunityDetectionConfig,
    CommunityDetectionMethod,
    EigenSolverConfig,
    EigenSolverMethod,
    LeidenCommunityDetector,
    LeidenObjective,
    LobpcgEigenSolver,
    SpectralClustering,
    SpectralTransform,
    TourOptimizationMethod,
    TourOptimizerConfig,
)
from graph_analysis.generators import (
    ErdosRenyiGraphModel,
    GraphModelConfig,
    GraphModelMethod,
    NeighborGraphConfig,
    NeighborGraphMethod,
)
from graph_analysis.layout import LayoutConfig, LayoutMethod
from graph_analysis.metrics import (
    BetweennessSolverConfig,
    BetweennessSolverMethod,
    CentralityConfig,
    CentralityMethod,
    KatzCentrality,
    PageRankCentrality,
)

# Methods whose implementation has a field without a default, with values for those fields.
REQUIRED: dict[Enum, dict[str, object | None]] = {
    NeighborGraphMethod.RADIUS: {"radius": 1.0},
    GraphModelMethod.ERDOS_RENYI: {"node_count": 10, "edge_probability": 0.5},
    GraphModelMethod.STOCHASTIC_BLOCK: {"node_blocks": [{"size": 5, "edge_probabilities": [0.5]}]},
    GraphModelMethod.BARABASI_ALBERT: {"node_count": 10, "attachment_count": 2},
}

FAMILIES: list[tuple[type[MethodConfig[Enum, object]], type[Enum]]] = [
    (CommunityDetectionConfig, CommunityDetectionMethod),  # type: ignore[list-item]
    (EigenSolverConfig, EigenSolverMethod),  # type: ignore[list-item]
    (ClusterAssignmentConfig, ClusterAssignmentMethod),  # type: ignore[list-item]
    (TourOptimizerConfig, TourOptimizationMethod),  # type: ignore[list-item]
    (BetweennessSolverConfig, BetweennessSolverMethod),  # type: ignore[list-item]
    (CentralityConfig, CentralityMethod),  # type: ignore[list-item]
    (NeighborGraphConfig, NeighborGraphMethod),  # type: ignore[list-item]
    (GraphModelConfig, GraphModelMethod),  # type: ignore[list-item]
    (LayoutConfig, LayoutMethod),  # type: ignore[list-item]
]
CASES = [(config, method) for config, methods in FAMILIES for method in methods]


@pytest.mark.parametrize(
    ("config", "method"), CASES, ids=[f"{c.__name__}-{m.name}" for c, m in CASES]
)
def test_every_method_has_an_implementation(
    config: type[MethodConfig[Enum, object]], method: Enum
) -> None:
    implementation = config(method, REQUIRED.get(method, {})).build()
    assert type(implementation) is config.implementations().get_implementation(method)
    assert config.from_implementation(implementation) == config(method, REQUIRED.get(method, {}))


def test_config_builds_from_a_section_written_by_value() -> None:
    section = OmegaConf.create({"method": "katz", "parameters": {"attenuation": 0.05}})
    config = DataclassInitializer.build(CentralityConfig, section)
    assert config.build() == KatzCentrality(attenuation=0.05)


def test_configs_are_equal_when_they_build_equal_implementations() -> None:
    assert CentralityConfig(CentralityMethod.PAGE_RANK, {"damping": 0.85}) == CentralityConfig(
        CentralityMethod.PAGE_RANK
    )
    assert CentralityConfig(CentralityMethod.PAGE_RANK, {"damping": 0.5}) != CentralityConfig(
        CentralityMethod.PAGE_RANK
    )
    assert CentralityConfig(CentralityMethod.PAGE_RANK).build() == PageRankCentrality()


def test_from_implementation_keeps_nested_settings() -> None:
    solver = ArpackEigenSolver(spectral_transform=SpectralTransform.SHIFT_INVERT)
    assert EigenSolverConfig.from_implementation(solver).build() == solver
    detector = LeidenCommunityDetector(LeidenObjective.CPM, resolution=0.2)
    assert CommunityDetectionConfig.from_implementation(detector).build() == detector


def test_nested_config_builds_from_a_section() -> None:
    section = OmegaConf.create(
        {
            "cluster_count": 3,
            "solver": {"method": "lobpcg", "parameters": {"max_iterations": 100}},
        }
    )
    clustering = DataclassInitializer.build(SpectralClustering, section)
    assert clustering.solver.build() == LobpcgEigenSolver(max_iterations=100)
    assert clustering == SpectralClustering(
        3, solver=EigenSolverConfig.from_implementation(LobpcgEigenSolver(max_iterations=100))
    )


def test_unknown_parameters_are_rejected() -> None:
    with pytest.raises(ValueError, match="Unexpected keys"):
        CentralityConfig(CentralityMethod.DEGREE, {"damping": 0.5})


def test_invalid_parameters_are_rejected_on_construction() -> None:
    with pytest.raises(ValueError, match="edge_probability"):
        GraphModelConfig(GraphModelMethod.ERDOS_RENYI, {"node_count": 10, "edge_probability": 2.0})


def test_from_implementation_rejects_unregistered_types() -> None:
    with pytest.raises(KeyError):
        CentralityConfig.from_implementation(ErdosRenyiGraphModel(10, 0.5))  # type: ignore[arg-type]


def test_registry_refuses_a_second_implementation() -> None:
    registry: MethodRegistry[CentralityMethod, object] = MethodRegistry()
    registry.register(CentralityMethod.DEGREE, int)
    with pytest.raises(TypeError, match="already"):
        registry.register(CentralityMethod.DEGREE, float)
