import math
from collections.abc import Callable

import pytest

from graph_analysis import (
    EdgeDirection,
)
from graph_analysis.algorithms import (
    AlphaExpansion,
    ArpackEigenSolver,
    ComponentFinder,
    GeneralMatcher,
    IndependentSetSolver,
    IntegerProgramTourOptimizer,
    KMeansClusterAssigner,
    LeidenCommunityDetector,
    LobpcgEigenSolver,
    LocalSearchTourOptimizer,
    LouvainCommunityDetector,
    NodeColorer,
    ShortestPathFinder,
    SpectralClustering,
    TopologicalSorter,
    TravelingSalesmanSolver,
)
from graph_analysis.conversion import IgraphConverter
from graph_analysis.generators import (
    EdgeWeighter,
    ErdosRenyiGraphModel,
    KNearestNeighborGraphBuilder,
    NodeBlock,
    StochasticBlockGraphModel,
)
from graph_analysis.layout import BipartiteLayout, ComponentPacker, LayeredLayout, StressLayout
from graph_analysis.metrics import (
    DegreeCentrality,
    KatzCentrality,
    LinearSystemSolver,
    Modularity,
    TriangleCount,
)
from graph_analysis.visualization import EdgeDrawer, LabelDrawer, NodeDrawer

INVALID_SETTINGS: dict[str, tuple[Callable[[], object], type[Exception]]] = {
    "boolean as count": (lambda: TopologicalSorter(minimum_batch_size=True), TypeError),
    "float as count": (lambda: TriangleCount(max_block_wedge_count=10.0), TypeError),  # type: ignore[arg-type]
    "string as enum": (lambda: ComponentFinder(connection="weak"), TypeError),  # type: ignore[arg-type]
    "number as flag": (lambda: DegreeCentrality(is_weighted=1), TypeError),  # type: ignore[arg-type]
    "NaN resolution": (lambda: Modularity(resolution=math.nan), ValueError),
    "NaN tolerance": (lambda: AlphaExpansion(cycle_tolerance=math.nan), ValueError),
    "string distance limit": (lambda: ShortestPathFinder(distance_limit="1"), TypeError),  # type: ignore[arg-type]
    "negative seed": (lambda: LeidenCommunityDetector(random_seed=-1), ValueError),
    "seed too large": (lambda: KMeansClusterAssigner(random_seed=2**32), ValueError),
    "string seed": (lambda: LouvainCommunityDetector(random_seed="0"), TypeError),  # type: ignore[arg-type]
    "NaN LOBPCG tolerance": (lambda: LobpcgEigenSolver(tolerance=math.nan), ValueError),
    "float Lanczos count": (lambda: ArpackEigenSolver(lanczos_vector_count=4.0), TypeError),  # type: ignore[arg-type]
    "NaN bandwidth": (lambda: EdgeWeighter(bandwidth=math.nan), ValueError),
    "dictionary as weighter": (
        lambda: KNearestNeighborGraphBuilder(weighter={}),  # type: ignore[arg-type]
        TypeError,
    ),
    "string node count": (lambda: ErdosRenyiGraphModel("10", 0.5), TypeError),  # type: ignore[arg-type]
    "float block size": (lambda: NodeBlock(2.0, (0.5,)), TypeError),  # type: ignore[arg-type]
    "NaN edge probability": (lambda: NodeBlock(2, (math.nan,)), ValueError),
    "tuple as block": (
        lambda: StochasticBlockGraphModel(((2, (0.5,)),)),  # type: ignore[arg-type]
        TypeError,
    ),
    "infinite default weight": (lambda: IgraphConverter(default_weight=math.inf), ValueError),
    "NaN attenuation": (lambda: KatzCentrality(attenuation=math.nan), ValueError),
    "float restart length": (lambda: LinearSystemSolver(restart_length=20.0), TypeError),  # type: ignore[arg-type]
    "float cluster count": (lambda: SpectralClustering(2.0), TypeError),  # type: ignore[arg-type]
    "NaN tolerance of stress": (lambda: StressLayout(tolerance=math.nan), ValueError),
    "zero component gap": (lambda: ComponentPacker(gap=0.0), ValueError),
    "zero layer gap": (lambda: LayeredLayout(layer_gap=0.0), ValueError),
    "negative aspect ratio": (lambda: BipartiteLayout(aspect_ratio=-1.0), ValueError),
    "opacity above one": (lambda: EdgeDrawer(opacity=1.5), ValueError),
    "width above maximum": (lambda: EdgeDrawer(width=5.0), ValueError),
    "zero diameter": (lambda: NodeDrawer(diameter=0.0), ValueError),
    "string color map": (lambda: NodeDrawer(value_color_map="viridis"), TypeError),  # type: ignore[arg-type]
    "zero font size": (lambda: LabelDrawer(font_size=0.0), ValueError),
    "negative perturbations": (lambda: LocalSearchTourOptimizer(-1), ValueError),
    "zero neighbors": (lambda: LocalSearchTourOptimizer(neighbor_count=0), ValueError),
    "zero time limit of tours": (
        lambda: IntegerProgramTourOptimizer(time_limit_seconds=0.0),
        ValueError,
    ),
    "number as closed": (lambda: TravelingSalesmanSolver(is_closed=1), TypeError),  # type: ignore[arg-type]
    "string objective": (lambda: GeneralMatcher("maximum_weight"), TypeError),  # type: ignore[arg-type]
    "NaN time limit of sets": (lambda: IndependentSetSolver(math.nan), ValueError),
    "zero time limit of colors": (lambda: NodeColorer(time_limit_seconds=0.0), ValueError),
    "string direction": (
        lambda: ErdosRenyiGraphModel(10, 0.5, direction="directed"),  # type: ignore[arg-type]
        TypeError,
    ),
}


@pytest.mark.parametrize("case", sorted(INVALID_SETTINGS))
def test_settings_reject_values_of_the_wrong_kind(case: str) -> None:
    build, error = INVALID_SETTINGS[case]
    with pytest.raises(error):
        build()


def test_valid_settings_build() -> None:
    assert ErdosRenyiGraphModel(10, 0.5, direction=EdgeDirection.DIRECTED).node_count == 10
