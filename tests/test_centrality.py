import numpy as np
import pytest

from graph_analysis import (
    AdjacencyMatrix,
    DegreeDirection,
    EdgeDirection,
    TransitionMatrix,
    WeightMatrix,
)
from graph_analysis.metrics import (
    BetweennessCentrality,
    BetweennessSolverConfig,
    BetweennessSolverMethod,
    ClosenessCentrality,
    ClosenessVariant,
    DanglingNodePolicy,
    DegreeCentrality,
    EigenvectorCentrality,
    KatzCentrality,
    LinearSystemMethod,
    LinearSystemSolver,
    PageRankCentrality,
)
from graph_analysis.metrics.centrality.cyclic_core import CyclicCore

from .conftest import random_graph
from .networkx_reference import NetworkxReference


@pytest.mark.parametrize("method", list(LinearSystemMethod), ids=lambda method: method.name)
def test_page_rank_matches_networkx(method: LinearSystemMethod, direction: EdgeDirection) -> None:
    graph = random_graph(150, 500, direction, seed=2)
    personalization = np.random.default_rng(0).random(150)
    expected = NetworkxReference(graph).page_rank(personalization)
    centrality = PageRankCentrality(solver=LinearSystemSolver(method))
    np.testing.assert_allclose(centrality.compute(graph, personalization), expected, atol=1e-11)


@pytest.mark.parametrize("policy", list(DanglingNodePolicy), ids=lambda policy: policy.name)
@pytest.mark.parametrize("method", list(LinearSystemMethod), ids=lambda method: method.name)
def test_page_rank_matches_google_matrix(
    policy: DanglingNodePolicy, method: LinearSystemMethod
) -> None:
    graph = WeightMatrix.from_edges(5, [0, 0, 1, 2, 3], [1, 2, 2, 0, 2], [1.0, 3.0, 1.0, 1.0, 2.0])
    personalization = np.array([0.5, 0.0, 0.2, 0.1, 0.2])
    damping = 0.85
    transition = TransitionMatrix.from_adjacency(graph).to_dense()
    is_dangling = transition.sum(axis=1) == 0.0
    match policy:
        case DanglingNodePolicy.PERSONALIZATION:
            transition[is_dangling] = personalization
        case DanglingNodePolicy.UNIFORM:
            transition[is_dangling] = 1.0 / 5
        case DanglingNodePolicy.SELF_LOOP:
            transition[is_dangling, np.flatnonzero(is_dangling)] = 1.0
    google = damping * transition + (1.0 - damping) * personalization[None, :]
    values, vectors = np.linalg.eig(google.T)
    expected = np.real(vectors[:, np.argmax(np.real(values))])
    expected /= expected.sum()
    ranks = PageRankCentrality(
        damping=damping,
        dangling_policy=policy,
        solver=LinearSystemSolver(method),
    ).compute(graph, personalization)
    np.testing.assert_allclose(ranks, expected, atol=1e-12)


def test_katz_matches_networkx(direction: EdgeDirection) -> None:
    graph = random_graph(150, 500, direction, seed=3)
    expected = NetworkxReference(graph).katz(0.05)
    np.testing.assert_allclose(KatzCentrality(attenuation=0.05).compute(graph), expected)
    with pytest.raises(ValueError, match="converge"):
        KatzCentrality(attenuation=1.0).compute(graph)


def test_eigenvector_matches_networkx() -> None:
    graph = random_graph(150, 600, EdgeDirection.UNDIRECTED, seed=5)
    subgraph = graph.restricted(NetworkxReference(graph).largest_component())
    expected = NetworkxReference(subgraph).eigenvector()
    np.testing.assert_allclose(EigenvectorCentrality().compute(subgraph), expected, atol=1e-10)


def test_directed_eigenvector_on_cycle_is_uniform() -> None:
    cycle = AdjacencyMatrix.from_edges(5, [0, 1, 2, 3, 4], [1, 2, 3, 4, 0])
    np.testing.assert_allclose(EigenvectorCentrality().compute(cycle), np.full(5, 5**-0.5))


@pytest.mark.parametrize("variant", list(ClosenessVariant), ids=lambda variant: variant.name)
def test_closeness_matches_networkx(variant: ClosenessVariant, direction: EdgeDirection) -> None:
    graph = random_graph(100, 300, direction, seed=6)
    reference = NetworkxReference(graph)
    match variant:
        case ClosenessVariant.CLASSIC:
            expected = reference.closeness()
        case ClosenessVariant.HARMONIC:
            expected = reference.harmonic()
    actual = ClosenessCentrality(variant, batch_size=17).compute(graph)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


@pytest.mark.parametrize("method", list(BetweennessSolverMethod), ids=lambda method: method.name)
@pytest.mark.parametrize("is_weighted", [False, True])
def test_betweenness_matches_networkx(
    method: BetweennessSolverMethod, is_weighted: bool, direction: EdgeDirection
) -> None:
    graph = random_graph(100, 300, direction, seed=7)
    expected = NetworkxReference(graph).betweenness(is_weighted)
    centrality = BetweennessCentrality(is_weighted, solver=BetweennessSolverConfig(method))
    np.testing.assert_allclose(centrality.compute(graph), expected, atol=1e-12)


def test_degree_centrality() -> None:
    graph = AdjacencyMatrix.from_edges(3, [0, 0], [1, 2])
    np.testing.assert_array_equal(DegreeCentrality().compute(graph), [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(
        DegreeCentrality(DegreeDirection.IN, is_normalized=False).compute(graph), [0, 1, 1]
    )


def test_katz_and_eigenvector_on_dag() -> None:
    rng = np.random.default_rng(12)
    pairs = np.sort(rng.integers(0, 200, (800, 2)), axis=1)
    pairs = pairs[pairs[:, 0] < pairs[:, 1]]
    graph = AdjacencyMatrix.from_edges(200, pairs[:, 0], pairs[:, 1])
    unchecked = KatzCentrality(is_convergence_checked=False).compute(graph)
    np.testing.assert_allclose(KatzCentrality().compute(graph), unchecked)
    np.testing.assert_array_equal(EigenvectorCentrality().compute(graph), np.zeros(200))


def test_katz_and_eigenvector_with_zero_weights(direction: EdgeDirection) -> None:
    graph = WeightMatrix.from_edges(5, [0, 1, 2, 3], [1, 2, 3, 1], [0.0, 0.0, 0.0, 0.0], direction)
    np.testing.assert_array_equal(EigenvectorCentrality().compute(graph), np.zeros(5))
    katz = KatzCentrality(scaling=None).compute(graph)
    np.testing.assert_allclose(katz, np.ones(5))


def test_eigenvector_refuses_equally_dominant_components(direction: EdgeDirection) -> None:
    sources = [0, 1, 2, 3, 4, 5]
    targets = [1, 2, 0, 4, 5, 3]
    graph = AdjacencyMatrix.from_edges(6, sources, targets, direction=direction)
    with pytest.raises(ValueError, match="dominant eigenvalue is repeated"):
        EigenvectorCentrality().compute(graph)
    scores = EigenvectorCentrality(is_uniqueness_checked=False).compute(graph)
    assert scores.shape == (6,)


def test_eigenvector_accepts_unequal_components(direction: EdgeDirection) -> None:
    sources = [0, 1, 2, 3, 4, 5, 3]
    targets = [1, 2, 0, 4, 5, 3, 5]
    graph = WeightMatrix.from_edges(6, sources, targets, np.ones(7), direction)
    scores = EigenvectorCentrality().compute(graph)
    np.testing.assert_allclose(scores[:3], 0.0, atol=1e-12)
    assert np.all(scores[3:] > 0.0)


def test_katz_on_a_weighted_directed_cycle() -> None:
    # Its eigenvalues share one modulus, which ARPACK cannot separate.
    rng = np.random.default_rng(12)
    size = 300
    weights = rng.uniform(0.5, 2.0, size)
    nodes = np.arange(size)
    cycle = WeightMatrix.from_edges(size, nodes, (nodes + 1) % size, weights)
    radius = float(np.exp(np.log(weights).mean()))
    attenuation = 0.9 / radius
    scores = KatzCentrality(attenuation=attenuation, scaling=None).compute(cycle)
    operator = cycle.to_dense().T
    expected = np.linalg.solve(np.eye(size) - attenuation * operator, np.ones(size))
    np.testing.assert_allclose(scores, expected, rtol=1e-8)
    with pytest.raises(ValueError, match="converge"):
        KatzCentrality(attenuation=3.0 / radius).compute(cycle)


def test_katz_refuses_divergence_on_a_signed_graph() -> None:
    graph = WeightMatrix.from_edges(3, [0, 1, 2], [1, 2, 0], [2.0, -2.0, 2.0])
    with pytest.raises(ValueError, match="converge"):
        KatzCentrality(attenuation=0.6).compute(graph)
    assert KatzCentrality(attenuation=0.4).compute(graph).shape == (3,)


@pytest.mark.parametrize("seed", [40, 41, 42])
def test_bounds_bracket_the_spectral_radius(seed: int) -> None:
    graph = random_graph(60, 150, EdgeDirection.DIRECTED, seed=seed)
    matrix = graph.sparse
    radius = float(np.max(np.abs(np.linalg.eigvals(matrix.toarray()))))
    for count in (0, 4, 32):
        lower, upper = CyclicCore(matrix).spectral_radius_bounds(count)
        assert lower - 1e-12 <= radius <= upper + 1e-12
    lower, upper = CyclicCore(matrix).spectral_radius_bounds()
    assert upper - lower < 0.5 * radius


@pytest.mark.parametrize("ratio", [0.9, 0.99])
def test_stalled_gmres_hands_over_to_power_iteration(ratio: float) -> None:
    # Restarted GMRES alone stalls on this strongly non-normal matrix.
    rng = np.random.default_rng(12)
    size = 1000
    weights = rng.uniform(0.5, 2.0, size)
    nodes = np.arange(size)
    matrix = WeightMatrix.from_edges(size, nodes, (nodes + 1) % size, weights).sparse
    factor = ratio / float(np.exp(np.log(weights).mean()))
    offset = np.ones(size)
    solution = LinearSystemSolver().solve(matrix, factor, offset)
    residual = solution - factor * (matrix @ solution) - offset
    assert np.linalg.norm(residual) <= 1e-10 * np.linalg.norm(offset)
    with pytest.raises(ArithmeticError, match="diverged"):
        LinearSystemSolver().solve(matrix, 1.5 * factor / ratio, offset)


def test_linear_system_solver_validates_gmres_settings() -> None:
    with pytest.raises(ValueError, match="restart_length"):
        LinearSystemSolver(restart_length=0)
    with pytest.raises(ValueError, match="stagnation_ratio"):
        LinearSystemSolver(stagnation_ratio=0.0)
