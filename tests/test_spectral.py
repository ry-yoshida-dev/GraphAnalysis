from itertools import permutations

import numpy as np
import pytest

from graph_analysis import (
    AdjacencyMatrix,
    EdgeDirection,
    LaplacianMatrix,
    LaplacianNormalization,
)
from graph_analysis.algorithms import (
    ArpackEigenSolver,
    ClusterAssignmentConfig,
    ClusterAssignmentMethod,
    EigenSolverConfig,
    EigenSolverMethod,
    SpectralAnalyzer,
    SpectralClustering,
    SpectralTransform,
    SpectrumEnd,
)


def planted_partition(
    seed: int = 1,
) -> tuple[AdjacencyMatrix, np.ndarray[tuple[int], np.dtype[np.intp]]]:
    rng = np.random.default_rng(seed)
    blocks = np.repeat(np.arange(3), 120).astype(np.intp)
    sources = rng.integers(0, 360, 9000)
    targets = rng.integers(0, 360, 9000)
    keep = (blocks[sources] == blocks[targets]) | (rng.random(9000) < 0.08)
    graph = AdjacencyMatrix.from_edges(
        360, sources[keep], targets[keep], direction=EdgeDirection.UNDIRECTED
    )
    return graph, blocks


@pytest.mark.parametrize("normalization", list(LaplacianNormalization), ids=lambda n: n.name)
@pytest.mark.parametrize(
    "method",
    [EigenSolverMethod.ARPACK, EigenSolverMethod.LOBPCG],
    ids=lambda method: method.name,
)
def test_iterative_solvers_match_dense(
    normalization: LaplacianNormalization, method: EigenSolverMethod
) -> None:
    graph, _ = planted_partition()
    dense = SpectralAnalyzer(normalization, solver=EigenSolverConfig(EigenSolverMethod.DENSE))
    iterative = SpectralAnalyzer(normalization, solver=EigenSolverConfig(method))
    expected = dense.laplacian_spectrum(graph, 4)
    actual = iterative.laplacian_spectrum(graph, 4)
    np.testing.assert_allclose(actual.eigenvalues, expected.eigenvalues, atol=1e-7)
    np.testing.assert_allclose(
        np.abs(actual.eigenvectors[:, 1:2]), np.abs(expected.eigenvectors[:, 1:2]), atol=1e-5
    )


def test_random_walk_eigenvectors_satisfy_definition() -> None:
    graph, _ = planted_partition()
    analyzer = SpectralAnalyzer(LaplacianNormalization.RANDOM_WALK)
    decomposition = analyzer.laplacian_spectrum(graph, 3)
    laplacian = LaplacianMatrix.from_adjacency(graph, LaplacianNormalization.RANDOM_WALK).to_dense()
    np.testing.assert_allclose(
        laplacian @ decomposition.eigenvectors,
        decomposition.eigenvectors * decomposition.eigenvalues,
        atol=1e-9,
    )


def test_algebraic_connectivity_counts_components() -> None:
    path = AdjacencyMatrix.from_edges(4, [0, 1, 2], [1, 2, 3], direction=EdgeDirection.UNDIRECTED)
    assert SpectralAnalyzer().algebraic_connectivity(path) == pytest.approx(2 - np.sqrt(2))
    split = AdjacencyMatrix.from_edges(4, [0, 2], [1, 3], direction=EdgeDirection.UNDIRECTED)
    assert SpectralAnalyzer().algebraic_connectivity(split) == pytest.approx(0.0, abs=1e-12)
    fiedler = SpectralAnalyzer().fiedler_vector(path)
    assert np.sign(fiedler[0]) == -np.sign(fiedler[3])


def test_adjacency_spectrum_of_complete_graph() -> None:
    sources, targets = np.triu_indices(5, 1)
    complete = AdjacencyMatrix.from_edges(5, sources, targets, direction=EdgeDirection.UNDIRECTED)
    decomposition = SpectralAnalyzer().adjacency_spectrum(complete, 2, SpectrumEnd.LARGEST)
    np.testing.assert_allclose(decomposition.eigenvalues, [-1.0, 4.0], atol=1e-12)


def test_embedding_shape_and_directed_refusal() -> None:
    graph, _ = planted_partition()
    assert SpectralAnalyzer().embedding(graph, 2).shape == (360, 2)
    with pytest.raises(ValueError, match="symmetrized"):
        SpectralAnalyzer().laplacian_spectrum(AdjacencyMatrix.from_edges(3, [0], [1]), 1)


@pytest.mark.parametrize("assignment", list(ClusterAssignmentMethod), ids=lambda a: a.name)
def test_spectral_clustering_recovers_planted_partition(
    assignment: ClusterAssignmentMethod,
) -> None:
    graph, blocks = planted_partition()
    labels = SpectralClustering(3, assignment=ClusterAssignmentConfig(assignment)).fit(graph)
    accuracy = max(
        np.count_nonzero(labels == np.array(permutation, dtype=np.intp)[blocks]) / labels.size
        for permutation in permutations(range(3))
    )
    assert accuracy == 1.0


def test_random_walk_eigenvectors_of_isolated_nodes() -> None:
    graph = AdjacencyMatrix.from_edges(4, [0, 1], [1, 2], direction=EdgeDirection.UNDIRECTED)
    spectrum = SpectralAnalyzer(LaplacianNormalization.RANDOM_WALK).laplacian_spectrum(graph, 2)
    np.testing.assert_allclose(np.linalg.norm(spectrum.eigenvectors, axis=0), 1.0)
    laplacian = LaplacianMatrix.from_adjacency(graph, LaplacianNormalization.RANDOM_WALK).to_dense()
    np.testing.assert_allclose(
        laplacian @ spectrum.eigenvectors,
        spectrum.eigenvectors * spectrum.eigenvalues,
        atol=1e-10,
    )


@pytest.mark.parametrize("transform", list(SpectralTransform))
def test_spectral_transforms_agree(transform: SpectralTransform) -> None:
    side = 60
    nodes = np.arange(side * side).reshape(side, side)
    sources = np.concatenate([nodes[:, :-1].ravel(), nodes[:-1].ravel()])
    targets = np.concatenate([nodes[:, 1:].ravel(), nodes[1:].ravel()])
    grid = AdjacencyMatrix.from_edges(
        side * side, sources, targets, direction=EdgeDirection.UNDIRECTED
    )
    solver = EigenSolverConfig.from_implementation(ArpackEigenSolver(spectral_transform=transform))
    value = SpectralAnalyzer(solver=solver).algebraic_connectivity(grid)
    assert value == pytest.approx(2.0 * (1.0 - np.cos(np.pi / side)), rel=1e-9)


def test_lobpcg_default_tolerance_is_accurate() -> None:
    side = 60
    nodes = np.arange(side * side).reshape(side, side)
    sources = np.concatenate([nodes[:, :-1].ravel(), nodes[:-1].ravel()])
    targets = np.concatenate([nodes[:, 1:].ravel(), nodes[1:].ravel()])
    grid = AdjacencyMatrix.from_edges(
        side * side, sources, targets, direction=EdgeDirection.UNDIRECTED
    )
    solver = EigenSolverConfig(EigenSolverMethod.LOBPCG)
    value = SpectralAnalyzer(solver=solver).algebraic_connectivity(grid)
    assert value == pytest.approx(2.0 * (1.0 - np.cos(np.pi / side)), rel=1e-6)


def test_lobpcg_raises_without_convergence() -> None:
    side = 60
    nodes = np.arange(side * side).reshape(side, side)
    sources = np.concatenate([nodes[:, :-1].ravel(), nodes[:-1].ravel()])
    targets = np.concatenate([nodes[:, 1:].ravel(), nodes[1:].ravel()])
    grid = AdjacencyMatrix.from_edges(
        side * side, sources, targets, direction=EdgeDirection.UNDIRECTED
    )
    solver = EigenSolverConfig(EigenSolverMethod.LOBPCG, {"max_iterations": 2})
    with pytest.raises(ArithmeticError, match="LOBPCG did not converge"):
        SpectralAnalyzer(solver=solver).algebraic_connectivity(grid)
