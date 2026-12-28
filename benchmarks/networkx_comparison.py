"""Time GraphAnalysis against NetworkX on one random graph and print a Markdown table."""

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass

import networkx as nx
import numpy as np

from graph_analysis import (
    AdjacencyMatrix,
    EdgeDirection,
    WeightMatrix,
)
from graph_analysis.algorithms import (
    ComponentFinder,
    LeidenCommunityDetector,
    ShortestPathFinder,
    SpanningForestFinder,
    SpectralAnalyzer,
)
from graph_analysis.conversion import NetworkxConverter
from graph_analysis.metrics import CoreNumber, PageRankCentrality, TriangleCount


@dataclass(frozen=True)
class Task:
    """
    One computation, run by both libraries.

    Attributes
    ----------
    name : str
        Row label.
    ours : Callable[[], object]
        The GraphAnalysis run.
    networkx : Callable[[], object]
        The NetworkX run.
    """

    name: str
    ours: Callable[[], object]
    networkx: Callable[[], object]


def best_seconds(run: Callable[[], object], repeat_count: int) -> float:
    """
    Time a run, keeping the fastest of several.

    Parameters
    ----------
    run : Callable[[], object]
        The computation.
    repeat_count : int
        Number of runs.

    Returns
    -------
    float
        The fastest run, in seconds.
    """
    timings: list[float] = []
    for _ in range(repeat_count):
        start = time.perf_counter()
        run()
        timings.append(time.perf_counter() - start)
    return min(timings)


def tasks(graph: AdjacencyMatrix) -> list[Task]:
    """
    List the computations to compare on a graph.

    Parameters
    ----------
    graph : AdjacencyMatrix
        Undirected graph.

    Returns
    -------
    list[Task]
        The tasks, in table order.
    """
    converted = NetworkxConverter().to_networkx(graph)
    largest = graph.restricted(ComponentFinder().find(graph).largest())
    largest_converted = NetworkxConverter().to_networkx(largest)
    return [
        Task(
            "Dijkstra from one source",
            lambda: ShortestPathFinder().find(graph, [0]),
            lambda: nx.single_source_dijkstra_path_length(converted, 0),
        ),
        Task(
            "Connected components",
            lambda: ComponentFinder().find(graph),
            lambda: list(nx.connected_components(converted)),
        ),
        Task(
            "Minimum spanning forest",
            lambda: SpanningForestFinder().find(graph),
            lambda: nx.minimum_spanning_tree(converted),
        ),
        Task(
            "PageRank",
            lambda: PageRankCentrality().compute(graph),
            lambda: nx.pagerank(converted),
        ),
        Task(
            "Triangles per node",
            lambda: TriangleCount().compute(graph),
            lambda: nx.triangles(converted),
        ),
        Task(
            "Core numbers",
            lambda: CoreNumber().compute(graph),
            lambda: nx.core_number(converted),
        ),
        Task(
            "Communities (Leiden; NetworkX: Louvain)",
            lambda: LeidenCommunityDetector().detect(graph),
            lambda: nx.community.louvain_communities(converted, seed=0),
        ),
        Task(
            "Algebraic connectivity",
            lambda: SpectralAnalyzer().algebraic_connectivity(largest),
            lambda: nx.algebraic_connectivity(largest_converted, seed=0),
        ),
    ]


def main() -> None:
    """Build the graph from the command line arguments and print the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=20_000)
    parser.add_argument("--edges", type=int, default=100_000)
    parser.add_argument("--repeats", type=int, default=3, help="best of this many runs")
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    node_count: int = arguments.nodes
    edge_count: int = arguments.edges
    repeat_count: int = arguments.repeats
    rng = np.random.default_rng(int(arguments.seed))
    sources = rng.integers(0, node_count, edge_count)
    targets = rng.integers(0, node_count, edge_count)
    # NetworkX's core numbers refuse self-loops.
    is_kept = sources != targets
    weights = rng.uniform(1.0, 10.0, edge_count)
    graph = WeightMatrix.from_edges(
        node_count, sources[is_kept], targets[is_kept], weights[is_kept], EdgeDirection.UNDIRECTED
    )
    print(f"Undirected random graph without self-loops: {node_count} nodes, ", end="")
    print(f"{graph.edge_count} edges.\n")
    print("| Task | GraphAnalysis (s) | NetworkX (s) |")
    print("|---|---|---|")
    for task in tasks(graph):
        ours = best_seconds(task.ours, repeat_count)
        reference = best_seconds(task.networkx, repeat_count)
        print(f"| {task.name} | {ours:.3f} | {reference:.3f} |", flush=True)


if __name__ == "__main__":
    main()
