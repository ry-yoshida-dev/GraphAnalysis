"""NetworkX results used as references; NetworkX's stubs leave some types unknown."""

from collections.abc import Mapping
from itertools import islice
from typing import cast

import networkx as nx
import numpy as np
from array_type import Float64Array, IntegerArray

from graph_analysis import (
    AdjacencyMatrix,
)
from graph_analysis.conversion import NetworkxConverter


def _array(scores: Mapping[int, float], node_count: int) -> Float64Array:
    return np.array([scores[node] for node in range(node_count)], dtype=np.float64)


class NetworkxReference:
    def __init__(self, graph: AdjacencyMatrix) -> None:
        self.graph = graph
        self.converted: nx.Graph[int] = NetworkxConverter().to_networkx(graph)

    def distances(self, source: int) -> Float64Array:
        lengths = nx.single_source_dijkstra_path_length(self.converted, source, weight="weight")
        return np.array(
            [lengths.get(node, np.inf) for node in range(self.graph.node_count)], dtype=np.float64
        )

    def k_shortest_lengths(self, source: int, target: int, count: int) -> list[float]:
        paths = islice(nx.shortest_simple_paths(self.converted, source, target, "weight"), count)
        return [float(nx.path_weight(self.converted, path, "weight")) for path in paths]

    def spanning_forest_weight(self, is_maximum: bool) -> tuple[float, int]:
        simple = self.converted.copy()
        simple.remove_edges_from(list(nx.selfloop_edges(simple)))
        forest = (
            nx.maximum_spanning_tree(simple) if is_maximum else nx.minimum_spanning_tree(simple)
        )
        return float(forest.size(weight="weight")), nx.number_connected_components(simple)

    def page_rank(self, personalization: Float64Array) -> Float64Array:
        scores = nx.pagerank(
            self.converted,
            personalization=dict(enumerate(personalization.tolist())),
            tol=1e-14,
            max_iter=2000,
        )
        return _array(scores, self.graph.node_count)

    def katz(self, attenuation: float) -> Float64Array:
        scores = nx.katz_centrality(self.converted, alpha=attenuation, tol=1e-14, weight="weight")
        return _array(scores, self.graph.node_count)

    def eigenvector(self) -> Float64Array:
        scores = nx.eigenvector_centrality_numpy(self.converted, weight="weight")
        return _array(scores, self.graph.node_count)

    def largest_component(self) -> list[int]:
        components: list[set[int]] = list(nx.connected_components(self.converted))
        return sorted(max(components, key=lambda component: len(component)))

    def closeness(self) -> Float64Array:
        return _array(
            nx.closeness_centrality(self.converted, distance="weight"), self.graph.node_count
        )

    def harmonic(self) -> Float64Array:
        scores = nx.harmonic_centrality(self.converted, distance="weight")
        return _array(scores, self.graph.node_count) / (self.graph.node_count - 1)

    def betweenness(self, is_weighted: bool) -> Float64Array:
        scores = nx.betweenness_centrality(self.converted, weight="weight" if is_weighted else None)
        return _array(scores, self.graph.node_count)

    def maximum_flow(self, source: int, sink: int) -> float:
        return float(nx.maximum_flow_value(self.converted, source, sink, capacity="weight"))

    @staticmethod
    def bipartite_optima(weights: Float64Array) -> tuple[float, int]:
        left_count = weights.shape[0]
        converted: nx.Graph[int] = nx.Graph()
        converted.add_nodes_from(range(left_count + weights.shape[1]))
        lefts, rights = np.nonzero(~np.isnan(weights))
        for left, right in zip(lefts.tolist(), rights.tolist(), strict=True):
            converted.add_edge(left, left_count + right, weight=float(weights[left, right]))
        best_weight = sum(
            float(converted[u][v]["weight"]) for u, v in nx.max_weight_matching(converted)
        )
        size = len(nx.bipartite.maximum_matching(converted, top_nodes=range(left_count))) // 2
        return best_weight, size

    def modularity(self, labels: list[int], resolution: float) -> float:
        groups: dict[int, set[int]] = {}
        for node, label in enumerate(labels):
            groups.setdefault(label, set()).add(node)
        return float(
            nx.community.modularity(
                self.converted, list(groups.values()), weight="weight", resolution=resolution
            )
        )

    def triangles(self) -> list[int]:
        counts = cast(dict[int, int], nx.triangles(self.converted))
        return [int(counts[node]) for node in range(self.graph.node_count)]

    def clustering(self) -> tuple[Float64Array, float, float]:
        simple = nx.Graph(self.converted)
        simple.remove_edges_from(list(nx.selfloop_edges(simple)))
        local = cast(dict[int, float], nx.clustering(simple))
        return (
            _array(local, self.graph.node_count),
            float(nx.average_clustering(simple)),
            float(nx.transitivity(simple)),
        )

    def core_numbers(self) -> list[int]:
        simple = nx.Graph(self.converted)
        simple.remove_edges_from(list(nx.selfloop_edges(simple)))
        cores = nx.core_number(simple)
        return [int(cores[node]) for node in range(self.graph.node_count)]

    def topological_levels(self) -> list[int]:
        levels = {
            node: level
            for level, generation in enumerate(
                nx.topological_generations(nx.DiGraph(self.converted))
            )
            for node in generation
        }
        return [levels[node] for node in range(self.graph.node_count)]

    def bridges(self) -> list[tuple[int, int]]:
        simple = nx.Graph(self.converted)
        simple.remove_edges_from(list(nx.selfloop_edges(simple)))
        return sorted((min(u, v), max(u, v)) for u, v in nx.bridges(simple))

    def articulation_points(self) -> list[int]:
        return sorted(nx.articulation_points(self.converted))

    def has_eulerian_path(self) -> bool:
        with_edges = self.converted.copy()
        with_edges.remove_nodes_from(list(nx.isolates(with_edges)))
        return bool(nx.has_eulerian_path(with_edges))

    def longest_path_length(self) -> float:
        return float(nx.dag_longest_path_length(nx.DiGraph(self.converted)))

    def minimum_cost_flow(
        self, supplies: IntegerArray, capacities: AdjacencyMatrix
    ) -> float | None:
        network: nx.DiGraph[int] = nx.DiGraph()
        for node, supply in enumerate(supplies.tolist()):
            network.add_node(node, demand=-supply)
        rows, columns = self.graph.row_and_column_indices()
        for source, target, cost, capacity in zip(
            rows.tolist(),
            columns.tolist(),
            self.graph.sparse.data.tolist(),
            capacities.sparse.data.tolist(),
            strict=True,
        ):
            network.add_edge(source, target, weight=int(cost), capacity=int(capacity))
        try:
            return float(nx.min_cost_flow_cost(network))
        except nx.NetworkXUnfeasible:
            return None
