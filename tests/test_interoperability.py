import numpy as np

from graph_analysis import EdgeDirection
from graph_analysis.interoperability import IgraphConverter, NetworkxConverter

from .conftest import random_graph


def test_networkx_round_trip(direction: EdgeDirection) -> None:
    graph = random_graph(40, 120, direction, seed=8)
    converter = NetworkxConverter()
    restored = converter.from_networkx(converter.to_networkx(graph))
    assert restored.direction is direction
    np.testing.assert_array_equal(restored.weight_matrix.to_dense(), graph.weight_matrix.to_dense())


def test_igraph_round_trip(direction: EdgeDirection) -> None:
    graph = random_graph(40, 120, direction, seed=9)
    converter = IgraphConverter()
    restored = converter.from_igraph(converter.to_igraph(graph))
    assert restored.direction is direction
    np.testing.assert_array_equal(restored.weight_matrix.to_dense(), graph.weight_matrix.to_dense())


def test_custom_weight_attribute(direction: EdgeDirection) -> None:
    graph = random_graph(20, 50, direction, seed=10)
    networkx_converter = NetworkxConverter(weight_attribute="capacity")
    igraph_converter = IgraphConverter(weight_attribute="capacity")
    for restored in (
        networkx_converter.from_networkx(networkx_converter.to_networkx(graph)),
        igraph_converter.from_igraph(igraph_converter.to_igraph(graph)),
    ):
        np.testing.assert_array_equal(
            restored.weight_matrix.to_dense(), graph.weight_matrix.to_dense()
        )


def test_default_weight_fills_missing_attribute(direction: EdgeDirection) -> None:
    graph = random_graph(20, 50, direction, seed=11)
    converted = NetworkxConverter().to_networkx(graph)
    restored = NetworkxConverter(weight_attribute="missing", default_weight=2.5).from_networkx(
        converted
    )
    np.testing.assert_array_equal(
        restored.weight_matrix.to_dense(), 2.5 * graph.adjacency_matrix.to_dense()
    )
