from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyArrowPatch
from matplotlib_utilities import GraphLayout, MatplotGraphMaker

from graph_analysis import (
    AdjacencyMatrix,
    EdgeDirection,
    NodeLabels,
    WeightMatrix,
)
from graph_analysis.algorithms import MaximumFlowSolver, NodePartition, SpanningForestFinder
from graph_analysis.visualization import EdgeDrawer, GraphVisualizer, Highlight, NodeDrawer

SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


@pytest.fixture(autouse=True)
def headless() -> Iterator[None]:
    matplotlib.use("Agg")
    yield
    plt.close("all")


def cycle(direction: EdgeDirection) -> AdjacencyMatrix:
    return WeightMatrix.from_edges(4, [0, 1, 2, 3], [1, 2, 3, 0], [1.0, 2.0, 3.0, 4.0], direction)


def lines(maker: MatplotGraphMaker) -> LineCollection:
    (found,) = [item for item in maker.ax[0][0].collections if isinstance(item, LineCollection)]
    return found


def points(maker: MatplotGraphMaker) -> list[PathCollection]:
    return [item for item in maker.ax[0][0].collections if isinstance(item, PathCollection)]


def arrows(maker: MatplotGraphMaker) -> list[FancyArrowPatch]:
    return [item for item in maker.ax[0][0].patches if isinstance(item, FancyArrowPatch)]


def test_draws_given_positions_and_saves(tmp_path: Path) -> None:
    maker = GraphVisualizer().draw(cycle(EdgeDirection.UNDIRECTED), SQUARE)
    np.testing.assert_array_equal(np.asarray(points(maker)[0].get_offsets()), SQUARE)
    assert len(lines(maker).get_segments()) == 4
    target = tmp_path / "graph.png"
    maker.finalize(save_path=str(target), is_showing_result_enabled=False)
    assert target.stat().st_size > 0


def test_directed_edges_are_arrows() -> None:
    maker = GraphVisualizer().draw(cycle(EdgeDirection.DIRECTED), SQUARE)
    assert len(arrows(maker)) == 4


def test_draws_with_the_default_layout_and_every_input(direction: EdgeDirection) -> None:
    graph = WeightMatrix(cycle(direction).sparse, NodeLabels("abcd"))
    maker = GraphVisualizer().draw(
        graph,
        node_colors=[0.1, 0.2, np.inf, 0.4],
        node_sizes=[1, 2, 3, 4],
        highlight=Highlight.from_path([0, 1, 2]),
    )
    assert [text.get_text() for text in maker.ax[0][0].texts] == ["a", "b", "c", "d"]
    # The unreachable node is drawn apart from the ones on the color scale.
    assert [len(np.asarray(item.get_offsets())) for item in points(maker)] == [1, 3]
    assert len(maker.fig.axes) == 2
    maker.fig.draw_without_rendering()


@pytest.mark.parametrize("node_count", [0, 1, 3])
def test_draws_graphs_without_edges(node_count: int, direction: EdgeDirection) -> None:
    graph = AdjacencyMatrix.from_edges(node_count, [], [], direction=direction)
    GraphVisualizer().draw(graph).fig.draw_without_rendering()


def test_self_loops_are_rings_around_the_node(direction: EdgeDirection) -> None:
    graph = AdjacencyMatrix.from_edges(2, [0, 1], [0, 1], direction=direction)
    maker = GraphVisualizer(nodes=NodeDrawer(diameter=10.0)).draw(graph, SQUARE[:2])
    ring, nodes = points(maker)
    assert ring.get_zorder() < nodes.get_zorder()
    np.testing.assert_allclose(np.asarray(nodes.get_sizes()), 100.0)


@pytest.mark.parametrize("node_colors", [None, [1.0, 1.0, 1.0, 1.0]])
@pytest.mark.parametrize("scale", [[1.0, 1.0], [8.0, 1.0], [1.0, 8.0], [1.0, 0.0]])
def test_nodes_at_the_border_are_drawn_whole(
    scale: list[float], node_colors: list[float] | None
) -> None:
    diameter = 40.0
    drawing = GraphVisualizer(
        nodes=NodeDrawer(diameter=diameter, outline_width=0.0, is_color_bar_shown=False)
    )
    graph = AdjacencyMatrix.from_edges(4, [], [])
    maker = drawing.draw(graph, SQUARE * scale, node_colors=node_colors)
    image = BytesIO()
    maker.fig.savefig(image, dpi=maker.fig.dpi)  # pyright: ignore[reportUnknownMemberType]
    image.seek(0)
    is_drawn = np.any(plt.imread(image)[:, :, :3] < 1.0, axis=2)
    centers = np.asarray(maker.ax[0][0].transData.transform(SQUARE * scale))
    expected = np.ptp(centers, axis=0) + diameter * maker.fig.dpi / 72.0
    drawn = [np.ptp(np.flatnonzero(is_drawn.any(axis=axis))) + 1 for axis in (0, 1)]
    np.testing.assert_allclose(drawn, expected, atol=3.0)


def test_groups_get_distinct_colors_that_repeat() -> None:
    graph = AdjacencyMatrix.from_edges(11, [], [])
    partition = NodePartition(np.arange(11, dtype=np.intp), 11)
    maker = GraphVisualizer().draw(graph, node_colors=partition)
    colors = np.asarray(points(maker)[0].get_facecolor())
    assert len(np.unique(colors[:10], axis=0)) == 10
    np.testing.assert_array_equal(colors[10], colors[0])


def test_sizes_and_widths_follow_values() -> None:
    drawing = GraphVisualizer(
        nodes=NodeDrawer(diameter=5.0, maximum_size_ratio=2.0),
        edges=EdgeDrawer(width=1.0, maximum_width=4.0, is_width_weighted=True),
    )
    graph = cycle(EdgeDirection.UNDIRECTED)
    maker = drawing.draw(graph, SQUARE, node_sizes=[0.0, 1.0, 2.0, 4.0])
    np.testing.assert_allclose(
        np.sqrt(np.asarray(points(maker)[0].get_sizes())), [5.0, 6.25, 7.5, 10.0]
    )
    weights = graph.edges().weights
    np.testing.assert_allclose(np.asarray(lines(maker).get_linewidth(), dtype=np.float64), weights)


def test_highlighted_edges_are_drawn_last_in_their_color() -> None:
    graph = cycle(EdgeDirection.UNDIRECTED)
    # Edges are undirected, so the reverse of 0-1 names it too.
    maker = GraphVisualizer().draw(graph, SQUARE, highlight=Highlight.from_path([1, 0]))
    collection = lines(maker)
    np.testing.assert_allclose(collection.get_segments()[-1], SQUARE[[0, 1]])
    colors = np.asarray(collection.get_colors())
    np.testing.assert_allclose(colors[-1], to_rgba(EdgeDrawer().highlight_color))
    assert np.all(colors[:-1, 3] == EdgeDrawer().unhighlighted_opacity)


def test_highlight_of_a_directed_path_leaves_the_opposite_edge() -> None:
    graph = AdjacencyMatrix.from_edges(3, [0, 1, 1], [1, 0, 2])
    assert Highlight.from_path([0, 1]).edge_mask(graph).tolist() == [True, False, False]


def test_highlight_of_a_spanning_forest_and_a_cut() -> None:
    graph = cycle(EdgeDirection.UNDIRECTED)
    forest = SpanningForestFinder().find(graph)
    assert Highlight.from_edges(forest.edges()).edge_mask(graph).sum() == 3
    directed = cycle(EdgeDirection.DIRECTED)
    flow = MaximumFlowSolver().solve(directed.to_adjacency(), 0, 2)
    is_source_side = np.isin(np.arange(4), flow.source_side_nodes)
    # Only the edge along the flow counts, not the one back from the sink side.
    assert Highlight.from_cut(directed, is_source_side).edge_mask(directed).sum() == 1
    assert Highlight.from_cut(graph, is_source_side).edge_mask(graph).sum() == 2


def test_highlight_refuses_pairs_that_are_not_edges() -> None:
    with pytest.raises(ValueError):
        GraphVisualizer().draw(
            cycle(EdgeDirection.UNDIRECTED), SQUARE, highlight=Highlight.from_path([0, 2])
        )
    with pytest.raises(ValueError, match="highlighted nodes"):
        GraphVisualizer().draw(
            cycle(EdgeDirection.UNDIRECTED), SQUARE, highlight=Highlight.from_nodes([4])
        )
    assert plt.get_fignums() == []


def test_draws_on_a_subplot_of_an_existing_figure() -> None:
    maker = MatplotGraphMaker(layout=GraphLayout.from_row_column(row=1, column=2))
    drawn = GraphVisualizer().draw(cycle(EdgeDirection.UNDIRECTED), SQUARE, maker=maker, index=1)
    assert drawn is maker
    assert len(maker.ax[0][0].collections) == 0
    assert len(maker.ax[0][1].collections) == 2


@pytest.mark.parametrize(
    "arguments",
    [
        {"positions": np.zeros((4, 3))},
        {"positions": np.full((4, 2), np.nan)},
        {"node_colors": [1.0]},
        {"node_sizes": [1.0, 2.0, 3.0, np.inf]},
        {"node_colors": NodePartition(np.zeros(3, dtype=np.intp), 1)},
    ],
)
def test_refuses_inputs_that_do_not_match_the_graph(arguments: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        GraphVisualizer().draw(cycle(EdgeDirection.UNDIRECTED), **arguments)  # type: ignore[arg-type]
    assert plt.get_fignums() == []
