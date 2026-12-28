from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array
from matplotlib_utilities import GraphParameters, MatplotGraphMaker, SubplotIndex
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator

from ..algorithms.node_partition import NodePartition
from ..labels.node_labels import NodeLabels
from ..layout import LayoutConfig, LayoutMethod
from ..matrix.matrices.adjacency import AdjacencyMatrix
from .edge_drawer import EdgeDrawer
from .highlight import Highlight
from .label_drawer import LabelDrawer
from .node_drawer import NodeDrawer

# Free space around the drawing, as a fraction of its extent.
MARGIN = 0.08


@dataclass(frozen=True)
class GraphVisualizer:
    """
    Draws a graph and the results computed on it.

    Attributes
    ----------
    layout : LayoutConfig
        Places the nodes when no positions are given. The default, stress, suits up to a few
        thousand nodes.
    nodes : NodeDrawer
        Appearance of the nodes.
    edges : EdgeDrawer
        Appearance of the edges.
    labels : LabelDrawer
        Appearance of the labels.
    figure : GraphParameters
        Size, resolution and font of a new figure. Choose the Japanese font family for
        Japanese labels.
    """

    layout: LayoutConfig = field(default_factory=lambda: LayoutConfig(LayoutMethod.STRESS))
    nodes: NodeDrawer = field(default_factory=NodeDrawer)
    edges: EdgeDrawer = field(default_factory=EdgeDrawer)
    labels: LabelDrawer = field(default_factory=LabelDrawer)
    figure: GraphParameters = field(default_factory=lambda: GraphParameters(figsize=(5.0, 5.0)))

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(LayoutConfig, layout=self.layout)
        ParameterValidator.require_instances(NodeDrawer, nodes=self.nodes)
        ParameterValidator.require_instances(EdgeDrawer, edges=self.edges)
        ParameterValidator.require_instances(LabelDrawer, labels=self.labels)
        ParameterValidator.require_instances(GraphParameters, figure=self.figure)

    def draw[T: Hashable](
        self,
        adjacency: AdjacencyMatrix,
        positions: ArrayLike | None = None,
        *,
        node_colors: ArrayLike | NodePartition | None = None,
        node_sizes: ArrayLike | None = None,
        labels: NodeLabels[T] | None = None,
        highlight: Highlight | None = None,
        maker: MatplotGraphMaker | None = None,
        index: SubplotIndex = 0,
    ) -> MatplotGraphMaker:
        """
        Draw a graph.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            The graph.
        positions : ArrayLike | None
            Coordinates of each node, with shape ``(N, 2)``, such as the points a neighbor
            graph was built from. ``None`` computes them with :attr:`layout`.
        node_colors : ArrayLike | NodePartition | None
            A number for each node, such as a centrality, or its group, such as a community.
            Nodes whose number is not finite are drawn in the missing color.
        node_sizes : ArrayLike | None
            A finite number for each node, which its diameter grows with.
        labels : NodeLabels[T] | None
            Label to write at each node. ``NodeLabels(range(adjacency.node_count))`` writes the
            node indices.
        highlight : Highlight | None
            Nodes and edges to set apart, such as a shortest path.
        maker : MatplotGraphMaker | None
            Figure to draw on. ``None`` creates one with :attr:`figure`.
        index : SubplotIndex
            Subplot of the figure to draw on.

        Returns
        -------
        MatplotGraphMaker
            The figure, open for further drawing. ``finalize`` shows and saves it.

        Raises
        ------
        ValueError
            If an input does not match the nodes of the graph, positions or sizes are not
            finite, or a highlighted pair is not an edge.
        """
        # Everything is checked before a figure is opened.
        placed = None if positions is None else _checked_positions(positions, adjacency.node_count)
        colors = _checked_colors(node_colors, adjacency.node_count)
        sizes = None
        if node_sizes is not None:
            sizes = _node_values("node_sizes", node_sizes, adjacency.node_count)
            if not np.all(np.isfinite(sizes)):
                raise ValueError("node_sizes must be finite")
        if labels is not None and labels.node_count != adjacency.node_count:
            raise ValueError(
                f"there must be one label per node: {labels.node_count} labels for "
                + f"{adjacency.node_count} nodes"
            )
        marked = Highlight.from_nodes([]) if highlight is None else highlight
        is_node_highlighted = marked.node_mask(adjacency)
        is_edge_highlighted = marked.edge_mask(adjacency)
        if placed is None:
            placed = self.layout.build().compute(adjacency)

        canvas = MatplotGraphMaker(parameters=self.figure) if maker is None else maker
        axes = canvas.access_subplot(index)
        diameters = self.nodes.diameters(axes, adjacency.node_count, sizes)
        self.edges.draw(axes, adjacency, placed, diameters, is_edge_highlighted)
        self.nodes.draw(canvas, index, placed, diameters, colors, is_node_highlighted)
        if labels is not None:
            self.labels.draw(axes, placed, diameters, labels)
        axes.set_aspect("equal")
        axes.margins(MARGIN)
        axes.set_axis_off()
        return canvas


def _checked_positions(positions: ArrayLike, node_count: int) -> Float64Array:
    array = np.asarray(positions, dtype=np.float64)
    if array.shape != (node_count, 2):
        raise ValueError(f"positions must have shape ({node_count}, 2), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("positions must be finite")
    return array


def _checked_colors(
    colors: ArrayLike | NodePartition | None, node_count: int
) -> Float64Array | NodePartition | None:
    if colors is None:
        return None
    if isinstance(colors, NodePartition):
        colors.check_covers(node_count)
        return colors
    return _node_values("node_colors", colors, node_count)


def _node_values(name: str, values: ArrayLike, node_count: int) -> Float64Array:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (node_count,):
        raise ValueError(f"{name} must have shape ({node_count},), got {array.shape}")
    return array
