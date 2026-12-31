# pyright: reportUnknownMemberType=false

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.markers import MarkerStyle
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path
from parameter_validator import ParameterValidator

from ..matrix.edges.edge_list import EdgeList
from ..matrix.matrices.adjacency import AdjacencyMatrix
from .value_scaling import scaled_between

EDGE_ORDER = 1.0
# Diameter of the ring that marks a self-loop, over that of its node.
LOOP_SIZE_RATIO = 1.4


@dataclass(frozen=True)
class EdgeDrawer:
    """
    Draws edges as lines, or as arrows for a directed graph, and self-loops as rings.

    Two opposite directed edges are bent apart, so that both show.

    Attributes
    ----------
    color : str
        Color of the edges, as a Matplotlib color.
    opacity : float
        Opacity of the edges, from 0 to 1.
    width : float
        Width in points, positive.
    is_width_weighted : bool
        Whether a heavier edge is drawn thicker, growing linearly from ``width`` at the
        smallest weight to ``maximum_width`` at the largest.
    maximum_width : float
        Width of the heaviest edge in points when widths follow the weights, at least
        ``width``.
    highlight_color : str
        Color of highlighted edges.
    highlight_width : float
        Width added to highlighted edges in points, non-negative.
    unhighlighted_opacity : float
        Opacity of the other edges when some are highlighted, from 0 to 1.
    arrow_size : float
        Length scale of the arrowheads in points, positive.
    curvature : float
        Bend of opposite edges, as the height of the arc over the distance of its ends.
    """

    color: str = "#7F8A99"
    opacity: float = 0.7
    width: float = 0.8
    is_width_weighted: bool = False
    maximum_width: float = 4.0
    highlight_color: str = "#E4572E"
    highlight_width: float = 1.2
    unhighlighted_opacity: float = 0.35
    arrow_size: float = 8.0
    curvature: float = 0.15

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(
            str, color=self.color, highlight_color=self.highlight_color
        )
        ParameterValidator.require_booleans(is_width_weighted=self.is_width_weighted)
        ParameterValidator.require_finite_numbers(
            opacity=self.opacity,
            width=self.width,
            maximum_width=self.maximum_width,
            highlight_width=self.highlight_width,
            unhighlighted_opacity=self.unhighlighted_opacity,
            arrow_size=self.arrow_size,
            curvature=self.curvature,
        )
        if not 0.0 <= self.opacity <= 1.0:
            raise ValueError(f"opacity must lie in [0, 1], got {self.opacity}")
        if not 0.0 <= self.unhighlighted_opacity <= 1.0:
            raise ValueError(
                f"unhighlighted_opacity must lie in [0, 1], got {self.unhighlighted_opacity}"
            )
        if not 0.0 < self.width <= self.maximum_width:
            raise ValueError(
                f"width must be positive and at most maximum_width, got {self.width} "
                + f"and {self.maximum_width}"
            )
        if self.highlight_width < 0.0:
            raise ValueError(f"highlight_width must be non-negative, got {self.highlight_width}")
        if not self.arrow_size > 0.0:
            raise ValueError(f"arrow_size must be positive, got {self.arrow_size}")

    def draw(
        self,
        axes: Axes,
        adjacency: AdjacencyMatrix,
        positions: Float64Array,
        diameters: Float64Array,
        is_highlighted: BoolArray,
    ) -> None:
        """
        Draw every edge.

        Parameters
        ----------
        axes : Axes
            Subplot to draw on.
        adjacency : AdjacencyMatrix
            The graph.
        positions : Float64Array
            Coordinates of the nodes, with shape ``(N, 2)``.
        diameters : Float64Array
            Node diameters in points, with shape ``(N,)``.
        is_highlighted : BoolArray
            Whether each edge of ``adjacency.edges()`` is highlighted, with shape ``(M,)``.
        """
        edges = adjacency.edges()
        if edges.edge_count == 0:
            return
        widths = self._widths(edges, is_highlighted)
        colors = self._colors(is_highlighted)
        is_loop = edges.sources == edges.targets
        loops = np.flatnonzero(is_loop)
        # Highlighted edges come last, on top of the others.
        links = np.flatnonzero(~is_loop)
        links = links[np.argsort(is_highlighted[links], kind="stable")]
        if loops.size > 0:
            nodes = edges.sources[loops]
            self._draw_loops(axes, positions[nodes], diameters[nodes], widths[loops], colors[loops])
        selected = EdgeList(edges.sources[links], edges.targets[links], edges.weights[links])
        if not adjacency.is_symmetric:
            self._draw_arrows(axes, selected, positions, diameters, widths[links], colors[links])
        else:
            segments = np.stack([positions[selected.sources], positions[selected.targets]], axis=1)
            _ = axes.add_collection(
                LineCollection(
                    list(segments),
                    linewidths=widths[links],
                    colors=colors[links],
                    zorder=EDGE_ORDER,
                )
            )

    def _widths(self, edges: EdgeList, is_highlighted: BoolArray) -> Float64Array:
        widths = (
            scaled_between(edges.weights, self.width, self.maximum_width)
            if self.is_width_weighted
            else np.full(edges.edge_count, self.width)
        )
        return np.asarray(widths + self.highlight_width * is_highlighted, dtype=np.float64)

    def _colors(self, is_highlighted: BoolArray) -> Float64Array:
        opacity = self.unhighlighted_opacity if np.any(is_highlighted) else self.opacity
        choices = np.array([to_rgba(self.color, opacity), to_rgba(self.highlight_color)])
        return np.asarray(choices[is_highlighted.astype(np.intp)], dtype=np.float64)

    def _draw_arrows(
        self,
        axes: Axes,
        edges: EdgeList,
        positions: Float64Array,
        diameters: Float64Array,
        widths: Float64Array,
        colors: Float64Array,
    ) -> None:
        keys = edges.sources.astype(np.int64) * len(positions) + edges.targets
        opposite_keys = edges.targets.astype(np.int64) * len(positions) + edges.sources
        bends = np.where(np.isin(keys, opposite_keys), self.curvature, 0.0)
        starts, ends = positions[edges.sources], positions[edges.targets]
        radii = diameters / 2.0
        # Between nodes on one point an arrow has no direction.
        for link in np.flatnonzero(np.any(starts != ends, axis=1)).tolist():
            width = float(widths[link])
            _ = axes.add_patch(
                FancyArrowPatch(
                    (float(starts[link, 0]), float(starts[link, 1])),
                    (float(ends[link, 0]), float(ends[link, 1])),
                    arrowstyle="-|>",
                    connectionstyle=f"arc3,rad={float(bends[link])}",
                    mutation_scale=self.arrow_size + width,
                    shrinkA=float(radii[edges.sources[link]]),
                    shrinkB=float(radii[edges.targets[link]]),
                    linewidth=width,
                    color=tuple(colors[link].tolist()),
                    zorder=EDGE_ORDER,
                )
            )

    @staticmethod
    def _draw_loops(
        axes: Axes,
        centers: Float64Array,
        diameters: Float64Array,
        widths: Float64Array,
        colors: Float64Array,
    ) -> None:
        # A ring touching the marker's origin hangs from the center of its node, which covers the
        # upper part. A marker scales its farthest point to half the marker size.
        ring = Path.circle(center=(0.0, -0.5), radius=0.5)
        _ = axes.scatter(
            centers[:, 0],
            centers[:, 1],
            s=(2.0 * LOOP_SIZE_RATIO * diameters) ** 2,
            marker=MarkerStyle(ring),
            facecolors="none",
            edgecolors=[tuple(color) for color in colors.tolist()],
            linewidths=widths.tolist(),
            zorder=EDGE_ORDER,
            # The limits follow the nodes, so a ring at the border would lose its lower part.
            clip_on=False,
        )
