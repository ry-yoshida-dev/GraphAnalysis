# pyright: reportUnknownMemberType=false

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, StringArray
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib_utilities import (
    ColorbarParameters,
    ColorMap,
    Marker,
    MatplotGraphMaker,
    ScatterParameters,
    SubplotIndex,
)
from parameter_validator import ParameterValidator

from ..algorithms.node_partition import NodePartition
from .value_scaling import scaled_between

POINTS_PER_INCH = 72.0
# Share of the subplot that nodes of automatic size cover, and the diameters it is kept within.
COVERAGE = 0.05
SMALLEST_DIAMETER = 2.0
LARGEST_DIAMETER = 14.0
NODE_ORDER = 3.0


@dataclass(frozen=True)
class NodeDrawer:
    """
    Draws nodes as discs, colored by group or by value.

    Attributes
    ----------
    color : str
        Fill color of nodes without a value or group, as a Matplotlib color.
    missing_color : str
        Fill color of nodes whose value is not finite, such as unreachable ones.
    outline_color : str
        Color of the outlines.
    outline_width : float
        Width of the outlines in points, non-negative.
    highlight_color : str
        Outline color of highlighted nodes.
    highlight_width : float
        Outline width of highlighted nodes in points, non-negative.
    diameter : float | None
        Diameter in points, positive. ``None`` fits it to the number of nodes and the size
        of the subplot.
    maximum_size_ratio : float
        Diameter of the node with the largest size value over that of the smallest, at least
        one.
    value_color_map : ColorMap
        Colors of numeric values.
    group_color_map : ColorMap
        Colors of groups. A qualitative map repeats once it runs out of colors.
    is_color_bar_shown : bool
        Whether to add a color bar when nodes are colored by value.
    """

    color: str = "#4C78A8"
    missing_color: str = "#D0D4DA"
    outline_color: str = "white"
    outline_width: float = 0.5
    highlight_color: str = "#E4572E"
    highlight_width: float = 1.8
    diameter: float | None = None
    maximum_size_ratio: float = 3.0
    value_color_map: ColorMap = ColorMap.VIRIDIS
    group_color_map: ColorMap = ColorMap.TAB10
    is_color_bar_shown: bool = True

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(
            str,
            color=self.color,
            missing_color=self.missing_color,
            outline_color=self.outline_color,
            highlight_color=self.highlight_color,
        )
        ParameterValidator.require_finite_numbers(
            outline_width=self.outline_width,
            highlight_width=self.highlight_width,
            maximum_size_ratio=self.maximum_size_ratio,
        )
        ParameterValidator.require_instances(
            ColorMap, value_color_map=self.value_color_map, group_color_map=self.group_color_map
        )
        ParameterValidator.require_booleans(is_color_bar_shown=self.is_color_bar_shown)
        if self.outline_width < 0.0:
            raise ValueError(f"outline_width must be non-negative, got {self.outline_width}")
        if self.highlight_width < 0.0:
            raise ValueError(f"highlight_width must be non-negative, got {self.highlight_width}")
        if self.maximum_size_ratio < 1.0:
            raise ValueError(
                f"maximum_size_ratio must be at least 1, got {self.maximum_size_ratio}"
            )
        if self.diameter is not None:
            ParameterValidator.require_finite_numbers(diameter=self.diameter)
            if not self.diameter > 0.0:
                raise ValueError(f"diameter must be positive, got {self.diameter}")

    def diameters(self, axes: Axes, node_count: int, sizes: Float64Array | None) -> Float64Array:
        """
        Diameter of each node.

        Parameters
        ----------
        axes : Axes
            Subplot the nodes are drawn on.
        node_count : int
            Number of nodes.
        sizes : Float64Array | None
            Value each diameter grows with, with shape ``(N,)``, or ``None`` for equal nodes.

        Returns
        -------
        Float64Array
            Diameters in points, with shape ``(N,)``.
        """
        smallest = self.diameter
        if smallest is None:
            extent = axes.get_window_extent()
            points_per_pixel = POINTS_PER_INCH / axes.figure.dpi
            area = extent.width * extent.height * points_per_pixel**2
            fitted = math.sqrt(COVERAGE * area / max(node_count, 1))
            smallest = min(max(fitted, SMALLEST_DIAMETER), LARGEST_DIAMETER)
        if sizes is None:
            return np.full(node_count, smallest, dtype=np.float64)
        return scaled_between(sizes, smallest, smallest * self.maximum_size_ratio)

    def draw(
        self,
        maker: MatplotGraphMaker,
        index: SubplotIndex,
        positions: Float64Array,
        diameters: Float64Array,
        colors: Float64Array | NodePartition | None,
        is_highlighted: BoolArray,
    ) -> None:
        """
        Draw every node.

        Parameters
        ----------
        maker : MatplotGraphMaker
            Figure to draw on.
        index : SubplotIndex
            Subplot to draw on.
        positions : Float64Array
            Coordinates with shape ``(N, 2)``.
        diameters : Float64Array
            Diameters in points, with shape ``(N,)``.
        colors : Float64Array | NodePartition | None
            A value or a group for each node, or ``None`` for one color.
        is_highlighted : BoolArray
            Whether each node is highlighted, with shape ``(N,)``.
        """
        match colors:
            case None:
                fills = np.full(len(positions), self.color)
                self._scatter(maker, index, positions, diameters, fills, is_highlighted)
            case NodePartition():
                color_map = self.group_color_map.colormap_object
                fills = np.asarray(color_map(colors.labels % color_map.N))
                self._scatter(maker, index, positions, diameters, fills, is_highlighted)
            case _:
                self._draw_values(maker, index, positions, diameters, colors, is_highlighted)

    def _draw_values(
        self,
        maker: MatplotGraphMaker,
        index: SubplotIndex,
        positions: Float64Array,
        diameters: Float64Array,
        values: Float64Array,
        is_highlighted: BoolArray,
    ) -> None:
        is_finite = np.isfinite(values)
        is_missing = ~is_finite
        if np.any(is_missing):
            fills = np.full(int(is_missing.sum()), self.missing_color)
            self._scatter(
                maker,
                index,
                positions[is_missing],
                diameters[is_missing],
                fills,
                is_highlighted[is_missing],
            )
        if not np.any(is_finite):
            return
        points = self._scatter(
            maker,
            index,
            positions[is_finite],
            diameters[is_finite],
            values[is_finite],
            is_highlighted[is_finite],
        )
        if self.is_color_bar_shown:
            _ = maker.set_colorbar(
                index, mappable=points, subparams=ColorbarParameters(fraction=0.04)
            )

    def _scatter(
        self,
        maker: MatplotGraphMaker,
        index: SubplotIndex,
        positions: Float64Array,
        diameters: Float64Array,
        fills: Float64Array | StringArray,
        is_highlighted: BoolArray,
    ) -> PathCollection:
        # One value per node goes through the color map; color names and RGBA rows do not.
        is_value = fills.ndim == 1 and np.issubdtype(fills.dtype, np.floating)
        points = maker.scatter(
            positions[:, 0],
            positions[:, 1],
            index,
            ScatterParameters(
                s=diameters**2,
                c=fills,
                cmap=self.value_color_map if is_value else None,
                marker=Marker.CIRCLE,
                linewidths=np.where(
                    is_highlighted, self.highlight_width, self.outline_width
                ).tolist(),
                edgecolors=np.where(
                    is_highlighted, self.highlight_color, self.outline_color
                ).tolist(),
                zorder=NODE_ORDER,
            ),
        )
        # The limits follow the centers, so a node at the border would lose its outer part.
        points.set_clip_on(False)
        return points
