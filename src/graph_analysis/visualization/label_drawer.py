# pyright: reportUnknownMemberType=false

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from array_type import Float64Array
from matplotlib.axes import Axes
from matplotlib.patheffects import withStroke
from parameter_validator import ParameterValidator

from ..matrix.node_labels import NodeLabels

LABEL_ORDER = 4.0
# Below this share of the offset, a direction counts as neither left nor right, up nor down.
CENTERED_SHARE = 0.3


@dataclass(frozen=True)
class LabelDrawer:
    """
    Writes the label of each node beside it, outlined so that it reads on top of edges.

    Attributes
    ----------
    font_size : float
        Font size in points, positive.
    color : str
        Text color, as a Matplotlib color.
    outline_color : str
        Color of the outline around the text.
    outline_width : float
        Width of the outline in points, non-negative.
    angle : float
        Direction from a node to its label in degrees, counterclockwise from the right.
    gap : float
        Distance between a node and its label in points.
    """

    font_size: float = 8.0
    color: str = "#222222"
    outline_color: str = "white"
    outline_width: float = 1.5
    angle: float = 45.0
    gap: float = 2.5

    def __post_init__(self) -> None:
        ParameterValidator.require_finite_numbers(
            font_size=self.font_size,
            outline_width=self.outline_width,
            angle=self.angle,
            gap=self.gap,
        )
        ParameterValidator.require_instances(
            str, color=self.color, outline_color=self.outline_color
        )
        if not self.font_size > 0.0:
            raise ValueError(f"font_size must be positive, got {self.font_size}")
        if self.outline_width < 0.0:
            raise ValueError(f"outline_width must be non-negative, got {self.outline_width}")

    def draw(
        self,
        axes: Axes,
        positions: Float64Array,
        diameters: Float64Array,
        labels: NodeLabels[Any],
    ) -> None:
        """
        Write every label.

        Parameters
        ----------
        axes : Axes
            Subplot to draw on.
        positions : Float64Array
            Coordinates with shape ``(N, 2)``.
        diameters : Float64Array
            Node diameters in points, with shape ``(N,)``.
        labels : NodeLabels[Any]
            Label of each node, written by ``str``.
        """
        right, up = math.cos(math.radians(self.angle)), math.sin(math.radians(self.angle))
        outline = [withStroke(linewidth=2.0 * self.outline_width, foreground=self.outline_color)]
        for label, (x, y), diameter in zip(
            labels, positions.tolist(), diameters.tolist(), strict=True
        ):
            distance = diameter / 2.0 + self.gap
            _ = axes.annotate(
                str(label),
                (x, y),
                xytext=(right * distance, up * distance),
                textcoords="offset points",
                color=self.color,
                fontsize=self.font_size,
                ha=self._side(right, "left", "right"),
                va=self._side(up, "bottom", "top"),
                path_effects=outline,
                zorder=LABEL_ORDER,
            )

    @staticmethod
    def _side[S: str](share: float, positive: S, negative: S) -> S | Literal["center"]:
        # The edge of the text that faces the node.
        if abs(share) < CENTERED_SHARE:
            return "center"
        return positive if share > 0.0 else negative
