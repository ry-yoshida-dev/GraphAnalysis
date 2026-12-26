from __future__ import annotations

import numpy as np
from array_type import Float64Array
from numpy.typing import ArrayLike


def point_array(points: ArrayLike) -> Float64Array:
    """
    Validate a point cloud.

    Parameters
    ----------
    points : ArrayLike
        Coordinates with shape ``(N, D)``, ``D`` at least one.

    Returns
    -------
    Float64Array
        The coordinates as a float array.

    Raises
    ------
    ValueError
        If the array is not two-dimensional, has no coordinates per point, or a coordinate
        is not finite.
    """
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError(f"points must have shape (N, D) with D >= 1, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("point coordinates must be finite")
    return array
