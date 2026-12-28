from __future__ import annotations

import numpy as np
from array_type import Float64Array, FloatArray


def scaled_between(values: FloatArray, low: float, high: float) -> Float64Array:
    """
    Map values linearly so that their smallest becomes ``low`` and their largest ``high``.

    Parameters
    ----------
    values : FloatArray
        Finite values with shape ``(K,)``.
    low : float
        Result for the smallest value, and for all values when they are equal.
    high : float
        Result for the largest value.

    Returns
    -------
    Float64Array
        The mapped values, with shape ``(K,)``.
    """
    if values.size == 0:
        return np.zeros(0, dtype=np.float64)
    smallest, span = float(values.min()), float(np.ptp(values))
    if span == 0.0:
        return np.full(values.shape, low, dtype=np.float64)
    return np.asarray(low + (high - low) * ((values - smallest) / span), dtype=np.float64)
