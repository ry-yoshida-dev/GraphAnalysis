from __future__ import annotations

import numpy as np
from array_type import Float64Array

# HiGHS works to absolute tolerances of about 1e-7 to 1e-6, so the largest cost is scaled to this.
LARGEST_COEFFICIENT = 1_000.0


def cost_scale(costs: Float64Array) -> float:
    """
    Factor that brings costs into the range HiGHS solves precisely.

    Parameters
    ----------
    costs : Float64Array
        The finite costs.

    Returns
    -------
    float
        What to multiply them by, positive.
    """
    largest = float(np.abs(costs).max(initial=0.0))
    return LARGEST_COEFFICIENT / largest if largest > 0.0 else 1.0
