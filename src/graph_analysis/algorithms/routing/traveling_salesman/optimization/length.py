from __future__ import annotations

import numpy as np
from array_type import Float64Array, IndexArray


def tour_length(costs: Float64Array, order: IndexArray) -> float:
    """
    Add up the costs of a closed tour.

    Parameters
    ----------
    costs : Float64Array
        Cost between every two stops, with shape ``(S, S)``.
    order : IndexArray
        Stops in the order of the tour.

    Returns
    -------
    float
        Cost of every step, including the one from the last stop back to the first.
    """
    return float(costs[order, np.roll(order, -1)].sum())
