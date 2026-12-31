from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array
from scipy.optimize import Bounds, LinearConstraint, milp

from .scaling import cost_scale
from .status import LinearProgramStatus


@dataclass(frozen=True)
class BinaryProgram:
    """
    Choice of items at the least total cost under linear constraints, solved by HiGHS.

    Attributes
    ----------
    costs : Float64Array
        Cost of choosing each item, with shape ``(M,)``.
    constraints : Sequence[LinearConstraint]
        Constraints on which items are chosen, as zeros and ones.
    """

    costs: Float64Array
    constraints: Sequence[LinearConstraint]

    def minimize(self, time_limit_seconds: float | None = None) -> BoolArray | None:
        """
        Find the best choice, exact to about a billionth of the largest cost.

        Parameters
        ----------
        time_limit_seconds : float | None
            Time after which the search is given up. ``None`` sets no limit.

        Returns
        -------
        BoolArray | None
            Whether each item is chosen, with shape ``(M,)``. ``None`` when no choice meets the
            constraints.

        Raises
        ------
        TimeoutError
            If the time limit passed.
        RuntimeError
            If the solver failed.
        """
        limit = np.inf if time_limit_seconds is None else max(time_limit_seconds, 0.0)
        result = milp(
            self.costs * cost_scale(self.costs),
            integrality=np.ones(self.costs.size, dtype=np.int64),
            bounds=Bounds(0.0, 1.0),
            constraints=self.constraints,
            options={"mip_rel_gap": 0.0, "time_limit": limit},
        )
        match LinearProgramStatus(result.status):
            case LinearProgramStatus.OPTIMAL:
                return np.asarray(result.x, dtype=np.float64) > 0.5
            case LinearProgramStatus.INFEASIBLE:
                return None
            case LinearProgramStatus.TIME_LIMIT:
                raise TimeoutError("the time limit passed before the program was solved")
            case LinearProgramStatus.UNBOUNDED | LinearProgramStatus.FAILED:
                raise RuntimeError(f"HiGHS failed: {result.message}")
