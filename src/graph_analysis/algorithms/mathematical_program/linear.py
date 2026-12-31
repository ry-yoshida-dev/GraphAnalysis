from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, cast

import numpy as np
from array_type import Float64Array
from scipy.optimize import linprog

from ...matrix.type_alias import SparseMatrix
from .outcome import LinearProgramOutcome
from .scaling import cost_scale
from .status import LinearProgramStatus


class _Multipliers(Protocol):
    marginals: Float64Array


class _Result(Protocol):
    status: int
    message: str
    x: Float64Array
    lower: _Multipliers
    eqlin: _Multipliers


@dataclass(frozen=True)
class LinearProgram:
    """
    Values from zero up at the least total cost under linear constraints, solved by HiGHS.

    Attributes
    ----------
    costs : Float64Array
        Cost of one unit of each value, with shape ``(M,)``.
    upper_bounds : Float64Array
        Largest each value may be, ``inf`` for no limit, with shape ``(M,)``.
    equalities : SparseMatrix
        Coefficients of the sums that must be equal to :attr:`totals`, with shape ``(E, M)``.
    totals : Float64Array
        What these sums are, with shape ``(E,)``.
    minimum_sums : SparseMatrix | None
        Coefficients of the sums that must reach :attr:`minimum_totals`, with shape ``(K, M)``.
    minimum_totals : Float64Array | None
        What these sums must reach, with shape ``(K,)``.
    """

    costs: Float64Array
    upper_bounds: Float64Array
    equalities: SparseMatrix
    totals: Float64Array
    minimum_sums: SparseMatrix | None = None
    minimum_totals: Float64Array | None = None

    def minimize(self, time_limit_seconds: float | None = None) -> LinearProgramOutcome:
        """
        Find the best values.

        Parameters
        ----------
        time_limit_seconds : float | None
            Time after which the search is given up. ``None`` sets no limit.

        Returns
        -------
        LinearProgramOutcome
            The values, or that there are none.

        Raises
        ------
        TimeoutError
            If the time limit passed.
        RuntimeError
            If the solver failed.
        """
        scale = cost_scale(self.costs)
        # SciPy's stubs do not type the result of a solver chosen by name.
        result = cast(
            _Result,
            linprog(  # type: ignore[call-overload]
                self.costs * scale,
                A_ub=None if self.minimum_sums is None else -self.minimum_sums,  # pyright: ignore[reportArgumentType]
                b_ub=None if self.minimum_totals is None else -self.minimum_totals,
                A_eq=self.equalities,  # pyright: ignore[reportArgumentType]
                b_eq=self.totals,
                bounds=np.column_stack([np.zeros(self.costs.size), self.upper_bounds]),  # pyright: ignore[reportArgumentType]
                method="highs",
                options={}
                if time_limit_seconds is None
                else {"time_limit": max(time_limit_seconds, 0.0)},
            ),
        )
        status = LinearProgramStatus(result.status)
        match status:
            case LinearProgramStatus.OPTIMAL:
                return LinearProgramOutcome(
                    status,
                    np.asarray(result.x, dtype=np.float64),
                    np.asarray(result.lower.marginals, dtype=np.float64) / scale,
                    np.asarray(result.eqlin.marginals, dtype=np.float64) / scale,
                )
            case LinearProgramStatus.INFEASIBLE | LinearProgramStatus.UNBOUNDED:
                return LinearProgramOutcome(status, np.empty(0), np.empty(0), np.empty(0))
            case LinearProgramStatus.TIME_LIMIT:
                raise TimeoutError("the time limit passed before the program was solved")
            case LinearProgramStatus.FAILED:
                raise RuntimeError(f"HiGHS failed: {result.message}")
