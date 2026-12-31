from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array

from .status import LinearProgramStatus


@dataclass(frozen=True)
class LinearProgramOutcome:
    """
    What the solution of a linear program gave.

    Attributes
    ----------
    status : LinearProgramStatus
        Whether it was solved: optimal, infeasible or unbounded. The other fields are empty
        unless it is optimal.
    values : Float64Array
        The best values, with shape ``(M,)``.
    reduced_costs : Float64Array
        What raising each value from zero would add to the total cost, with shape ``(M,)``.
    prices : Float64Array
        What one more unit on the right-hand side of each equality would add to the total cost.
    """

    status: LinearProgramStatus
    values: Float64Array
    reduced_costs: Float64Array
    prices: Float64Array
