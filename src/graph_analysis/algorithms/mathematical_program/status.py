from __future__ import annotations

from enum import Enum


class LinearProgramStatus(Enum):
    """
    How the solution of a program ended, by the code SciPy reports.

    Attributes
    ----------
    OPTIMAL : LinearProgramStatus
        The best values were found.
    TIME_LIMIT : LinearProgramStatus
        The time limit passed first.
    INFEASIBLE : LinearProgramStatus
        No values meet the constraints.
    UNBOUNDED : LinearProgramStatus
        Values that meet the constraints exist at any cost, however low.
    FAILED : LinearProgramStatus
        The solver ran into numerical difficulties.
    """

    OPTIMAL = 0
    TIME_LIMIT = 1
    INFEASIBLE = 2
    UNBOUNDED = 3
    FAILED = 4
