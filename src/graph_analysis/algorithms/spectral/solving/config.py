from __future__ import annotations

from ....method_config import MethodConfig
from ....method_registry import MethodRegistry
from .eigen_solver import EigenSolver
from .method import EigenSolverMethod


class EigenSolverConfig(MethodConfig[EigenSolverMethod, EigenSolver]):
    """
    An eigen solver and its parameters.

    Written as ``{method: lobpcg, parameters: {max_iterations: 1000}}``.
    """

    @staticmethod
    def implementations() -> MethodRegistry[EigenSolverMethod, EigenSolver]:
        """
        Get the registered eigen solvers.

        Returns
        -------
        MethodRegistry[EigenSolverMethod, EigenSolver]
            The solvers by method.
        """
        return EigenSolver.implementations
