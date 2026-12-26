from __future__ import annotations

from .....method_config import MethodConfig
from .....method_registry import MethodRegistry
from .method import BetweennessSolverMethod
from .solver import BetweennessSolver


class BetweennessSolverConfig(MethodConfig[BetweennessSolverMethod, BetweennessSolver]):
    """
    A betweenness solver and its parameters.

    Written as ``{method: networkx, parameters: {sample_count: 100}}``.
    """

    @staticmethod
    def implementations() -> MethodRegistry[BetweennessSolverMethod, BetweennessSolver]:
        """
        Get the registered implementations.

        Returns
        -------
        MethodRegistry[BetweennessSolverMethod, BetweennessSolver]
            The implementations by method.
        """
        return BetweennessSolver.implementations
