from __future__ import annotations

from ...method_config import MethodConfig
from ...method_registry import MethodRegistry
from .centrality import Centrality
from .method import CentralityMethod


class CentralityConfig(MethodConfig[CentralityMethod, Centrality]):
    """
    A centrality measure and its parameters.

    Written as ``{method: page_rank, parameters: {damping: 0.9}}``.
    """

    @staticmethod
    def implementations() -> MethodRegistry[CentralityMethod, Centrality]:
        """
        Get the registered implementations.

        Returns
        -------
        MethodRegistry[CentralityMethod, Centrality]
            The implementations by method.
        """
        return Centrality.implementations
