from __future__ import annotations

from ....method_config import MethodConfig
from ....method_registry import MethodRegistry
from .cluster_assigner import ClusterAssigner
from .method import ClusterAssignmentMethod


class ClusterAssignmentConfig(MethodConfig[ClusterAssignmentMethod, ClusterAssigner]):
    """
    A cluster assignment and its parameters.

    Written as ``{method: discretization, parameters: {restart_count: 10}}``.
    """

    @staticmethod
    def implementations() -> MethodRegistry[ClusterAssignmentMethod, ClusterAssigner]:
        """
        Get the registered implementations.

        Returns
        -------
        MethodRegistry[ClusterAssignmentMethod, ClusterAssigner]
            The implementations by method.
        """
        return ClusterAssigner.implementations
