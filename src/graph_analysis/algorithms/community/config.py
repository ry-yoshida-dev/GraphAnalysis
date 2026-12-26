from __future__ import annotations

from ...method_config import MethodConfig
from ...method_registry import MethodRegistry
from .community_detector import CommunityDetector
from .method import CommunityDetectionMethod


class CommunityDetectionConfig(MethodConfig[CommunityDetectionMethod, CommunityDetector]):
    """
    A community detection algorithm and its parameters.

    Written as ``{method: louvain, parameters: {resolution: 0.5}}``. Score the result with
    :class:`~graph_analysis.metrics.Modularity`.
    """

    @staticmethod
    def implementations() -> MethodRegistry[CommunityDetectionMethod, CommunityDetector]:
        """
        Get the registered community detectors.

        Returns
        -------
        MethodRegistry[CommunityDetectionMethod, CommunityDetector]
            The detectors by method.
        """
        return CommunityDetector.implementations
