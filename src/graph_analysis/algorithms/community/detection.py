from __future__ import annotations

from dataclasses import dataclass, field

from parameter_validator import ParameterValidator

from ...graphs.graph import Graph
from ...graphs.nodes.partition import NodePartition
from .community_detector import CommunityDetector
from .community_detectors import LeidenCommunityDetector, LouvainCommunityDetector
from .method import CommunityDetectionMethod


@dataclass(frozen=True)
class CommunityDetection:
    """
    Finds communities with the algorithm chosen by an Enum.

    Score the result with :class:`~graph_analysis.metrics.Modularity`.

    Attributes
    ----------
    method : CommunityDetectionMethod
        Algorithm to use.
    is_weighted : bool
        Whether edges count by their weight, which must then be non-negative, or each as
        one.
    leiden : LeidenCommunityDetector
        Settings of the Leiden algorithm.
    louvain : LouvainCommunityDetector
        Settings of the Louvain algorithm.
    """

    method: CommunityDetectionMethod = CommunityDetectionMethod.LEIDEN
    is_weighted: bool = True
    leiden: LeidenCommunityDetector = field(default_factory=LeidenCommunityDetector)
    louvain: LouvainCommunityDetector = field(default_factory=LouvainCommunityDetector)

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(CommunityDetectionMethod, method=self.method)
        ParameterValidator.require_booleans(is_weighted=self.is_weighted)
        ParameterValidator.require_instances(LeidenCommunityDetector, leiden=self.leiden)
        ParameterValidator.require_instances(LouvainCommunityDetector, louvain=self.louvain)

    @property
    def detector(self) -> CommunityDetector:
        """
        Detector selected by :attr:`method`.

        Returns
        -------
        CommunityDetector
            The configured detector.
        """
        match self.method:
            case CommunityDetectionMethod.LEIDEN:
                return self.leiden
            case CommunityDetectionMethod.LOUVAIN:
                return self.louvain

    def detect(self, graph: Graph) -> NodePartition:
        """
        Find communities.

        Parameters
        ----------
        graph : Graph
            Graph to analyze.

        Returns
        -------
        NodePartition
            The communities, numbered in the order their first node appears.

        Raises
        ------
        ValueError
            If edges are weighted and a weight is negative.
        ModuleNotFoundError
            If the method's library is not installed.
        """
        if self.is_weighted and not graph.is_nonnegative:
            raise ValueError("community detection needs non-negative weights")
        return self.detector.detect(graph, self.is_weighted)
