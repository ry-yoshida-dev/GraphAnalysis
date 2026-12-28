from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from parameter_validator import ParameterValidator

from ....conversion import NetworkxConverter
from ....matrix.matrices.adjacency import AdjacencyMatrix
from ...node_partition import NodePartition
from ..community_detector import CommunityDetector
from ..method import CommunityDetectionMethod


@dataclass(frozen=True)
class LouvainCommunityDetector(CommunityDetector, method=CommunityDetectionMethod.LOUVAIN):
    """
    Communities by the Louvain algorithm, from NetworkX.

    Works on directed and undirected graphs, with directed modularity on directed ones.

    Attributes
    ----------
    resolution : float
        Resolution of modularity, positive. Higher values give more, smaller communities.
    threshold : float
        Smallest modularity gain that continues to the next level, positive.
    max_level : int | None
        Maximum number of aggregation levels. ``None`` continues until no gain remains.
    random_seed : int | None
        Seed of the node order, for reproducible results.
    is_weighted : bool
        Whether edges count by their weight, which must then be non-negative, or each as
        one.
    converter : NetworkxConverter
        Conversion to NetworkX.
    """

    resolution: float = 1.0
    threshold: float = 1e-7
    max_level: int | None = None
    random_seed: int | None = 0
    is_weighted: bool = True
    converter: NetworkxConverter = field(default_factory=NetworkxConverter)

    def __post_init__(self) -> None:
        ParameterValidator.require_real_numbers(
            resolution=self.resolution, threshold=self.threshold
        )
        ParameterValidator.require_integers(max_level=self.max_level)
        ParameterValidator.require_seeds(random_seed=self.random_seed)
        ParameterValidator.require_booleans(is_weighted=self.is_weighted)
        ParameterValidator.require_instances(NetworkxConverter, converter=self.converter)
        if not self.resolution > 0.0:
            raise ValueError(f"resolution must be positive, got {self.resolution}")
        if not self.threshold > 0.0:
            raise ValueError(f"threshold must be positive, got {self.threshold}")
        if self.max_level is not None and self.max_level < 1:
            raise ValueError(f"max_level must be positive, got {self.max_level}")

    def detect(self, adjacency: AdjacencyMatrix) -> NodePartition:
        """
        Find communities.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to analyze, with non-negative weights when they are used.

        Returns
        -------
        NodePartition
            The communities, numbered in the order their first node appears.

        Raises
        ------
        ValueError
            If edges are weighted and a weight is negative.
        ModuleNotFoundError
            If NetworkX is not installed.
        """
        if self.is_weighted and not adjacency.is_nonnegative:
            raise ValueError("community detection needs non-negative weights")
        converted = self.converter.to_networkx(adjacency)
        import networkx

        # The stubs leave one parameter type unknown; the call itself is fully typed.
        communities = networkx.community.louvain_communities(  # pyright: ignore[reportUnknownMemberType]
            converted,
            weight=self.converter.weight_attribute if self.is_weighted else None,
            resolution=self.resolution,
            threshold=self.threshold,
            max_level=self.max_level,
            seed=self.random_seed,
        )
        labels = np.empty(adjacency.node_count, dtype=np.intp)
        for label, members in enumerate(communities):
            labels[np.fromiter(members, dtype=np.intp)] = label
        return NodePartition.from_labels(labels)
