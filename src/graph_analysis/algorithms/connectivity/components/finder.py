from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from parameter_validator import ParameterValidator
from scipy.sparse import csgraph

from ....matrix.matrices.adjacency import AdjacencyMatrix
from ...node_partition import NodePartition
from .connection_type import ConnectionType


@dataclass(frozen=True)
class ComponentFinder:
    """
    Partitions the nodes into connected components in ``O(N + M)``.

    Attributes
    ----------
    connection : ConnectionType
        What joins two nodes into one component.
    """

    connection: ConnectionType = ConnectionType.WEAK

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(ConnectionType, connection=self.connection)

    def find(self, adjacency: AdjacencyMatrix) -> NodePartition:
        """
        Find the components.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to partition.

        Returns
        -------
        NodePartition
            Component label of every node.
        """
        count, labels = csgraph.connected_components(
            adjacency.sparse,
            directed=not adjacency.is_symmetric,
            connection=self.connection.scipy_code,
        )
        return NodePartition(labels=labels.astype(np.intp), count=int(count))
