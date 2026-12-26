from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csgraph

from ....graphs.graph import Graph
from ....graphs.nodes.partition import NodePartition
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

    def find(self, graph: Graph) -> NodePartition:
        """
        Find the components.

        Parameters
        ----------
        graph : Graph
            Graph to partition.

        Returns
        -------
        NodePartition
            Component label of every node.
        """
        count, labels = csgraph.connected_components(
            graph.weight_matrix.sparse,
            directed=graph.is_directed,
            connection=self.connection.scipy_code,
        )
        return NodePartition(labels=labels.astype(np.intp), count=int(count))
