from __future__ import annotations

from ...method_config import MethodConfig
from ...method_registry import MethodRegistry
from .graph_model import GraphModel
from .method import GraphModelMethod


class GraphModelConfig(MethodConfig[GraphModelMethod, GraphModel]):
    """
    A random graph model and its parameters.

    Written as ``{method: erdos_renyi, parameters: {node_count: 100, edge_probability: 0.1}}``.
    """

    @staticmethod
    def implementations() -> MethodRegistry[GraphModelMethod, GraphModel]:
        """
        Get the registered implementations.

        Returns
        -------
        MethodRegistry[GraphModelMethod, GraphModel]
            The implementations by method.
        """
        return GraphModel.implementations
