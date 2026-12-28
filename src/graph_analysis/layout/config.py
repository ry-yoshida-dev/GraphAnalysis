from __future__ import annotations

from ..method_config import MethodConfig
from ..method_registry import MethodRegistry
from .layout import Layout
from .method import LayoutMethod


class LayoutConfig(MethodConfig[LayoutMethod, Layout]):
    """
    A layout and its parameters.

    Written as ``{method: stress, parameters: {is_weighted: true}}``.
    """

    @staticmethod
    def implementations() -> MethodRegistry[LayoutMethod, Layout]:
        """
        Get the registered implementations.

        Returns
        -------
        MethodRegistry[LayoutMethod, Layout]
            The implementations by method.
        """
        return Layout.implementations
