from __future__ import annotations

import importlib
import random
from types import ModuleType
from typing import Protocol, cast

from .igraph_graph_factory import IgraphGraphFactory
from .optional_dependency import require_module


class IgraphModule(Protocol):
    """The part of the ``igraph`` module this package calls."""

    @property
    def Graph(self) -> IgraphGraphFactory:  # noqa: N802 - mirrors igraph's name
        """The graph class."""
        ...

    def set_random_number_generator(self, generator: random.Random | ModuleType) -> None:
        """Replace the random number generator igraph draws from."""
        ...


def import_igraph() -> IgraphModule:
    """
    Import python-igraph, an optional dependency.

    Returns
    -------
    IgraphModule
        The module.

    Raises
    ------
    ModuleNotFoundError
        If python-igraph is not installed.
    """
    require_module("igraph", "igraph")
    return cast(IgraphModule, importlib.import_module("igraph"))
