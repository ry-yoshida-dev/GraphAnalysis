from __future__ import annotations

from enum import Enum
from typing import Literal


class ConnectionType(Enum):
    """
    What joins two nodes into one component.

    In an undirected graph both give the same components.

    Attributes
    ----------
    WEAK : ConnectionType
        A path between the nodes when edge directions are ignored.
    STRONG : ConnectionType
        A directed path each way. The strong components of a directed graph form an acyclic
        condensation; found by Pearce's algorithm in ``O(N + M)``.
    """

    WEAK = "weak"
    STRONG = "strong"

    @property
    def scipy_code(self) -> Literal["weak", "strong"]:
        """
        Name of the connection in ``scipy.sparse.csgraph.connected_components``.

        Returns
        -------
        Literal["weak", "strong"]
            The SciPy connection code.
        """
        match self:
            case ConnectionType.WEAK:
                return "weak"
            case ConnectionType.STRONG:
                return "strong"
