from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array, IndexArray


@dataclass(frozen=True)
class RankedPaths:
    """
    Loopless paths between two nodes, shortest first.

    Attributes
    ----------
    lengths : Float64Array
        Length of each path, ascending, with shape ``(K,)``.
    paths : tuple[IndexArray, ...]
        Nodes of each path from source to target, both included, aligned with
        :attr:`lengths`.
    """

    lengths: Float64Array
    paths: tuple[IndexArray, ...]

    def __post_init__(self) -> None:
        if self.lengths.shape != (len(self.paths),):
            raise ValueError(
                f"lengths must have one entry per path, got {self.lengths.shape} for "
                f"{len(self.paths)} paths"
            )

    @property
    def path_count(self) -> int:
        """
        Number of paths found.

        Returns
        -------
        int
            At most the number asked for; fewer when fewer loopless paths exist.
        """
        return len(self.paths)
