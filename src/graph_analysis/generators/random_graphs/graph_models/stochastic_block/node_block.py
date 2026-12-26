from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator


@dataclass(frozen=True)
class NodeBlock:
    """
    One block of a stochastic block model.

    Attributes
    ----------
    size : int
        Number of nodes in the block, non-negative.
    edge_probabilities : tuple[float, ...]
        Chance that a pair from this block to each block of the model is an edge, one per
        block in model order, each in ``[0, 1]``.
    """

    size: int
    edge_probabilities: tuple[float, ...]

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(size=self.size)
        ParameterValidator.require_instances(tuple, edge_probabilities=self.edge_probabilities)
        ParameterValidator.require_real_numbers(
            **{
                f"edge_probabilities[{index}]": probability
                for index, probability in enumerate(self.edge_probabilities)
            }
        )
        if self.size < 0:
            raise ValueError(f"size must be non-negative, got {self.size}")
        if not all(0.0 <= probability <= 1.0 for probability in self.edge_probabilities):
            raise ValueError(
                f"edge probabilities must lie in [0, 1], got {self.edge_probabilities}"
            )
