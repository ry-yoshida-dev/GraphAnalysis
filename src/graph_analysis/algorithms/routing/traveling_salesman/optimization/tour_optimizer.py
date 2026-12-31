from __future__ import annotations

from abc import ABC, abstractmethod
from itertools import permutations
from typing import ClassVar

import numpy as np
from array_type import Float64Array, IndexArray

from .....method_registry import MethodRegistry
from .method import TourOptimizationMethod

ENUMERATED_STOP_COUNT = 3


class TourOptimizer(ABC):
    """
    Orders stops into a short closed tour, given the cost between every two of them.

    Each concrete subclass names its method in the class statement, which registers it so that
    :class:`TourOptimizerConfig` can build it from a config section.

    Attributes
    ----------
    method : TourOptimizationMethod
        The method the optimizer implements.
    is_exact : bool
        Whether the tours are proven to be the shortest.
    """

    method: ClassVar[TourOptimizationMethod]
    is_exact: ClassVar[bool]
    implementations: ClassVar[MethodRegistry[TourOptimizationMethod, TourOptimizer]] = (
        MethodRegistry()
    )

    def __init_subclass__(
        cls, *, method: TourOptimizationMethod, is_exact: bool, **kwargs: object
    ) -> None:
        super().__init_subclass__(**kwargs)
        cls.method = method
        cls.is_exact = is_exact
        TourOptimizer.implementations.register(method, cls)

    def optimize(self, costs: Float64Array) -> IndexArray:
        """
        Order the stops.

        Parameters
        ----------
        costs : Float64Array
            ``costs[a, b]`` is the cost from stop ``a`` to stop ``b``, ``inf`` where no travel is
            possible, with shape ``(S, S)``. The diagonal is ignored. Equal to its transpose
            exactly when the direction of travel does not matter.

        Returns
        -------
        IndexArray
            Every stop once, in the order of the tour, which then returns to the first.

        Raises
        ------
        ValueError
            If the costs are not square, are not a number or are ``-inf``, or no tour was found.
        """
        if costs.ndim != 2 or costs.shape[0] != costs.shape[1]:
            raise ValueError(f"costs must be square, got shape {costs.shape}")
        stop_count = costs.shape[0]
        prepared = np.array(costs, dtype=np.float64)
        np.fill_diagonal(prepared, np.inf)
        if np.any(np.isnan(prepared)) or np.any(np.isneginf(prepared)):
            raise ValueError("costs must be numbers above -inf")
        if stop_count <= 1:
            return np.arange(stop_count, dtype=np.intp)
        order = (
            self._enumerated(prepared)
            if stop_count <= ENUMERATED_STOP_COUNT
            else self._optimize(prepared)
        )
        if not np.isfinite(self._tour_length(prepared, order)):
            proof = (
                "none exists"
                if self.is_exact or stop_count <= ENUMERATED_STOP_COUNT
                else "the local search is no proof that none exists"
            )
            raise ValueError(f"found no tour that visits every stop once; {proof}")
        return order

    @abstractmethod
    def _optimize(self, costs: Float64Array) -> IndexArray:
        """
        Order more than three stops.

        Parameters
        ----------
        costs : Float64Array
            Cost between every two stops, ``inf`` on the diagonal and where no travel is possible.

        Returns
        -------
        IndexArray
            Every stop once. The tour may use a missing connection when no other was found.
        """

    @staticmethod
    def _enumerated(costs: Float64Array) -> IndexArray:
        orders = [
            np.array((0, *rest), dtype=np.intp) for rest in permutations(range(1, costs.shape[0]))
        ]
        return min(orders, key=lambda order: TourOptimizer._tour_length(costs, order))

    @staticmethod
    def _tour_length(costs: Float64Array, order: IndexArray) -> float:
        """
        Add up the costs of a closed tour.

        Parameters
        ----------
        costs : Float64Array
            Cost between every two stops, with shape ``(S, S)``.
        order : IndexArray
            Stops in the order of the tour.

        Returns
        -------
        float
            Cost of every step, including the one from the last stop back to the first.
        """
        return float(costs[order, np.roll(order, -1)].sum())
