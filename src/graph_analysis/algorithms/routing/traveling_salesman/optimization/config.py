from __future__ import annotations

from .....method_config import MethodConfig
from .....method_registry import MethodRegistry
from .method import TourOptimizationMethod
from .tour_optimizer import TourOptimizer


class TourOptimizerConfig(MethodConfig[TourOptimizationMethod, TourOptimizer]):
    """
    A tour optimizer and its parameters.

    Written as ``{method: local_search, parameters: {perturbations_per_stop: 100}}``.
    """

    @staticmethod
    def implementations() -> MethodRegistry[TourOptimizationMethod, TourOptimizer]:
        """
        Get the registered tour optimizers.

        Returns
        -------
        MethodRegistry[TourOptimizationMethod, TourOptimizer]
            The optimizers by method.
        """
        return TourOptimizer.implementations
