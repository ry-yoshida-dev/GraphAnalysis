from __future__ import annotations

import random
from dataclasses import dataclass, field

from parameter_validator import ParameterValidator

from .....graphs.graph import Graph
from .....graphs.nodes.partition import NodePartition
from .....interoperability import IgraphConverter
from .....interoperability.igraph.module import import_igraph
from ...community_detector import CommunityDetector
from ...method import CommunityDetectionMethod
from .objective import LeidenObjective


@dataclass(frozen=True)
class LeidenCommunityDetector(CommunityDetector, method=CommunityDetectionMethod.LEIDEN):
    """
    Communities by the Leiden algorithm, from python-igraph.

    Works on directed and undirected graphs; directed modularity compares each edge with
    the product of its source's out-degree and its target's in-degree.

    Attributes
    ----------
    objective : LeidenObjective
        Quality function to maximize.
    resolution : float
        Resolution of the objective, positive. Higher values give more, smaller
        communities.
    beta : float
        Randomness of the refinement step, positive.
    iteration_count : int | None
        Number of passes, igraph's default of two. ``None`` repeats until a pass no longer
        improves the partition, which gains little modularity and can take tens of times
        longer on graphs with weak community structure.
    random_seed : int | None
        Seed of the run, for reproducible results. ``None`` uses igraph's current
        generator.
    is_weighted : bool
        Whether edges count by their weight, which must then be non-negative, or each as
        one.
    converter : IgraphConverter
        Conversion to igraph.

    Notes
    -----
    igraph keeps one process-wide random number generator and offers no way to read it.
    A seeded run installs its own generator and afterwards restores igraph's default, the
    ``random`` module, so a generator installed earlier with
    ``igraph.set_random_number_generator`` is replaced, and seeded runs must not overlap
    across threads.
    """

    objective: LeidenObjective = LeidenObjective.MODULARITY
    resolution: float = 1.0
    beta: float = 0.01
    iteration_count: int | None = 2
    random_seed: int | None = 0
    is_weighted: bool = True
    converter: IgraphConverter = field(default_factory=IgraphConverter)

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(LeidenObjective, objective=self.objective)
        ParameterValidator.require_real_numbers(resolution=self.resolution, beta=self.beta)
        ParameterValidator.require_integers(iteration_count=self.iteration_count)
        ParameterValidator.require_seeds(random_seed=self.random_seed)
        ParameterValidator.require_booleans(is_weighted=self.is_weighted)
        ParameterValidator.require_instances(IgraphConverter, converter=self.converter)
        if not self.resolution > 0.0:
            raise ValueError(f"resolution must be positive, got {self.resolution}")
        if not self.beta > 0.0:
            raise ValueError(f"beta must be positive, got {self.beta}")
        if self.iteration_count is not None and self.iteration_count < 1:
            raise ValueError(f"iteration_count must be positive, got {self.iteration_count}")

    def detect(self, graph: Graph) -> NodePartition:
        """
        Find communities.

        Parameters
        ----------
        graph : Graph
            Graph to analyze, with non-negative weights when they are used.

        Returns
        -------
        NodePartition
            The communities, numbered in the order their first node appears.

        Raises
        ------
        ValueError
            If edges are weighted and a weight is negative.
        ModuleNotFoundError
            If python-igraph is not installed.
        """
        if self.is_weighted and not graph.is_nonnegative:
            raise ValueError("community detection needs non-negative weights")
        igraph = import_igraph()
        converted = self.converter.to_igraph(graph)
        if self.random_seed is not None:
            igraph.set_random_number_generator(random.Random(self.random_seed))
        try:
            clustering = converted.community_leiden(
                objective_function=self.objective.value,
                weights=self.converter.weight_attribute if self.is_weighted else None,
                resolution=self.resolution,
                beta=self.beta,
                n_iterations=-1 if self.iteration_count is None else self.iteration_count,
            )
        finally:
            if self.random_seed is not None:
                # igraph draws from the random module unless told otherwise.
                igraph.set_random_number_generator(random)
        return NodePartition.from_labels(clustering.membership)
