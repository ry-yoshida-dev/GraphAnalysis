from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator
from scipy.sparse import csr_array, diags_array

from .....matrix.matrices.adjacency import AdjacencyMatrix
from .....matrix.matrices.transition import TransitionMatrix
from .....matrix.type_alias import SparseMatrix
from ...centrality import Centrality
from ...linear_system.solver import LinearSystemSolver
from ...method import CentralityMethod
from .dangling_node_policy import DanglingNodePolicy


@dataclass(frozen=True)
class PageRankCentrality(Centrality, method=CentralityMethod.PAGE_RANK):
    """
    Stationary distribution of a random surfer who follows an out-edge or teleports.

    With probability ``damping`` the surfer follows an out-edge, chosen in proportion to its
    weight; otherwise it teleports to a node drawn from the personalization vector ``v``.
    The ranks solve the linear system ``x = d P^T x + d u (dangling . x) + (1 - d) v``,
    where ``u`` is where the surfer jumps from a dangling node. The rank-one dangling term is
    removed exactly by solving with two right-hand sides, ``v`` and ``u``, so every solver
    works on the sparse ``P^T`` alone.

    Attributes
    ----------
    damping : float
        Probability of following an edge, in ``[0, 1)``.
    is_weighted : bool
        Whether to follow an edge in proportion to its weight, or uniformly over the
        out-edges. Weighted ranks need non-negative weights.
    dangling_policy : DanglingNodePolicy
        Where the surfer goes from a node without out-edges.
    solver : LinearSystemSolver
        How the linear system is solved.
    """

    damping: float = 0.85
    is_weighted: bool = True
    dangling_policy: DanglingNodePolicy = DanglingNodePolicy.PERSONALIZATION
    solver: LinearSystemSolver = field(default_factory=LinearSystemSolver)

    def __post_init__(self) -> None:
        ParameterValidator.require_real_numbers(damping=self.damping)
        ParameterValidator.require_booleans(is_weighted=self.is_weighted)
        ParameterValidator.require_instances(
            DanglingNodePolicy, dangling_policy=self.dangling_policy
        )
        ParameterValidator.require_instances(LinearSystemSolver, solver=self.solver)
        if not 0.0 <= self.damping < 1.0:
            raise ValueError(f"damping must lie in [0, 1), got {self.damping}")

    def compute(
        self, adjacency: AdjacencyMatrix, personalization: ArrayLike | None = None
    ) -> Float64Array:
        """
        Score every node.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to analyze.
        personalization : ArrayLike | None
            Non-negative teleport weights, one per node, with a positive sum; normalized to
            sum to one. ``None`` teleports uniformly.

        Returns
        -------
        Float64Array
            Ranks with shape ``(N,)``, summing to one.

        Raises
        ------
        ValueError
            If the personalization is not a non-negative weight per node with a positive
            sum, or the ranks are weighted and a weight is negative.
        """
        node_count = adjacency.node_count
        weights = None if personalization is None else np.asarray(personalization, np.float64)
        if weights is not None:
            if weights.shape != (node_count,):
                raise ValueError(
                    f"personalization must have one weight per node, got shape "
                    f"{weights.shape} for {node_count} nodes"
                )
            if np.any(weights < 0.0) or (node_count > 0 and not weights.sum() > 0.0):
                raise ValueError(
                    "personalization must be a non-negative vector with a positive sum"
                )
        if node_count == 0:
            return np.empty(0, dtype=np.float64)
        teleport = (
            np.full(node_count, 1.0 / node_count) if weights is None else weights / weights.sum()
        )
        transition_matrix = TransitionMatrix.from_adjacency(adjacency, self.is_weighted)
        transition: SparseMatrix = transition_matrix.sparse
        is_dangling = transition_matrix.is_dangling
        if self.dangling_policy is DanglingNodePolicy.SELF_LOOP:
            transition = csr_array(
                transition + diags_array(is_dangling.astype(np.float64), format="csr")
            )
            is_dangling = np.zeros(node_count, dtype=np.bool_)
        dangling_jump = (
            np.full(node_count, 1.0 / node_count)
            if self.dangling_policy is DanglingNodePolicy.UNIFORM
            else teleport
        )
        return self._solve(transition, is_dangling.astype(np.float64), teleport, dangling_jump)

    def _solve(
        self,
        transition: SparseMatrix,
        dangling: Float64Array,
        teleport: Float64Array,
        dangling_jump: Float64Array,
    ) -> Float64Array:
        damping = self.damping
        operator: SparseMatrix = csr_array(transition.T)
        is_shared = dangling_jump is teleport or not np.any(dangling)
        offsets = teleport if is_shared else np.column_stack([teleport, dangling_jump])
        solutions = self.solver.solve(operator, damping, offsets)
        teleport_part = solutions if is_shared else solutions[:, 0]
        jump_part = solutions if is_shared else solutions[:, 1]
        # The dangling mass c = dangling . x solves c = (1-d) dangling.y1 + d c dangling.y2.
        dangling_mass = (
            (1.0 - damping)
            * float(dangling @ teleport_part)
            / (1.0 - damping * float(dangling @ jump_part))
        )
        ranks = (1.0 - damping) * teleport_part + damping * dangling_mass * jump_part
        return ranks / ranks.sum()
