from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array

from ....matrix.type_alias import SparseMatrix


@dataclass(frozen=True)
class MinimumCostFlow:
    """
    The cheapest flow that takes the supply of some nodes to the demand of others.

    Attributes
    ----------
    total_cost : float
        Sum over the edges of flow times cost.
    flow_matrix : SparseMatrix
        Flow on each edge, with shape ``(N, N)``. Entry ``(u, v)`` is the flow from ``u`` to
        ``v``; only positive flows are stored.
    potentials : Float64Array
        Price of one unit at each node, with shape ``(N,)``, up to a constant for each
        component. An edge that carries flow below its capacity costs exactly the price at its
        target less that at its source; one without flow costs at least that. This certifies
        the flow as the cheapest.
    """

    total_cost: float
    flow_matrix: SparseMatrix
    potentials: Float64Array
