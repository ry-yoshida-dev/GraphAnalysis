from __future__ import annotations

import numpy as np
from array_type import BoolArray, Float64Array
from scipy.sparse import csgraph, csr_array

from .......matrix.edges.direction import EdgeDirection
from .......matrix.matrices.weight import WeightMatrix
from ......flow.maximum_flow.solver import MaximumFlowSolver
from .tour_program import TourProgram

# Values of a relaxed solution are rounded to this many steps, for integer capacities.
CAPACITY_SCALE = 1_000_000
# How much too little a cut must carry to count as violated.
VIOLATION_TOLERANCE = 1e-4


def component_cuts(program: TourProgram, values: Float64Array) -> list[BoolArray]:
    """
    Find sets of stops the chosen connections never leave.

    Parameters
    ----------
    program : TourProgram
        The program.
    values : Float64Array
        Share of each connection that is chosen, with shape ``(M,)``.

    Returns
    -------
    list[BoolArray]
        Members of each set. Empty when every stop is reached from every other.
    """
    is_used = values > VIOLATION_TOLERANCE
    used = csr_array(
        (values[is_used], (program.sources[is_used], program.targets[is_used])),
        shape=(program.stop_count, program.stop_count),
    )
    count, labels = csgraph.connected_components(used, directed=False)
    if count == 1:
        return []
    return [np.asarray(labels == label) for label in range(count)]


def violated_cuts(program: TourProgram, values: Float64Array) -> list[BoolArray]:
    """
    Find sets of stops the chosen connections leave too rarely.

    The connections as capacities must carry the flow of a tour from the first stop to every
    other, so a smaller maximum flow gives such a set, and there is none when all are large
    enough.

    Parameters
    ----------
    program : TourProgram
        The program.
    values : Float64Array
        Share of each connection that is chosen, with shape ``(M,)``.

    Returns
    -------
    list[BoolArray]
        Members of each set.
    """
    apart = component_cuts(program, values)
    if apart:
        return apart
    is_used = values > VIOLATION_TOLERANCE / program.stop_count
    capacities = WeightMatrix.from_edges(
        program.stop_count,
        program.sources[is_used],
        program.targets[is_used],
        np.round(values[is_used] * CAPACITY_SCALE),
        EdgeDirection.DIRECTED if program.is_directed else EdgeDirection.UNDIRECTED,
    )
    needed = (program.connections_per_row - VIOLATION_TOLERANCE) * CAPACITY_SCALE
    solver = MaximumFlowSolver()
    cuts: list[BoolArray] = []
    # In and out flows of a set are equal, so one direction finds every violated set.
    for stop in range(1, program.stop_count):
        flow = solver.solve(capacities, 0, stop)
        if flow.value < needed:
            cuts.append(flow.is_source_side)
    return cuts
