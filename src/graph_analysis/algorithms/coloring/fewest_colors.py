from __future__ import annotations

import time

import numpy as np
from array_type import IndexArray
from scipy.optimize import LinearConstraint
from scipy.sparse import csr_array, eye_array, hstack, kron

from ...matrix.matrices.adjacency import AdjacencyMatrix
from ..clique import MaximumCliqueFinder
from ..clique.edge_cover import clique_edge_cover
from ..mathematical_program import BinaryProgram
from .greedy import saturation_colors


def fewest_colors(adjacency: AdjacencyMatrix, time_limit_seconds: float | None) -> IndexArray:
    """
    Color a graph with as few colors as possible.

    A clique needs a color for each of its nodes. From that number on, an integer program asks
    whether so many colors are enough, until they are or the greedy coloring needs no more.

    Parameters
    ----------
    adjacency : AdjacencyMatrix
        Undirected graph without self-loops.
    time_limit_seconds : float | None
        Time after which the search is given up. ``None`` sets no limit.

    Returns
    -------
    IndexArray
        Color of each node, from zero, with shape ``(N,)``.

    Raises
    ------
    TimeoutError
        If the time limit passed.
    """
    started = time.monotonic()
    colors = saturation_colors(adjacency)
    if colors.size == 0:
        return colors
    clique = MaximumCliqueFinder().find(adjacency)
    cliques = clique_edge_cover(adjacency)
    node_count = adjacency.node_count
    for color_count in range(clique.size, int(colors.max()) + 1):
        # Item ``c * N + v`` gives node ``v`` color ``c``. The nodes of the clique get theirs in
        # advance, which leaves out colorings that differ only in the names of the colors.
        one_each = csr_array(hstack([eye_array(node_count)] * color_count))
        one_per_clique = csr_array(kron(eye_array(color_count), cliques))
        given = np.arange(clique.size) * node_count + clique
        fixed = csr_array(
            (np.ones(clique.size), (np.zeros(clique.size, dtype=np.intp), given)),
            shape=(1, color_count * node_count),
        )
        remaining = (
            None
            if time_limit_seconds is None
            else time_limit_seconds - (time.monotonic() - started)
        )
        is_chosen = BinaryProgram(
            np.zeros(color_count * node_count),
            [
                LinearConstraint(one_each, 1.0, 1.0),
                LinearConstraint(one_per_clique, -np.inf, 1.0),
                LinearConstraint(fixed, clique.size, clique.size),
            ],
        ).minimize(remaining)
        if is_chosen is not None:
            return np.argmax(is_chosen.reshape(color_count, node_count), axis=0)
    return colors
