from __future__ import annotations


class CliqueSearch:
    """
    Branch and bound for the largest clique among a few nodes, with sets held as bits.

    Parameters
    ----------
    nodes : list[int]
        Nodes to choose from.
    neighbors : list[list[int]]
        Neighbors of every node of the graph, without itself.
    """

    def __init__(self, nodes: list[int], neighbors: list[list[int]]) -> None:
        # Nodes with many ties come first, which makes the bound by colors tighter.
        members = set(nodes)
        ties = {node: members.intersection(neighbors[node]) for node in nodes}
        self._nodes: list[int] = sorted(nodes, key=lambda node: len(ties[node]), reverse=True)
        places = {node: place for place, node in enumerate(self._nodes)}
        self._adjacent: list[int] = [
            sum(1 << places[other] for other in ties[node]) for node in self._nodes
        ]
        self._best: list[int] = []
        self._best_size: int = 0

    def larger_than(self, size: int) -> list[int]:
        """
        Find the largest clique.

        Parameters
        ----------
        size : int
            Number of nodes the clique must exceed.

        Returns
        -------
        list[int]
            Its nodes. Empty when no clique exceeds ``size``.
        """
        self._best, self._best_size = [], size
        self._expand([], (1 << len(self._nodes)) - 1)
        return [self._nodes[place] for place in self._best]

    def _expand(self, clique: list[int], candidates: int) -> None:
        # Nodes of one color are not joined, so a clique has at most one of each color: a
        # candidate can add no more nodes than there are colors up to its own.
        colored: list[tuple[int, int]] = []
        uncolored, color = candidates, 0
        while uncolored:
            color += 1
            available = uncolored
            while available:
                bit = available & -available
                place = bit.bit_length() - 1
                available &= ~(bit | self._adjacent[place])
                uncolored ^= bit
                colored.append((place, color))
        for place, bound in reversed(colored):
            if len(clique) + bound <= self._best_size:
                return
            extended = [*clique, place]
            remaining = candidates & self._adjacent[place]
            if remaining:
                self._expand(extended, remaining)
            elif len(extended) > self._best_size:
                self._best, self._best_size = extended, len(extended)
            candidates ^= 1 << place
