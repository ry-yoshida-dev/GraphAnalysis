from enum import Enum


class LeidenObjective(Enum):
    """
    Quality function the Leiden algorithm maximizes.

    Attributes
    ----------
    MODULARITY : LeidenObjective
        Modularity: edges inside communities beyond those expected at random given the
        degrees. Its resolution limit merges communities smaller than about ``sqrt(M)``
        edges; a higher resolution counters it.
    CPM : LeidenObjective
        Constant Potts model: edges inside communities minus ``resolution`` times the
        number of node pairs inside them. Free of the resolution limit, and ``resolution``
        is the minimum density a community must reach, in edge weight per node pair.
    """

    MODULARITY = "modularity"
    CPM = "CPM"
