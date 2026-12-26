from enum import Enum


class SpectrumEnd(Enum):
    """
    Which end of the spectrum to compute.

    Attributes
    ----------
    SMALLEST : SpectrumEnd
        The algebraically smallest eigenvalues. For a Laplacian these describe the
        connectivity and the cluster structure.
    LARGEST : SpectrumEnd
        The algebraically largest eigenvalues. For an adjacency matrix the largest is the
        spectral radius of a connected graph.
    """

    SMALLEST = "smallest"
    LARGEST = "largest"
