from enum import Enum


class GraphModelMethod(Enum):
    """
    Random graph model.

    Attributes
    ----------
    ERDOS_RENYI : GraphModelMethod
        Every pair an edge independently with one probability.
    STOCHASTIC_BLOCK : GraphModelMethod
        Nodes in blocks, each pair an edge with a probability set by its blocks.
    BARABASI_ALBERT : GraphModelMethod
        Preferential attachment, giving a power-law degree distribution.
    """

    ERDOS_RENYI = "erdos_renyi"
    STOCHASTIC_BLOCK = "stochastic_block"
    BARABASI_ALBERT = "barabasi_albert"
