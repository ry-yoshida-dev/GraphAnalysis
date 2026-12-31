from enum import Enum


class SteinerTreeMethod(Enum):
    """
    Algorithm that finds a light tree connecting chosen nodes.

    Attributes
    ----------
    MEHLHORN : SteinerTreeMethod
        Mehlhorn's algorithm, ``O(M + N log N)``. The tree weighs less than twice the lightest,
        and usually only a few percent more. The default.
    DREYFUS_WAGNER : SteinerTreeMethod
        Dreyfus and Wagner's dynamic program over sets of terminals. The tree is the lightest;
        time triples and memory doubles with every terminal, so it is meant for up to about
        twelve.
    """

    MEHLHORN = "mehlhorn"
    DREYFUS_WAGNER = "dreyfus_wagner"
