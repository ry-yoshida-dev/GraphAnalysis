from __future__ import annotations

import random
from collections.abc import Generator
from contextlib import contextmanager

from .module import import_igraph


@contextmanager
def seeded_igraph(random_seed: int | None) -> Generator[None]:
    """
    Run igraph calls with their own random numbers.

    igraph keeps one process-wide random number generator and offers no way to read it. The
    default, the ``random`` module, is restored afterwards, so a generator installed earlier
    with ``igraph.set_random_number_generator`` is replaced, and seeded calls must not
    overlap across threads.

    Parameters
    ----------
    random_seed : int | None
        Seed of the generator. ``None`` leaves igraph's current generator in place.

    Raises
    ------
    ModuleNotFoundError
        If python-igraph is not installed.
    """
    if random_seed is None:
        yield
        return
    igraph = import_igraph()
    igraph.set_random_number_generator(random.Random(random_seed))
    try:
        yield
    finally:
        # igraph draws from the random module unless told otherwise.
        igraph.set_random_number_generator(random)
