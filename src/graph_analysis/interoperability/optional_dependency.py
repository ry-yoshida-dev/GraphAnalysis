from __future__ import annotations

import importlib.util


def require_module(module: str, extra: str) -> None:
    """
    Check that an optional dependency is installed.

    Parameters
    ----------
    module : str
        Name the dependency is imported by.
    extra : str
        Extra of this package that installs it.

    Raises
    ------
    ModuleNotFoundError
        If the dependency is not installed.
    """
    if importlib.util.find_spec(module) is None:
        raise ModuleNotFoundError(f"{module} is not installed; install graph-analysis[{extra}]")
