from __future__ import annotations

from collections.abc import Mapping
from enum import Enum

from dataclass_initializer import DataclassInitializer


class MethodRegistry[M: Enum, T]:
    """
    The implementations of one family of interchangeable algorithms, by method.

    The abstract class of a family holds one registry, and each concrete subclass registers
    itself under its method when its class statement names it, such as
    ``class LeidenCommunityDetector(CommunityDetector, method=CommunityDetectionMethod.LEIDEN)``.
    A :class:`~graph_analysis.MethodConfig` then builds the implementation a config section
    names.
    """

    def __init__(self) -> None:
        self._types: dict[M, type[T]] = {}

    def register(self, method: M, implementation: type[T]) -> None:
        """
        Register the implementation of a method.

        Parameters
        ----------
        method : M
            The method.
        implementation : type[T]
            The settings dataclass that implements it.

        Raises
        ------
        TypeError
            If the method already has an implementation.
        """
        if method in self._types:
            raise TypeError(f"{method.value} already has an implementation")
        self._types[method] = implementation

    def get_implementation(self, method: M) -> type[T]:
        """
        Get the implementation of a method.

        Parameters
        ----------
        method : M
            The method.

        Returns
        -------
        type[T]
            The registered implementation.

        Raises
        ------
        KeyError
            If the method has no implementation.
        """
        return self._types[method]

    def get_method(self, implementation: type[T]) -> M:
        """
        Get the method an implementation is registered under.

        Parameters
        ----------
        implementation : type[T]
            The implementation.

        Returns
        -------
        M
            Its method.

        Raises
        ------
        KeyError
            If the implementation is not registered.
        """
        for method, registered in self._types.items():
            if registered is implementation:
                return method
        raise KeyError(f"{implementation.__name__} is not registered")

    def build(self, method: M, parameters: Mapping[str, object | None]) -> T:
        """
        Build the implementation of a method from its parameters.

        Parameters
        ----------
        method : M
            The method.
        parameters : Mapping[str, object | None]
            Fields of the implementation; missing fields take their defaults.

        Returns
        -------
        T
            The implementation.

        Raises
        ------
        ValueError
            If a parameter is not a field of the implementation.
        """
        return DataclassInitializer.build(self.get_implementation(method), parameters)
