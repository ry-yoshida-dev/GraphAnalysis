from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Self, override

from .method_registry import MethodRegistry


@dataclass(frozen=True, eq=False)
class MethodConfig[M: Enum, T](ABC):
    """
    An algorithm chosen by its method, with its parameters, as written in a config section.

    Builds from a section such as ``{method: leiden, parameters: {resolution: 0.5}}`` through
    DataclassInitializer or DictConfigHandler. Each family subclasses it once, naming the
    registry of its implementations; the subclass adds no fields. The parameters are
    validated on construction, and two configs are equal when they build equal
    implementations.

    Attributes
    ----------
    method : M
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's implementation; missing fields take their defaults.
    """

    method: M
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _ = self.build()

    @staticmethod
    @abstractmethod
    def implementations() -> MethodRegistry[M, T]:
        """
        Get the registry of the family's implementations.

        Returns
        -------
        MethodRegistry[M, T]
            The registry.
        """

    @classmethod
    def from_implementation(cls, implementation: T) -> Self:
        """
        Describe a configured implementation by its method and parameters.

        Parameters
        ----------
        implementation : T
            A registered settings dataclass, such as ``LobpcgEigenSolver(max_iterations=100)``.

        Returns
        -------
        Self
            The config that builds an equal implementation.

        Raises
        ------
        TypeError
            If ``implementation`` is not a dataclass instance.
        KeyError
            If its type is not registered.
        """
        if not is_dataclass(implementation) or isinstance(implementation, type):
            raise TypeError(f"{implementation!r} is not a dataclass instance")
        method = cls.implementations().get_method(type(implementation))
        parameters: dict[str, object | None] = {
            entry.name: getattr(implementation, entry.name)
            for entry in fields(implementation)
            if entry.init
        }
        return cls(method, parameters)

    def build(self) -> T:
        """
        Build the implementation of the method.

        Returns
        -------
        T
            The implementation, configured by the parameters.
        """
        return self.implementations().build(self.method, self.parameters)

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, type(self)):
            return NotImplemented
        return bool(self.build() == other.build())
