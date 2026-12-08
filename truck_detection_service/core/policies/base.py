"""Policy interface retaining full detections for future algorithms."""
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any


class NonOverloadPolicy(ABC):
    @property
    @abstractmethod
    def required_class_ids(self) -> set[int]:
        """Classes that inference must retain for a safe decision."""

    @abstractmethod
    def evaluate(self, detections: Sequence[Mapping[str, Any]]) -> bool:
        """True means non-overload; False means unclassified."""
