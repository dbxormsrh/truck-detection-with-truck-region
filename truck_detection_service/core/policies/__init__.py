from .base import NonOverloadPolicy
from .class_based import ClassBasedPolicy
from .registry import PolicyRegistry


def default_registry():
    registry = PolicyRegistry()
    registry.register("class_based", ClassBasedPolicy)
    return registry


__all__ = ["NonOverloadPolicy", "ClassBasedPolicy", "PolicyRegistry", "default_registry"]
