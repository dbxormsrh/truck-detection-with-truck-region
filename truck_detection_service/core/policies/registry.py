from .base import NonOverloadPolicy


class PolicyRegistry:
    def __init__(self):
        self._policies = {}

    def register(self, name, policy_type):
        if not isinstance(name, str) or not name or name in self._policies:
            raise ValueError(f"Invalid or duplicate policy name: {name}")
        if not isinstance(policy_type, type) or not issubclass(policy_type, NonOverloadPolicy):
            raise ValueError("Policy must implement NonOverloadPolicy")
        self._policies[name] = policy_type

    def names(self):
        return tuple(sorted(self._policies))

    def create(self, name, config):
        if not isinstance(name, str) or name not in self._policies:
            raise ValueError(f"Unknown policy: {name}")
        if not isinstance(config, dict):
            raise ValueError(f"Policy configuration must be an object: {name}")
        return self._policies[name](config)
