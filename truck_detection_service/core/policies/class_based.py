from .base import NonOverloadPolicy


def class_ids(value, label):
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a nonempty list of class IDs")
    if any(type(item) is not int or item < 0 for item in value):
        raise ValueError(f"{label} must contain nonnegative integer class IDs")
    if len(set(value)) != len(value):
        raise ValueError(f"{label} contains duplicate class IDs")
    return set(value)


class ClassBasedPolicy(NonOverloadPolicy):
    def __init__(self, config):
        self.required = class_ids(config.get("required_any_class_ids"), "required_any_class_ids")
        self.excluded = class_ids(config.get("excluded_class_ids"), "excluded_class_ids")
        if self.required & self.excluded:
            raise ValueError("Required and excluded class IDs must not overlap")

    @property
    def required_class_ids(self):
        return self.required | self.excluded

    def evaluate(self, detections):
        found = {d["class_id"] for d in detections}
        return bool(found & self.required) and not bool(found & self.excluded)
