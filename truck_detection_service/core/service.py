"""Shared orchestration and startup validation, without HTTP dependencies."""
from .policies import default_registry
from .policies.class_based import class_ids


class CameraNotFoundError(ValueError):
    pass


def configured_classes(config):
    names = config.get("model_classes")
    if not isinstance(names, dict) or not names:
        raise ValueError("model_classes must be a nonempty ID-to-name object")
    if any(not isinstance(k, str) or not k.isdecimal() or str(int(k)) != k
           or not isinstance(v, str) or not v.strip() for k, v in names.items()):
        raise ValueError("model_classes requires canonical nonnegative IDs and nonempty names")
    mapped = {int(k): v for k, v in names.items()}
    if set(mapped) != set(range(len(mapped))) or len(set(mapped.values())) != len(mapped):
        raise ValueError("model_classes requires contiguous IDs and unique names")
    return mapped


def create_policy(config, registry=None):
    names = configured_classes(config)
    settings = config.get("non_overload")
    if not isinstance(settings, dict) or not isinstance(settings.get("policies"), dict):
        raise ValueError("non_overload must define production_policy and policies")
    name = settings.get("production_policy")
    if not isinstance(name, str) or name not in settings["policies"]:
        raise ValueError("production_policy must reference configured policy settings")
    policy = (registry or default_registry()).create(name, settings["policies"][name])
    if not policy.required_class_ids <= names.keys():
        raise ValueError("Policy references unknown model class IDs")
    selected = config["inference"].get("classes")
    if selected is not None:
        retained = class_ids(selected, "inference.classes")
        if not retained <= names.keys():
            raise ValueError("inference.classes contains unknown class IDs")
        if not policy.required_class_ids <= retained:
            raise ValueError("inference.classes excludes classes required by the production policy")
    return policy


def validate_model_classes(model, config):
    expected = configured_classes(config)
    actual = getattr(model, "names", None)
    if isinstance(actual, (list, tuple)):
        actual = dict(enumerate(actual))
    if not isinstance(actual, dict) or actual != expected:
        raise ValueError("model.names does not match configured model_classes")


class DetectionService:
    def __init__(self, detector, masks, policy):
        self.detector = detector
        self.masks = masks
        self.policy = policy

    def detect(self, image, use_truck_region=False, ic=None, lane=None, *, include_images=True):
        mask = None
        if use_truck_region:
            if type(ic) is not int or type(lane) is not int:
                raise ValueError("IC and Lane are required integers when use_truck_region=true")
            mask = self.masks.get(ic, lane)
            if mask is None:
                raise CameraNotFoundError("Truck Region not found for this IC-Lane.")
            if image.shape[:2] != mask.shape:
                raise ValueError("Image resolution does not match Truck Region.")
        return self.detector.detect(image, mask, include_images=include_images)

    def classify(self, image, use_truck_region=False, ic=None, lane=None, *, include_images=True):
        """Return detections and classification from the same inference run."""
        result = self.detect(image, use_truck_region, ic, lane, include_images=include_images)
        return {**result, "is_non_overload": bool(self.policy.evaluate(result["detections"]))}

    def is_non_overload(self, image, use_truck_region=False, ic=None, lane=None):
        """Boolean-only core convenience API, without preview encoding."""
        return self.classify(image, use_truck_region, ic, lane, include_images=False)["is_non_overload"]
