"""Baseline + Truck Region: selective re-detection, no mask generation."""
from __future__ import annotations

import base64
import re
from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2
import numpy as np


class MaskStore:
    """Load pixel-level Boolean masks from one explicit generator run."""

    def __init__(self, root: Path):
        if not root.is_dir():
            raise FileNotFoundError(f"Mask run directory not found: {root}")
        self.masks = {}
        for folder in sorted(root.iterdir()):
            match = re.fullmatch(r"IC(\d+)_Lane(\d+)", folder.name)
            path = folder / "truck_region.npy"
            if not match or not folder.is_dir() or not path.is_file():
                continue
            key = tuple(map(int, match.groups()))
            if key in self.masks:
                raise ValueError(f"Duplicate IC-Lane: {key}")
            mask = np.load(path, allow_pickle=False)
            if mask.ndim != 2 or mask.dtype != np.bool_ or not mask.any():
                raise ValueError(f"Expected nonempty 2D Boolean Truck Region: {path}")
            mask.setflags(write=False)
            self.masks[key] = mask
        if not self.masks:
            raise ValueError(f"No IC*/Lane masks found under {root}")

    def cameras(self):
        return [{"ic": ic, "lane": lane} for ic, lane in sorted(self.masks)]

    def get(self, ic, lane):
        return self.masks.get((ic, lane))


def subtract_background(image: np.ndarray, truck_region: np.ndarray) -> np.ndarray:
    """Keep pixels within Truck Region; set background to zero."""
    if image.shape[:2] != truck_region.shape:
        raise ValueError("Image and Truck Region dimensions differ.")
    masked = image.copy()
    masked[~truck_region] = 0
    return masked


def encode_image(image: np.ndarray, extension: str = ".png") -> str:
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        raise RuntimeError("Image encoding failed.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


class TruckDetector:
    def __init__(self, model, inference: dict):
        self.model = model
        self.inference = {k: v for k, v in inference.items() if v is not None}
        self.lock = Lock()

    def infer(self, image: np.ndarray) -> dict:
        start = perf_counter()
        result = self.model.predict(source=image, verbose=False, **self.inference)[0]
        elapsed = (perf_counter() - start) * 1000
        boxes = result.boxes
        detections = []
        if boxes is not None and len(boxes):
            coords = boxes.xyxy.cpu().numpy()
            scores = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)
            names = result.names
            for i in np.argsort(-scores, kind="stable"):
                cls = int(classes[i])
                name = names.get(cls, str(cls)) if isinstance(names, dict) else names[cls]
                detections.append({"bbox": [float(v) for v in coords[i]],
                                   "class_id": cls, "class_name": str(name),
                                   "confidence": float(scores[i])})
        return {"detected": bool(detections), "detections": detections,
                "inference_time_ms": round(elapsed, 3)}

    def detect(self, image: np.ndarray, truck_region: np.ndarray) -> dict:
        """Run baseline first; only if no detection, retry with background removed."""
        start = perf_counter()
        # Ultralytics predictor is mutable; serialize access to the shared model.
        with self.lock:
            baseline = self.infer(image)
            redetection = None
            masked = None
            if not baseline["detected"]:
                masked = subtract_background(image, truck_region)
                redetection = self.infer(masked)
        final = redetection if redetection is not None else baseline
        return {
            "baseline": baseline,
            "redetection_attempted": redetection is not None,
            "truck_region_image": encode_image(masked) if masked is not None else None,
            "redetection": redetection,
            "detected": final["detected"],
            "detections": final["detections"],
            # Normalized original for exact coordinate/orientation alignment in browser.
            "original_image": encode_image(image, ".jpg"),
            "image_width": int(image.shape[1]),
            "image_height": int(image.shape[0]),
            "processing_time_ms": round((perf_counter() - start) * 1000, 3),
        }
