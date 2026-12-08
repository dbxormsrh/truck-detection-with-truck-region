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
    """Discover masks without loading them; validate requested cameras only."""

    def __init__(self, root: Path):
        self.masks = {}
        self.paths = {}
        self.duplicates = set()
        self.lock = Lock()
        if not root.is_dir():
            return
        for folder in sorted(root.iterdir()):
            match = re.fullmatch(r"IC(\d+)_Lane(\d+)", folder.name)
            path = folder / "truck_region.npy"
            if not match or not folder.is_dir() or not path.is_file():
                continue
            key = tuple(map(int, match.groups()))
            if key in self.paths:
                self.duplicates.add(key)
            self.paths[key] = path

    def cameras(self):
        return [{"ic": ic, "lane": lane} for ic, lane in sorted(self.paths)]

    def get(self, ic, lane):
        key = (ic, lane)
        with self.lock:
            if key in self.duplicates:
                raise ValueError(f"Duplicate IC-Lane: {key}")
            if key not in self.paths:
                return None
            if key not in self.masks:
                try:
                    mask = np.load(self.paths[key], allow_pickle=False)
                except (OSError, ValueError, EOFError) as exc:
                    raise ValueError("Unable to load Truck Region mask") from exc
                if isinstance(mask, np.lib.npyio.NpzFile):
                    mask.close()
                    raise ValueError("Truck Region must be a NumPy array, not an archive")
                if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.dtype != np.bool_ or not mask.any():
                    raise ValueError("Expected nonempty 2D Boolean Truck Region")
                mask.setflags(write=False)
                self.masks[key] = mask
            return self.masks[key]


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

    def detect(self, image: np.ndarray, truck_region: np.ndarray | None = None,
               *, include_images: bool = True) -> dict:
        """Run baseline first; only if no detection, retry with background removed."""
        start = perf_counter()
        # Ultralytics predictor is mutable; serialize access to the shared model.
        with self.lock:
            baseline = self.infer(image)
            redetection = None
            masked = None
            if truck_region is not None and not baseline["detected"]:
                masked = subtract_background(image, truck_region)
                redetection = self.infer(masked)
        final = redetection if redetection is not None else baseline
        return {
            "baseline": baseline,
            "redetection_attempted": redetection is not None,
            "truck_region_image": encode_image(masked) if include_images and masked is not None else None,
            "redetection": redetection,
            "detected": final["detected"],
            "detections": final["detections"],
            # Normalized original for exact coordinate/orientation alignment in browser.
            "original_image": encode_image(image, ".jpg") if include_images else None,
            "image_width": int(image.shape[1]),
            "image_height": int(image.shape[0]),
            "processing_time_ms": round((perf_counter() - start) * 1000, 3),
        }
