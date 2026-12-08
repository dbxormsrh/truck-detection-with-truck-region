"""Production FastAPI server; core algorithms are shared independently."""
from __future__ import annotations

import json
import hashlib
from copy import deepcopy
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

if __package__:
    from .core.detector import MaskStore, TruckDetector
    from .core.service import DetectionService, CameraNotFoundError, create_policy, validate_model_classes
else:
    from core.detector import MaskStore, TruckDetector
    from core.service import DetectionService, CameraNotFoundError, create_policy, validate_model_classes

BASE_DIR = Path(__file__).resolve().parent


class Detection(BaseModel):
    bbox: list[float]
    class_id: int
    class_name: str
    confidence: float


class DetectionAttempt(BaseModel):
    detected: bool
    detections: list[Detection]
    inference_time_ms: float


class NonOverloadResponse(BaseModel):
    ic: int | None
    lane: int | None
    baseline: DetectionAttempt
    redetection_attempted: bool
    truck_region_image: str | None
    redetection: DetectionAttempt | None
    detected: bool
    detections: list[Detection]
    original_image: str
    image_width: int
    image_height: int
    processing_time_ms: float
    is_non_overload: bool = Field(description="True: non-overload. False: unclassified, not confirmed overload.")


def load_model(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Model weights not found: {path}")
    from ultralytics import YOLO
    return YOLO(str(path))


def load_config():
    local = BASE_DIR / "config.local.json"
    path = local if local.is_file() else BASE_DIR / "config.json"
    return json.loads(path.read_text(encoding="utf-8"))


def create_app(config=None, model_factory=load_model):
    config = deepcopy(config if config is not None else load_config())
    policy = create_policy(config)

    @asynccontextmanager
    async def lifespan(app):
        masks = MaskStore((BASE_DIR / config["mask_root"]).resolve())
        model = model_factory((BASE_DIR / config["model_path"]).resolve())
        validate_model_classes(model, config)
        detector = TruckDetector(model, config["inference"])
        app.state.masks = masks
        app.state.detector = detector
        app.state.service = DetectionService(detector, masks, policy)
        yield

    app = FastAPI(title="Truck Detection System", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=BASE_DIR / "web"), name="static")

    # Derive asset URLs from content, so developers cannot forget a version bump.
    web_dir = BASE_DIR / "web"
    asset_version = hashlib.sha256(
        (web_dir / "app.js").read_bytes() + (web_dir / "style.css").read_bytes()
    ).hexdigest()[:16]
    index_html = (web_dir / "index.html").read_text(encoding="utf-8").replace(
        "__ASSET_VERSION__", asset_version
    )

    @app.middleware("http")
    async def prevent_stale_web_assets(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/", include_in_schema=False)
    def index():
        return HTMLResponse(index_html)

    @app.get("/cameras")
    def cameras(request: Request):
        return {"cameras": request.app.state.masks.cameras()}

    async def process_request(request, image, use_truck_region, ic, lane, *, classify):
        try:
            # Camera values are intentionally ignored while the feature is off,
            # including malformed values sent by older/custom clients.
            if use_truck_region:
                try:
                    ic, lane = int(ic), int(lane)
                except (ValueError, TypeError):
                    raise HTTPException(422, "IC and Lane are required integers when use_truck_region=true")
            else:
                ic = lane = None
            limit = int(config["server"]["max_upload_mb"] * 1024 * 1024)
            data = await image.read(limit + 1)
            if len(data) > limit:
                raise HTTPException(413, "Image exceeds upload size limit.")
            if not data:
                raise HTTPException(400, "Empty image.")

            def process():
                try:
                    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                except cv2.error:
                    decoded = None
                if decoded is None:
                    raise HTTPException(400, "Invalid or unsupported image.")
                if decoded.shape[0] * decoded.shape[1] > config["server"]["max_image_pixels"]:
                    raise HTTPException(413, "Image exceeds pixel limit.")
                service = request.app.state.service
                try:
                    if classify:
                        result = service.classify(decoded, use_truck_region, ic, lane)
                    else:
                        result = service.detect(decoded, use_truck_region, ic, lane)
                except CameraNotFoundError as exc:
                    raise HTTPException(404, str(exc)) from exc
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
                return {"ic": ic, "lane": lane, **result}
            return await run_in_threadpool(process)
        finally:
            await image.close()

    # String form fields allow ignoring IC/Lane entirely when disabled.
    camera_schema = {"anyOf": [{"type": "integer"}, {"type": "null"}],
                     "description": "Required only when use_truck_region=true; otherwise ignored"}

    @app.post("/detect")
    async def detect(request: Request, image: UploadFile = File(...),
                     use_truck_region: bool = Form(False),
                     ic: str | None = Form(None, json_schema_extra=camera_schema),
                     lane: str | None = Form(None, json_schema_extra=camera_schema)):
        return await process_request(request, image, use_truck_region, ic, lane, classify=False)

    @app.post("/is_non_overload", response_model=NonOverloadResponse)
    async def is_non_overload(request: Request, image: UploadFile = File(...),
                              use_truck_region: bool = Form(False),
                              ic: str | None = Form(None, json_schema_extra=camera_schema),
                              lane: str | None = Form(None, json_schema_extra=camera_schema)):
        """Detection details plus is_non_overload; false means unclassified, not confirmed overload."""
        return await process_request(request, image, use_truck_region, ic, lane, classify=True)

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    config = load_config()
    uvicorn.run(app, host=config["server"]["host"], port=config["server"]["port"])
