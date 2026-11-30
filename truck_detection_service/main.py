"""FastAPI REST service and same-origin web demo."""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from detector import MaskStore, TruckDetector

BASE_DIR = Path(__file__).resolve().parent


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
    config = config if config is not None else load_config()

    @asynccontextmanager
    async def lifespan(app):
        app.state.masks = MaskStore((BASE_DIR / config["mask_root"]).resolve())
        model = model_factory((BASE_DIR / config["model_path"]).resolve())
        app.state.detector = TruckDetector(model, config["inference"])
        yield

    app = FastAPI(title="Truck Detection System", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=BASE_DIR / "web"), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(BASE_DIR / "web" / "index.html")

    @app.get("/cameras")
    def cameras(request: Request):
        return {"cameras": request.app.state.masks.cameras()}

    @app.post("/detect")
    async def detect(request: Request, image: UploadFile = File(...), ic: int = Form(...), lane: int = Form(...)):
        try:
            mask = request.app.state.masks.get(ic, lane)
            if mask is None:
                raise HTTPException(404, "Truck Region not found for this IC-Lane.")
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
                if decoded.shape[:2] != mask.shape:
                    raise HTTPException(422, f"Image resolution {decoded.shape[1]}x{decoded.shape[0]} does not match Truck Region {mask.shape[1]}x{mask.shape[0]}.")
                result = request.app.state.detector.detect(decoded, mask)
                return {"ic": ic, "lane": lane, **result}
            return await run_in_threadpool(process)
        finally:
            await image.close()

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    config = load_config()
    uvicorn.run(app, host=config["server"]["host"], port=config["server"]["port"])
