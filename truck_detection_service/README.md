# Truck Detection System

A local web demonstration of **Baseline + Truck Region** from the tollgate CCTV truck detection study.
The service uses a pre-generated Truck Region mask and performs background subtraction and re-detection only when the baseline returns no detection. The mask generator is a separate project and is not run by this service.

## Project structure

```text
truck_detection_service/
├── main.py             # FastAPI, REST endpoints and server entry point
├── detector.py         # MaskStore, baseline, background subtraction, re-detection
├── config.json         # Model, mask and inference settings
├── requirements.txt
├── web/
│   ├── index.html
│   ├── style.css
│   └── app.js
└── tests/
    └── test_service.py
```

## Setup and execution

1. Generate the IC-Lane masks using the existing `truck_region_generator` project.
2. Edit `config.json`, or copy it to `config.local.json` and edit the local copy (takes precedence and is ignored by Git). Set `model_path` to the actual YOLO `.pt` weights and `mask_root` to **one specific run directory**, not the parent `results/` directory. Relative paths are relative to this service's directory.

Example layout:

```text
truck_region_generator/results/20261130_150000_000000/
├── IC252_Lane1/truck_region.npy
├── IC252_Lane3/truck_region.npy
└── IC253_Lane2/truck_region.npy
```

Example settings (replace with actual paths):

```json
{
  "model_path": "/path/to/best.pt",
  "mask_root": "/path/to/truck_region_generator/results/20261130_150000_000000",
  "inference": {
    "device": "0",
    "conf": 0.25,
    "iou": 0.7,
    "imgsz": 640,
    "max_det": 300,
    "classes": null
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8000,
    "max_upload_mb": 15,
    "max_image_pixels": 16000000
  }
}
```

`device: "0"` selects the first CUDA device. Set `"cpu"` for a CPU test. Keep the existing Ultralytics/PyTorch CUDA environment if already configured for your weights. `classes: null` means all model classes are eligible, matching the original experiment's `len(boxes) > 0` detection criterion. If the existing model has cargo class 0 and truck classes 1–5, set `classes` to `[1,2,3,4,5]` to require truck boxes specifically. This changes the evaluation criterion relative to the original experiment. Check model class IDs before changing this setting.

3. From the service directory run:

```bash
python -m pip install -r requirements.txt
python main.py
```

4. Open http://127.0.0.1:8000 in a browser. Upload one original CCTV image, select its IC and Lane, and click **Detect Truck**. `/docs` provides Swagger UI. No separate web build, UI framework, or CLI arguments are needed.

The server loads one model and the masks at startup. Restart it after changing settings or masks. Masks must be nonempty 2D Boolean arrays at the original image resolution. They must correspond to the actual camera view; matching dimensions alone do not establish that the image comes from that camera.

## Web result

- Baseline success: Original Image and Baseline with bounding boxes; no retry.
- Baseline failure: Original Image, Baseline, Truck Region Image and Re-Detection. The final result reflects the second inference, even if it also fails.
- Final class, confidence and bounding boxes are shown with measured inference/processing times. Times are server wall-clock durations, including model prediction overhead, not pure GPU kernel time. Total processing time includes model access, masking and image encoding, not network/upload time.

## REST API

`GET /cameras`: available IC-Lane combinations loaded at startup. The browser uses these to populate the selectors.

`POST /detect`: `multipart/form-data` with `image` (file), `ic` (integer), `lane` (integer).

```bash
curl -X POST http://127.0.0.1:8000/detect \
  -F 'image=@/path/to/sample.jpg' -F 'ic=252' -F 'lane=3'
```

Response fields:

| Field | Meaning |
| --- | --- |
| `ic`, `lane` | Camera identifier |
| `baseline` | `{detected, detections, inference_time_ms}` |
| `redetection_attempted` | True only if a second inference was performed |
| `truck_region_image` | Base64 PNG of background-subtracted image, or null |
| `redetection` | Same format as baseline, or null |
| `detected`, `detections` | Final detection status and detections |
| `original_image` | Base64 JPEG normalized on the server for coordinate alignment |
| `image_width`, `image_height` | Original decoded pixel dimensions |
| `processing_time_ms` | Server detection-process wall time |

Each detection contains `bbox` (original pixel coordinates `[x1,y1,x2,y2]`), `class_id`, `class_name`, `confidence` (0–1). The web client overlays bounding boxes using SVG. The original preview is JPEG-encoded; model inference uses the decoded original pixels, not the preview. The masked PNG is lossless. No application-level files are written for uploaded images or predictions.

Unknown IC-Lane returns 404; invalid image returns 400; oversized upload/image returns 413; resolution mismatch returns 422. Masks are not resized automatically. Model prediction calls are serialized to prevent concurrent requests from mutating the shared Ultralytics predictor.

## Verification

```bash
python -m pip install pytest httpx
python -m pytest -q tests
```

The included tests use a simulated YOLO result object, generated images and temporary masks. They verify all three detection paths, exact masked pixels, the API response, camera lists, static resources and basic invalid-input responses. Actual YOLO weights and actual CCTV data are not included or tested.

## Deployment notes

This is a local/private-network demonstration, not a hardened public service. The default bind address is loopback. If running on a remote server, use SSH port forwarding (e.g. `ssh -L 8000:127.0.0.1:8000 user@server`) or set the host to `0.0.0.0` only in an appropriately restricted private network. Do not expose actual CCTV data, API endpoints or model artifacts publicly without authorization, access control and HTTPS. For internet deployment add request-body limits at the reverse proxy, rate limiting and authentication. Do not commit real weights, CCTV images, local configuration or generated results. The upload/pixel checks in the application are basic and do not replace reverse-proxy controls.
