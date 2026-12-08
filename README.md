# Truck Region-Based Detection

A research demonstration of truck detection and selective re-detection in tollgate CCTV images using entropy-based and lane-based Truck Region determination.

This project implements a method developed as part of a master's thesis on truck detection in fixed-camera tollgate environments. It consists of an offline Truck Region generator and a web-based detection service.

## Overview

Truck detection in tollgate CCTV images can fail even when a truck is present. Background structures and other visual features may interfere with object detection. To provide an additional detection opportunity, this project determines a camera-specific **Truck Region** and removes the background only when the initial detection fails.

Rather than replacing the original detection process with background removal, the proposed pipeline preserves successful baseline detections and selectively performs re-detection on images with no initial detection.

## Method

### 1. Truck Region Determination

A Truck Region is generated offline for each IC-Lane (tollgate and lane combination) using daytime and nighttime images captured from the same fixed camera.

- **Entropy-Based Truck Region:** Calculate grid-wise Shannon entropy, accumulate pairwise entropy differences, and select grids according to their selection frequency.
- **Lane-Based Truck Region:** Estimate lane boundaries using lane candidate pixels and convolution filters, then determine the potential truck region based on lane geometry and truck dimensions.
- **Truck Region:** Refine and expand the entropy-based region within the range permitted by the lane-based region.

```mermaid
flowchart TD
    A[Fixed-camera CCTV image dataset] --> B[Entropy-Based Truck Region]
    A --> C[Lane-Based Truck Region]
    B --> D[Region refinement and constrained expansion]
    C --> D
    D --> E[Truck Region Mask]
```

The final region is saved as a Boolean mask (`truck_region.npy`) at the original image resolution and reused by the detection service.

### 2. Truck Detection and Selective Re-Detection

The detection service receives an image and an optional `use_truck_region` flag (default `false`). IC and Lane are required only when that flag is enabled. The same YOLO model is used for the initial detection and, when required, re-detection.

```mermaid
flowchart TD
    A[Input CCTV image] --> B[Baseline detection]
    B --> C{Detection successful?}
    C -->|Yes| G[Return final detection result]
    C -->|No| H{Truck Region enabled?}
    H -->|No| G
    H -->|Yes| D[Apply IC-Lane Truck Region mask]
    D --> E[Background removal]
    E --> F[Re-detection using the same model]
    F --> G
```

The mask preserves pixels inside the Truck Region and sets pixels outside it to zero. The original image dimensions are retained so that detection coordinates remain aligned with the input image.

## Web Demonstration

A browser-based interface communicates with a FastAPI server through a REST API. Users upload a CCTV image and request detection and non-overload classification.

The current UI makes IC/Lane selection optional: enable **Use Truck Region** to use a mask, or leave it off for original-image detection. **탐지 및 비과적 판단** calls `/is_non_overload` once and displays both detection details and the non-overload decision. The screenshots below show an earlier UI version.

### Image Input

![Web interface for image upload and IC-Lane selection](examples/1.png)

### Detection Result

![Baseline detection result with truck and cargo bounding boxes](examples/2.png)

The example above shows a successful baseline detection. Since objects were detected during the first inference, re-detection was not required.

When Truck Region is enabled and baseline detection fails, the interface additionally displays the background-removed Truck Region image and the re-detection result, whether or not the second inference succeeds. Detection status, bounding boxes and measured inference times are provided for comparison.

The default policy returns `is_non_overload: true` only when a non-van vehicle (class 1, 2, 4 or 5) is detected and neither cargo (0) nor a van (3) is detected. `false` means the vehicle cannot be classified as non-overload; it does not confirm overload. The policy uses the final detection result and is selected by server configuration, not by the request.

The screenshots are illustrative examples of the running service; they do not establish an aggregate detection rate or a performance improvement.

## Project Structure

```text
.
├── truck_region_generator/
│   ├── main.py
│   ├── entropy_based_truck_region.py
│   ├── truck_region.py
│   ├── config.json
│   ├── requirements.txt
│   └── utils/
├── truck_detection_service/
│   ├── main.py
│   ├── detector.py
│   ├── core/                  # Shared detector, service and policy strategies
│   ├── config.json
│   ├── requirements.txt
│   ├── requirements-test.txt  # Mock tests without PyTorch/Ultralytics
│   ├── web/
│   └── tests/
├── examples/
│   ├── 1.png
│   └── 2.png
└── README.md
```

| Component | Description |
| --- | --- |
| [Truck Region Generator](truck_region_generator/README.md) | Offline generation of IC-Lane-specific Truck Region masks |
| [Truck Detection Service](truck_detection_service/README.md) | YOLO inference, conditional re-detection, REST API and browser interface |

## Getting Started

### Prerequisites

- Python 3.10 or later, with versions compatible with the installed dependencies
- Authorized CCTV images from fixed tollgate cameras
- Compatible YOLO model weights
- A configured PyTorch/CUDA environment if GPU inference is required

### Step 1. Generate Truck Regions (optional)

Skip this step for original-image detection without Truck Region masks.

From the repository root:

```bash
cd truck_region_generator
python -m pip install -r requirements.txt
```

Create a local `dataset.csv` with one row per IC-Lane. Use absolute paths to the directories containing daytime and nighttime images, respectively.

```csv
ic,lane,day_img_paths,night_img_paths
1,1,/path/to/day/images,/path/to/night/images
```

Each pair of directories must contain images from the same fixed camera at the same resolution. Adjust `config.json` if necessary, then run:

```bash
python main.py
```

Generated masks are stored under `results/<run_id>/IC<ic>_Lane<lane>/truck_region.npy`.

### Step 2. Configure and Run the Detection Service

From the repository root:

```bash
cd truck_detection_service
python -m pip install -r requirements.txt
```

Copy `config.json` to `config.local.json` and update the local configuration:

| Parameter | Description |
| --- | --- |
| `model_path` | Path to the YOLO model weights |
| `mask_root` | Path to a specific Truck Region generator run directory |
| `inference.device` | CUDA device index (e.g. `"0"`) or `"cpu"` |
| `inference.conf` | Detection confidence threshold |
| `inference.iou` | IoU threshold |
| `inference.imgsz` | Model input image size |

Keep all other configuration fields, including `model_classes` and `non_overload`. An existing `config.local.json` replaces the entire default configuration rather than merging with it, so older local files need these new fields. The server loads the model and validates its class names at startup; masks are loaded and validated only when requested. Missing masks do not prevent original-image detection.

```bash
python main.py
```

Open **http://127.0.0.1:8000** in a browser. Select an image and click **탐지 및 비과적 판단**. To enable selective re-detection, check **Use Truck Region** and select the matching IC-Lane.

When using a mask, the input image must match its camera view and resolution. Any returned detection counts as baseline success. Keep `inference.classes` as `null`, or include every class needed by the configured policy; the default policy requires classes 0–5. Excluding cargo or van detections would invalidate the decision and is rejected at startup.

## REST API

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/` | Web demonstration |
| GET | `/cameras` | Available IC-Lane combinations |
| POST | `/detect` | Detection and selective re-detection |
| POST | `/is_non_overload` | Full detection response plus `is_non_overload` Boolean |
| GET | `/docs` | Interactive Swagger API documentation |

Example request (replace the image path and IC-Lane with your own values):

```bash
curl -X POST http://127.0.0.1:8000/detect \
  -F "image=@sample.jpg" \
  -F "use_truck_region=true" \
  -F "ic=1" \
  -F "lane=1"
```

The JSON response includes baseline detections, re-detection status, the background-removed image when applicable, final detections and processing time. See the [service documentation](truck_detection_service/README.md) for the complete response schema and error handling.

For original-image detection and classification, no camera identifiers are needed:

```bash
curl http://127.0.0.1:8000/is_non_overload -F "image=@sample.jpg"
```

`/is_non_overload` includes detection, optional re-detection and classification in a single request. Its response is now an object containing all `/detect` fields plus `is_non_overload`, rather than a standalone Boolean. `/cameras` lists mask-backed IC-Lane choices; it does not connect to cameras or stream CCTV.

## Updates, Verification and Browser Cache

See the [service README](truck_detection_service/README.md) for branch/main update commands, server restart instructions, Mock tests and manual verification results. Merging a GitHub PR does not automatically update or restart a running server.

The service sends `Cache-Control: no-store` for HTML and static assets and derives asset URL versions from JS/CSS content. If a previous UI remains after an update, open the original address in Chrome, open DevTools, then right-click Reload and select **Empty Cache and Hard Reload** once. A temporary `?refresh=...` URL can diagnose old HTML caching, but need not be added on every visit.

The separate Test Server remains future work; the production server does not expose request-level policy selection.

## Technologies

| Area | Technologies |
| --- | --- |
| Image processing | OpenCV, NumPy |
| Dataset management | pandas |
| Object detection | Ultralytics YOLO, PyTorch |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript |

## Data Availability and Limitations

- Original CCTV datasets, trained model weights and local configuration files are not distributed with this repository. Sample generator outputs are included; generate or supply masks matching the actual deployment cameras when using Truck Region.
- Truck Regions are camera-specific and need to be regenerated if the camera viewpoint changes.
- Selective re-detection provides an additional opportunity for detection, but does not guarantee that missed trucks will be detected.
- The web application is intended for research demonstration in a local or restricted network, not unrestricted public deployment. Use appropriate authentication and HTTPS before any external deployment involving actual CCTV images.

