# Truck Detection Service

A YOLO-based service for detecting trucks in tollgate CCTV images and classifying non-overload vehicles. It provides a Web UI and REST API for viewing detection results and the classification together.

Original-image detection works without Truck Region masks. Background removal and selective re-detection are optional.

## Folder Roles

| Folder | Role | Documentation |
| --- | --- | --- |
| `truck_detection_service/` | Main application: truck detection, non-overload classification, REST API, Web UI and tests | [Service README](truck_detection_service/README.md) |
| `truck_region_generator/` | Optional utility for generating camera-specific masks used in selective re-detection | [Generator README](truck_region_generator/README.md) |
| `examples/` | Reference screenshots from an earlier version of the Web UI | — |

API schemas, classification policies, internal modules, testing and troubleshooting are documented in the service README. Mask generation is not a prerequisite for running the detection service.

## Getting Started

### Requirements

- Python 3.10 or later
- Compatible YOLO model weights and an image for testing; trained weights and original CCTV datasets are not included
- A PyTorch/CUDA environment if using GPU inference

### Installation

```bash
git clone https://github.com/dbxormsrh/truck-detection-with-truck-region.git
cd truck-detection-with-truck-region/truck_detection_service
```

Use your existing YOLO environment, or create and activate a virtual environment:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
```

Install the service dependencies in the active environment:

```bash
python -m pip install -r requirements.txt
```

## Quick Start

### 1. Configure

From `truck_detection_service/`, copy the default configuration **only if `config.local.json` does not already exist**:

```bash
# Linux/macOS
cp config.json config.local.json
# Windows PowerShell: Copy-Item config.json config.local.json
```

Edit `config.local.json` for your environment:

| Setting | What to set |
| --- | --- |
| `model_path` | Path to your YOLO weights; an absolute path is convenient |
| `inference.device` | GPU index such as `"0"`, or `"cpu"` for CPU inference |
| `server.host` | `"127.0.0.1"` for access from the server itself; a reachable bind address for remote access |
| `server.port` | Default `8000`; choose another port if it is already in use |

Keep `model_classes`, `non_overload` and the other default fields. The model's class names must match the configured mapping. `config.local.json` replaces the whole default configuration rather than merging with it. See the [service configuration guide](truck_detection_service/README.md) for details.

### 2. Start the Server

```bash
python main.py
```

- Web UI: **http://127.0.0.1:8000/**
- Swagger API documentation: **http://127.0.0.1:8000/docs**

These addresses are for a browser on the same machine as the server. For a remote server, use its accessible address and configured port. Restart the server after changing configuration or updating the code.

### 3. Try Detection and Classification

In the Web UI, leave **Use Truck Region** off, select an image and click **탐지 및 비과적 판단**. The page displays detection images, bounding boxes and the non-overload decision. IC/Lane selection is not needed in this mode.

You can also send an image directly to the API:

```bash
# Detection only
curl http://127.0.0.1:8000/detect -F "image=@/path/to/sample.jpg"

# Detection details plus non-overload classification
curl http://127.0.0.1:8000/is_non_overload -F "image=@/path/to/sample.jpg"
```

On Windows PowerShell, use `curl.exe` for these examples. `/is_non_overload` performs detection internally and returns the detection details together with `is_non_overload`. A `false` value means the image cannot be classified as non-overload; it does not confirm overload.

To try optional re-detection later, configure matching camera masks and enable **Use Truck Region**. See the [service README](truck_detection_service/README.md) for setup, API options, tests, updates and browser-cache troubleshooting.
