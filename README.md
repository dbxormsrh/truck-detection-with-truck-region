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

The detection service receives an image and its IC-Lane identifier. The same YOLO model is used for the initial detection and, when required, re-detection.

```mermaid
flowchart TD
    A[Input CCTV image and IC-Lane] --> B[Baseline detection]
    B --> C{Detection successful?}
    C -->|Yes| G[Return final detection result]
    C -->|No| D[Apply IC-Lane Truck Region mask]
    D --> E[Background removal]
    E --> F[Re-detection using the same model]
    F --> G
```

The mask preserves pixels inside the Truck Region and sets pixels outside it to zero. The original image dimensions are retained so that detection coordinates remain aligned with the input image.

## Web Demonstration

A browser-based interface communicates with a FastAPI server through a REST API. Users upload a CCTV image, select the corresponding IC and lane, and request truck detection.

### Image Input

![Web interface for image upload and IC-Lane selection](examples/1.webp)

### Detection Result

![Baseline detection result with truck and cargo bounding boxes](examples/2.webp)

The example above shows a successful baseline detection. Since objects were detected during the first inference, re-detection was not required.

When baseline detection fails, the interface additionally displays the background-removed Truck Region image and the re-detection result, whether or not the second inference succeeds. Detection status, bounding boxes and measured inference times are provided for comparison.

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
│   ├── config.json
│   ├── requirements.txt
│   ├── web/
│   └── tests/
├── examples/
│   ├── 1.webp
│   └── 2.webp
├── .gitignore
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

### Step 1. Generate Truck Regions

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

Keep all other configuration fields unless a change is required. The server loads the model and masks at startup.

```bash
python main.py
```

Open **http://127.0.0.1:8000** in a browser. Select an image and its matching IC-Lane, then click **Detect Truck**.

The input image must match the camera view and resolution used to generate its mask. By default, any returned detection is considered successful; eligible object classes can be restricted using `inference.classes` according to the model's class IDs.

## REST API

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/` | Web demonstration |
| GET | `/cameras` | Available IC-Lane combinations |
| POST | `/detect` | Detection and selective re-detection |
| GET | `/docs` | Interactive Swagger API documentation |

Example request (replace the image path and IC-Lane with your own values):

```bash
curl -X POST http://127.0.0.1:8000/detect \
  -F "image=@sample.jpg" \
  -F "ic=1" \
  -F "lane=1"
```

The JSON response includes baseline detections, re-detection status, the background-removed image when applicable, final detections and processing time. See the [service documentation](truck_detection_service/README.md) for the complete response schema and error handling.

## Technologies

| Area | Technologies |
| --- | --- |
| Image processing | OpenCV, NumPy |
| Dataset management | pandas |
| Object detection | Ultralytics YOLO, PyTorch |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript |

## Data Availability and Limitations

- Original CCTV datasets, trained model weights, generated camera-specific masks and local configuration files are not distributed with this repository.
- Truck Regions are camera-specific and need to be regenerated if the camera viewpoint changes.
- Selective re-detection provides an additional opportunity for detection, but does not guarantee that missed trucks will be detected.
- The web application is intended for research demonstration in a local or restricted network, not unrestricted public deployment. Use appropriate authentication and HTTPS before any external deployment involving actual CCTV images.

