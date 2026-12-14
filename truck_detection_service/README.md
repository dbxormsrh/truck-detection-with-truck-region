# Truck Detection Production Service

톨게이트 CCTV 이미지의 객체 탐지와 비과적 차량 분류를 제공한다. 사전 생성된 Truck Region을 선택적으로 사용하며, 최초 탐지에서 **어떤 클래스든 객체가 하나 이상 검출되면 재탐지하지 않는다**.

## 구조

```text
truck_detection_service/
├── core/
│   ├── __init__.py
│   ├── detector.py          # 모델 추론, 마스크 조회, 배경 제거, 선택적 재탐지
│   ├── service.py           # 공통 실행 흐름, 클래스/정책 설정 검증
│   └── policies/
│       ├── __init__.py      # 기본 정책 등록
│       ├── base.py          # NonOverloadPolicy 인터페이스
│       ├── registry.py      # PolicyRegistry
│       └── class_based.py   # ClassBasedPolicy
├── main.py                 # 운영용 FastAPI 초기화, HTTP 검증, API, Web UI
├── detector.py             # 기존 import 경로 호환 모듈
├── config.json
├── requirements.txt        # 서비스 실행 패키지
├── requirements-test.txt   # GPU/PyTorch/Ultralytics 없는 Mock 테스트
├── web/                    # index.html, app.js, style.css
└── tests/                  # 탐지, 판단 정책, API 테스트
```

## 시스템 아키텍처

### Class Diagram

애플리케이션을 구성하는 모듈 및 클래스의 구조와 관계를 나타낸다.
각 구성 요소의 경로는 `truck_detection_service/`를 기준으로 한다.

`main.py`는 별도의 Controller 클래스가 아닌 FastAPI 기반의 Controller 모듈이며, 나머지 구성 요소는 실제 구현된 클래스이다.

```mermaid
classDiagram
    direction TB

    class Controller["main.py : Controller"] {
        <<module>>
        +create_app()
        +detect()
        +is_non_overload()
        +process_request()
    }

    class DetectionService["core/service.py : DetectionService"] {
        +detector
        +masks
        +policy
        +detect(image, use_truck_region, ic, lane)
        +classify(image, use_truck_region, ic, lane)
        +is_non_overload(image, use_truck_region, ic, lane)
    }

    class TruckDetector["core/detector.py : TruckDetector"] {
        +model
        +inference
        +infer(image)
        +detect(image, truck_region)
    }

    class MaskStore["core/detector.py : MaskStore"] {
        +masks
        +paths
        +cameras()
        +get(ic, lane)
    }

    class NonOverloadPolicy["core/policies/base.py : NonOverloadPolicy"] {
        <<abstract>>
        +required_class_ids
        +evaluate(detections) bool
    }

    class ClassBasedPolicy["core/policies/class_based.py : ClassBasedPolicy"] {
        +required
        +excluded
        +evaluate(detections) bool
    }

    class PolicyRegistry["core/policies/registry.py : PolicyRegistry"] {
        -_policies
        +register(name, policy_type)
        +names()
        +create(name, config)
    }

    Controller ..> DetectionService
    Controller ..> TruckDetector : creates
    Controller ..> MaskStore : creates

    DetectionService --> TruckDetector
    DetectionService --> MaskStore
    DetectionService --> NonOverloadPolicy

    NonOverloadPolicy <|-- ClassBasedPolicy
    PolicyRegistry ..> NonOverloadPolicy : validates
    PolicyRegistry ..> ClassBasedPolicy : creates
```

| 구성 요소 | 역할 |
|---|---|
| Controller | HTTP 요청 수신, 입력 검증 및 응답 반환 |
| DetectionService | 객체 탐지 및 비과적 판단 처리 흐름 관리 |
| TruckDetector | YOLO 기반 객체 탐지 및 선택적 재탐지 |
| MaskStore | IC·Lane별 Truck Region 마스크 조회 및 관리 |
| NonOverloadPolicy | 비과적 판단 정책을 정의하는 추상 클래스 |
| ClassBasedPolicy | 탐지 클래스 기반 비과적 판단 |
| PolicyRegistry | 비과적 판단 정책 등록 및 객체 생성 |

객체 탐지 로직과 비과적 판단 정책을 분리하여, 판단 기준이 변경되더라도 객체 탐지 로직의 수정 없이 정책을 변경하거나 확장할 수 있도록 구성한다.

### Sequence Diagram

비과적 판단 API(`POST /is_non_overload`) 요청에 대한 정상 처리 흐름을 나타낸다.

```mermaid
sequenceDiagram
    autonumber

    actor Client
    participant C as main.py : Controller
    participant S as core/service.py : DetectionService
    participant MS as core/detector.py : MaskStore
    participant D as core/detector.py : TruckDetector
    participant M as YOLO Model
    participant P as core/policies/class_based.py : ClassBasedPolicy

    Client->>C: POST /is_non_overload
    C->>C: process_request()
    Note right of C: 입력 검증 및 이미지 디코딩

    C->>S: classify(image, use_truck_region, ic, lane)
    S->>S: detect(image, use_truck_region, ic, lane)

    opt use_truck_region == True
        S->>MS: get(ic, lane)
        MS-->>S: Truck Region Mask
        S->>S: 마스크 유효성 검증
    end

    S->>D: detect(image, truck_region)
    D->>D: infer(image)
    D->>M: predict(image)
    M-->>D: Baseline Results

    opt 탐지 객체 없음 AND Truck Region 존재
        D->>D: subtract_background(image, truck_region)
        D->>D: infer(masked_image)
        D->>M: predict(masked_image)
        M-->>D: Redetection Results
    end

    D-->>S: Final Detection Results

    S->>P: evaluate(detections)
    P->>P: 탐지 클래스 확인
    P->>P: 비과적 판단 정책 적용
    P-->>S: Boolean

    S-->>C: Detection Results + is_non_overload
    C-->>Client: JSON Response
```

1. Controller에서 API 요청을 수신하고 입력 데이터 검증 및 이미지 디코딩을 수행한다.
2. DetectionService에서 객체 탐지 및 비과적 판단 과정을 수행한다.
3. Truck Region 사용이 활성화된 경우 MaskStore에서 해당 IC·Lane의 마스크를 조회한다.
4. TruckDetector에서 원본 이미지에 대한 객체 탐지를 수행한다.
5. 최초 탐지에서 객체가 검출되지 않고 Truck Region이 존재하는 경우, 배경 제거 후 재탐지를 수행한다.
6. 최종 탐지 결과에 비과적 판단 정책을 적용한다.
7. 객체 탐지 상세 결과와 비과적 판단 결과를 JSON 형태로 반환한다.

PolicyRegistry는 서버 초기화 과정에서 정책 객체를 생성하므로 요청 처리 흐름에서는 제외하였다.
`subtract_background()`는 독립 함수이나 가독성을 위해 TruckDetector 내부 호출로 표현하였다.
서버 초기화 및 예외 처리 과정은 생략하였다.

## 설치 및 실행

Python 3.10 이상과 클래스 정의에 맞는 YOLO 가중치가 필요하다. 아래 명령은 `truck_detection_service/`에서 실행한다. 기존 YOLO 환경을 사용한다면 가상환경 생성은 생략할 수 있다.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

아래 설정 안내에 따라 `config.local.json`에 모델 경로와 실행 환경을 지정한 뒤 서버를 실행한다.

```bash
python main.py
```

웹 화면은 `http://127.0.0.1:8000/`, API 문서는 `http://127.0.0.1:8000/docs`에서 확인한다. 다른 PC에서 접속할 때는 서버 주소와 설정한 포트를 사용한다.

## 설정 파일

`config.json`을 복사해 `config.local.json`을 만들고 실행 환경에 맞게 수정한다. `config.local.json`이 있으면 그 파일 전체를 사용하며 기본 설정과 병합하지 않는다. 상대 경로는 서비스 디렉터리 기준이다. 설정 변경 후에는 서버를 재시작한다.

### 모델과 마스크 경로

| 설정 | 설명 |
|---|---|
| `model_path` | 사용할 YOLO 가중치 파일 경로. |
| `mask_root` | 카메라별 마스크가 있는 디렉터리. 하위 경로는 `IC<번호>_Lane<번호>/truck_region.npy` 형식이다. |

Truck Region을 사용하지 않으면 마스크는 필요하지 않다. 사용할 경우 해당 카메라와 해상도가 일치하는 2차원 Boolean NumPy 마스크를 준비한다. 마스크를 추가하거나 변경한 뒤에는 서버를 재시작한다.

### 추론 설정 (`inference`)

| 설정 | 기본값 | 설명 |
|---|---|---|
| `device` | `"0"` | 사용할 GPU 번호. CPU로 실행하려면 `"cpu"`로 지정한다. |
| `conf` | `0.25` | 객체 탐지 신뢰도 임계값. |
| `iou` | `0.7` | 중복 탐지 박스를 제거하는 NMS의 IoU 임계값. |
| `imgsz` | `640` | 모델 추론 입력 크기. |
| `max_det` | `300` | 이미지당 최대 탐지 객체 수. |
| `classes` | `null` | 탐지할 클래스 필터. `null`이면 전체 클래스를 사용한다. |

기본 판단 정책에는 클래스 0–5가 모두 필요하므로 `classes`는 `null`을 유지한다. 필요한 클래스를 제외하면 서버가 시작되지 않는다.

### 서버 설정 (`server`)

| 설정 | 기본값 | 설명 |
|---|---|---|
| `host` | `"0.0.0.0"` | 서버가 요청을 받을 네트워크 주소. 서버 자체에서만 접속하려면 `"127.0.0.1"`로 지정한다. |
| `port` | `8000` | 웹 화면과 API의 접속 포트. |
| `max_upload_mb` | `15` | 업로드 파일 크기 제한(MiB). |
| `max_image_pixels` | `16000000` | 디코딩한 이미지의 가로 × 세로 픽셀 수 제한. |

### 클래스 매핑과 판단 정책

`model_classes`의 ID와 이름은 실제 모델의 `model.names`와 일치해야 한다. 일치하지 않으면 서버가 시작되지 않는다.

판단 정책은 `non_overload`에서 지정한다. 현재 제공하는 정책은 `class_based`이며, API 요청에서 정책을 바꿀 수 없다. 아래는 정책 설정 부분이다.

```json
{
  "non_overload": {
    "production_policy": "class_based",
    "policies": {
      "class_based": {
        "required_any_class_ids": [1, 2, 4, 5],
        "excluded_class_ids": [0, 3]
      }
    }
  }
}
```

| 설정 | 기본값 | 의미 |
|---|---|---|
| `production_policy` | `"class_based"` | 운영 서버가 사용할 등록된 정책 이름. 요청으로 변경할 수 없다. |
| `policies.class_based.required_any_class_ids` | `[1, 2, 4, 5]` | 이 클래스 중 하나 이상이 탐지되어야 비과적으로 분류할 수 있다. |
| `policies.class_based.excluded_class_ids` | `[0, 3]` | 이 클래스 중 하나라도 탐지되면 비과적으로 분류하지 않는다. |

아래 판단표는 위 기본 설정을 기준으로 한다.

## 모델 클래스 및 판단 기준

`config.json`의 `model_classes`에 CVAT 순서로 정의한다.

| ID | 이름 |
|---:|---|
| 0 | cargo |
| 1 | cargo_type |
| 2 | dump_type |
| 3 | van_type |
| 4 | special purpose |
| 5 | special equipment |

### 기본 정책 판단표 (`class_based`)

모델의 최종 탐지 결과에 따라 `is_non_overload`를 반환한다. 재탐지했다면 재탐지 결과를 사용한다.

| 탐지된 차량 클래스 | 적재물 미탐지 (Class 0 없음) | 적재물 탐지 (Class 0 있음) |
|---|:---:|:---:|
| `cargo_type` (1) | **true** | false |
| `dump_type` (2) | **true** | false |
| `van_type` (3) | false | false |
| `special purpose` (4) | **true** | false |
| `special equipment` (5) | **true** | false |
| 비밴형 클래스(1·2·4·5) 여러 개 동시 탐지 | **true** | false |
| 밴형(3)과 비밴형(1·2·4·5) 동시 탐지 | false | false |
| 차량 클래스 미탐지 | false (객체 미탐지) | false (적재물만 탐지) |

개별 클래스 행은 해당 차량 클래스만 탐지된 경우다. 여러 차량이 있으면 전체 결과를 함께 판단하며, 밴형(3)이나 적재물(0)이 하나라도 탐지되면 false다. **false는 비과적으로 분류할 수 없다는 뜻이며, 과적 확정을 의미하지 않는다.**

## API

| Method | 경로 | 결과 |
|---|---|---|
| POST | /detect | 탐지 결과 JSON |
| POST | /is_non_overload | 탐지 결과 전체 + `is_non_overload` Boolean |
| GET | /cameras | `{"cameras":[{"ic":252,"lane":3}]}`; 마스크가 없으면 빈 목록 |
| GET | /docs | Swagger |
| GET | / | Web UI |

두 POST API는 동일한 `multipart/form-data`를 받는다.

`/cameras`는 마스크가 있는 IC·Lane 목록을 반환한다. `/is_non_overload`는 탐지와 판단을 함께 수행하므로 `/detect`를 먼저 호출할 필요가 없다.

| 필드 | 타입 | 기본값 | 필수 조건 |
|---|---|---|---|
| image | File | 없음 | 항상 |
| use_truck_region | Boolean | false | 선택 |
| ic | Integer | null | Truck Region 활성화 시 |
| lane | Integer | null | Truck Region 활성화 시 |

`use_truck_region=false`이면 IC·Lane을 무시하고 원본만 탐지한다. `true`이면 해당 마스크를 사용하며, 최초 탐지에서 객체가 없을 때만 배경을 제거해 한 번 재탐지한다.

```bash
# 기본: 원본만 탐지
curl http://127.0.0.1:8000/detect -F 'image=@sample.jpg'

# 선택적 배경 제거 재탐지
curl http://127.0.0.1:8000/detect -F 'image=@sample.jpg' -F 'use_truck_region=true' -F 'ic=252' -F 'lane=3'

# 탐지 상세 결과와 is_non_overload 판단값을 함께 반환
curl http://127.0.0.1:8000/is_non_overload -F 'image=@sample.jpg'

# 동일한 Truck Region 옵션 사용 가능
curl http://127.0.0.1:8000/is_non_overload -F 'image=@sample.jpg' -F 'use_truck_region=true' -F 'ic=252' -F 'lane=3'
```

### 응답 필드

| 필드 | 의미 |
|---|---|
| ic, lane | ON일 때 카메라 ID, OFF일 때 null |
| baseline | detected, detections, inference_time_ms |
| redetection_attempted | 실제 재탐지 여부 |
| truck_region_image | 배경 제거 PNG Base64, 재탐지하지 않으면 null |
| redetection | baseline과 동일한 구조, 재탐지하지 않으면 null |
| detected, detections | 최종 탐지 결과 |
| original_image | 원본 미리보기 JPEG Base64 |
| image_width, image_height | 디코딩한 원본 크기 |
| processing_time_ms | 탐지 처리 시간 |

`/is_non_overload`는 위 필드에 `is_non_overload` Boolean을 추가한다. `detected`는 객체 탐지 여부, `is_non_overload`는 비과적 판단 결과다.

응답 구조 예시(이미지 Base64 값은 생략 표기):

```json
{
  "ic": null,
  "lane": null,
  "baseline": {
    "detected": false,
    "detections": [],
    "inference_time_ms": 12.3
  },
  "redetection_attempted": false,
  "truck_region_image": null,
  "redetection": null,
  "detected": false,
  "detections": [],
  "original_image": "<JPEG Base64>",
  "image_width": 1920,
  "image_height": 1080,
  "processing_time_ms": 15.2,
  "is_non_overload": false
}
```

각 detection에는 `bbox`(원본 이미지의 xyxy 좌표), `class_id`, `class_name`, `confidence`가 들어간다. 미리보기는 Base64 이미지로 제공한다. 처리 시간은 서버에서 측정한 값이며 네트워크 전송 시간은 포함하지 않는다.

오류: 잘못된/빈 이미지 400, 알 수 없는 IC-Lane 404, 업로드/픽셀 제한 초과 413, 필수 입력 누락/잘못된 Boolean·카메라·마스크·해상도 422.

## 웹 화면

이미지를 선택하고 **탐지 및 비과적 판단**을 누르면 탐지 이미지, 객체 목록과 비과적 판단 결과가 표시된다.

- **Use Truck Region OFF(기본값):** IC·Lane 선택 없이 원본 이미지만 탐지한다.
- **Use Truck Region ON:** IC·Lane을 선택한다. 실제 재탐지가 수행된 경우에만 배경 제거 이미지와 재탐지 결과가 표시된다.

업데이트 후 이전 화면이 남아 있다면 브라우저 캐시를 비우고 강력 새로고침한다.

## 테스트

별도 가상환경에서 실행한다. 테스트는 미리 정한 탐지 결과를 사용하므로 실제 가중치나 GPU가 필요하지 않다. JavaScript 검사에는 Node.js가 필요하다.

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q tests
node --check web/app.js
node --test tests/test_web.cjs
```

탐지·재탐지 흐름, 판단 기준, API 입력·응답과 웹 동작을 검증한다. 실제 모델의 정확도와 GPU 성능은 별도 데이터로 확인해야 한다.
