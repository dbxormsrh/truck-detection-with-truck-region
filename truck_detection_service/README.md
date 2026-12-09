# Truck Detection Production Service

톨게이트 CCTV 이미지의 객체 탐지와 비과적 차량 분류를 제공한다. 사전 생성된 Truck Region을 선택적으로 사용하며, 최초 탐지에서 **어떤 클래스든 객체가 하나 이상 검출되면 재탐지하지 않는다**. 마스크 생성이나 모델 학습은 수행하지 않는다.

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
├── requirements.txt        # 실제 운영 모델 포함
├── requirements-test.txt   # GPU/PyTorch/Ultralytics 없는 Mock 테스트
├── web/                    # index.html, app.js, style.css
└── tests/                  # 기존 회귀, 정책, 운영 API 테스트
```

Core는 FastAPI와 HTTP 예외에 의존하지 않는다. 모델 객체를 주입할 수 있고 정책은 전체 detection 목록(bbox/confidence 포함)을 받아 판단한다. 현재 운영 서버만 제공한다. 향후 `test_server.py`와 `config.test.json`을 별도 프로세스/포트(예: 8001)로 추가하고 동일 core를 재사용할 수 있다. 운영 서버에 `/test` API나 요청별 정책 선택 기능을 추가하지 않는다.

## 설치 및 실행

Python 3.10 이상을 사용한다. 서비스 디렉터리에서 실행한다.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

실행 전 아래 설정 안내에 따라 모델 경로와 실행 환경을 지정한다.

## 설정 파일 (Configuration)

### 설정 파일 선택과 적용

기본 설정은 `config.json`에서 관리한다. 환경별 설정은 이를 `config.local.json`으로 복사하여 작성한다. 기존 local 파일이 있다면 덮어쓰지 말고 필요한 항목을 수정한다.

| 항목 | 적용 방식 |
|---|---|
| `config.local.json`이 있는 경우 | 해당 파일 전체를 사용한다. `config.json`과 병합하지 않는다. |
| `config.local.json`이 없는 경우 | `config.json`을 사용한다. |
| 상대 경로 | `truck_detection_service/` 디렉터리를 기준으로 해석한다. |
| 설정 변경 | 서버를 재시작해야 적용된다. 정책과 추론 설정도 동일하다. |

local 파일에도 `model_classes`, `non_overload`를 포함한 전체 설정이 필요하다. 실제 모델 경로 등 환경별 값은 local 파일에 기록하고, 민감한 설정과 가중치를 커밋하지 않는다.

### 모델과 마스크 경로

| 설정 | 기본값 | 설명 |
|---|---|---|
| `model_path` | `../../best.pt` | 실제 YOLO 모델 가중치 경로. 파일이 없으면 서버가 시작되지 않는다. |
| `mask_root` | `../truck_region_generator/results/20261130_150747_388405` | 특정 마스크 생성 실행의 결과 디렉터리. 그 아래 `IC252_Lane3/truck_region.npy` 같은 구조로 저장한다. |

마스크 경로가 없거나 비어 있어도 기본 탐지 서버를 시작할 수 있다. 시작 시 파일 경로만 수집하고, Truck Region 활성화 요청 시 해당 마스크를 읽어 검증하고 캐시한다. 마스크를 추가하거나 변경하면 서버를 재시작한다.

마스크는 비어 있지 않은 2차원 Boolean NumPy 배열이어야 하며 원본 이미지 해상도와 일치해야 한다. 자동 크기 조정은 하지 않는다. 해상도가 같더라도 다른 카메라의 마스크를 사용하면 안 된다.

### 추론 설정 (`inference`)

| 설정 | 기본값 | 설명 |
|---|---|---|
| `device` | `"0"` | 사용할 GPU 번호. CPU로 실행하려면 `"cpu"`로 지정한다. |
| `conf` | `0.25` | 객체 탐지 신뢰도 임계값. 이 값에 따라 판단에 사용되는 탐지 결과도 달라진다. |
| `iou` | `0.7` | 중복 탐지 박스를 제거하는 NMS의 IoU 임계값. |
| `imgsz` | `640` | 모델 추론 입력 크기. |
| `max_det` | `300` | 이미지당 최대 탐지 객체 수. |
| `classes` | `null` | 탐지할 클래스 필터. `null`이면 전체 클래스를 사용한다. |

판단 정책에 필요한 클래스가 `classes`에서 빠지면 서버 시작을 중단한다. 현재 기본 정책에는 0–5 모두 필요하다. 예를 들어 `[1,2,3,4,5]`는 적재물(0)을 제외하므로 허용하지 않는다. 특별한 이유가 없다면 `null`을 유지한다.

### 서버 설정 (`server`)

| 설정 | 기본값 | 설명 |
|---|---|---|
| `host` | `"0.0.0.0"` | 서버가 요청을 받을 네트워크 주소. 서버 자체에서만 접속하려면 `"127.0.0.1"`로 지정한다. |
| `port` | `8000` | 웹 화면과 API의 접속 포트. |
| `max_upload_mb` | `15` | 업로드 파일 크기 제한. 코드에서는 값 × 1024 × 1024바이트로 계산한다. |
| `max_image_pixels` | `16000000` | 디코딩한 이미지의 가로 × 세로 픽셀 수 제한. |

### 클래스 매핑과 판단 정책

`model_classes`는 클래스 ID와 이름을 관리한다. 서버는 시작 시 모델을 한 번 로드하고 실제 `model.names`와 설정을 정확히 비교한다. 모델의 이름 정보는 dict 또는 순서 있는 이름 목록을 지원하며, 누락되거나 설정과 다르면 시작을 중단한다. 클래스 정의와 판단표는 다음 섹션에서 설명한다.

`non_overload`는 운영 서버에서 사용할 정책과 매개변수를 관리한다.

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

위 JSON은 전체 설정 중 판단 정책 부분만 발췌한 것이다.

| 설정 | 기본값 | 의미 |
|---|---|---|
| `production_policy` | `"class_based"` | 운영 서버가 사용할 등록된 정책 이름. 요청으로 변경할 수 없다. |
| `policies.class_based.required_any_class_ids` | `[1, 2, 4, 5]` | 이 클래스 중 하나 이상이 탐지되어야 비과적으로 분류할 수 있다. |
| `policies.class_based.excluded_class_ids` | `[0, 3]` | 이 클래스 중 하나라도 탐지되면 비과적으로 분류하지 않는다. |

현재 구현된 정책은 `class_based`다. 정책 매개변수를 변경하면 판단 결과가 달라지므로 아래 기본 판단표도 변경한 설정에 맞춰 해석해야 한다. 변경 후에는 서버를 재시작한다.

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

행은 탐지된 **차량 클래스**, 열은 **적재물 클래스(0)의 탐지 여부**다. 각 값은 응답의 `is_non_overload`를 의미한다. 사진의 실제 적재 상태가 아니라 모델의 최종 탐지 결과를 기준으로 판단한다.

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

개별 클래스 행은 다른 차량 클래스가 함께 탐지되지 않은 경우다. 여러 차량이 탐지되면 전체 결과를 함께 판단하며, **밴형 차량(3) 또는 적재물(0)이 하나라도 있으면 false**다. 적재물 클래스 `cargo`(0)는 차량 행이 아니라 표의 열 조건에 해당한다.

즉, 비밴형 차량(1·2·4·5)이 하나 이상 탐지되고 적재물(0)과 밴형 차량(3)이 모두 없을 때만 true다. **false는 과적으로 확정되었다는 의미가 아니다.** 재탐지한 경우 최종 재탐지 결과로 판단한다.

### 정책 확장

새 정책은 `NonOverloadPolicy`를 구현하고 `required_class_ids`(필터에서 반드시 보존할 클래스 집합), `evaluate(detections)`를 제공한다. `default_registry()`에 이름과 클래스를 등록한 뒤 config의 정책 이름과 매개변수를 설정한다. `PolicyRegistry.register/create/names`로 등록/생성/조회할 수 있다. 향후 confidence나 bbox 관계를 활용해도 detector와 API를 변경할 필요가 없다. 잘못된 클래스 ID, 중복/충돌 ID, 알 수 없는 정책, 누락된 정책 설정은 오류로 처리한다.

## API

| Method | 경로 | 결과 |
|---|---|---|
| POST | /detect | 기존 구조의 탐지 결과 JSON |
| POST | /is_non_overload | 탐지 결과 전체 + `is_non_overload` Boolean |
| GET | /cameras | `{"cameras":[{"ic":252,"lane":3}]}`; 마스크가 없으면 빈 목록 |
| GET | /docs | Swagger |
| GET | / | Web UI |

두 POST API는 동일한 `multipart/form-data`를 받는다.

`/cameras`는 `mask_root` 아래 마스크 파일이 있는 IC·Lane을 웹 선택 목록에 제공한다. 실제 카메라에 접속하거나 CCTV 영상을 수신하는 API가 아니다. `/is_non_overload`에는 탐지가 포함되어 있으므로 `/detect`를 먼저 호출할 필요가 없다. Swagger에서는 `/docs` → `/is_non_overload` → **Try it out** → 이미지 선택 → **Execute** 순서로 확인한다.

| 필드 | 타입 | 기본값 | 필수 조건 |
|---|---|---|---|
| image | File | 없음 | 항상 |
| use_truck_region | Boolean | false | 선택 |
| ic | Integer | null | Truck Region 활성화 시 |
| lane | Integer | null | Truck Region 활성화 시 |

OFF에서는 IC/Lane을 잘못된 문자열로 보내도 무시하며 마스크 조회/유효성 검증을 하지 않는다. ON에서는 IC/Lane과 해당 마스크를 검증하고 원본 탐지가 실패한 경우에만 배경을 0으로 제거해 한 번 재탐지한다. 최초 탐지가 성공하면 재탐지하지 않는다. 운영 정책은 서버 설정으로 고정되며 추가 `policy` 필드는 사용하지 않는다.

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

`/detect` 응답 필드는 유지한다.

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

`/is_non_overload`는 위 `/detect`의 모든 필드를 포함하고 최상위 `is_non_overload` Boolean을 추가한다. 예를 들어 `detected: true`, `is_non_overload: false`이면 객체는 탐지했지만 비과적으로 분류하지 못했다는 뜻이다. 탐지와 판단은 동일한 최종 탐지 결과를 사용하며 별도로 두 번 추론하지 않는다(Truck Region 재탐지는 기존 조건에 따라 수행).

응답 구조 예시(이미지 Base64 값은 생략 표기):

```json
{
  "ic": null,
  "lane": null,
  "baseline": {"detected": false, "detections": [], "inference_time_ms": 12.3},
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

각 detection은 `bbox`(원본 좌표 xyxy), `class_id`, `class_name`, `confidence`를 포함한다. 미리보기 인코딩 전 원본 픽셀로 추론하며 마스크 PNG는 무손실이다. 두 API 모두 웹 표시용 미리보기를 포함한다. 공통 core의 Boolean 전용 `DetectionService.is_non_overload()`는 이미지 인코딩을 생략하는 편의 함수로 유지한다. 추론 호출은 기존처럼 lock으로 직렬화한다. 측정 시간은 서버 wall time이며 GPU 커널 시간만을 뜻하지 않는다.

오류: 잘못된/빈 이미지 400, 알 수 없는 IC-Lane 404, 업로드/픽셀 제한 초과 413, 필수 입력 누락/잘못된 Boolean·카메라·마스크·해상도 422.

## Web UI

Truck Region 체크박스 기본값은 OFF다. OFF에서는 IC/Lane 선택이 비활성화되고 마스크가 없어도 탐지할 수 있다. ON에서는 카메라 선택을 활성화한다. 재탐지한 경우에만 배경 제거 및 재탐지 카드를 표시한다. 마스크 목록 조회가 실패해도 기본 탐지는 사용할 수 있다.

웹의 **탐지 및 비과적 판단** 버튼은 `/is_non_overload`에 한 번 요청하여 기존 이미지·박스·탐지 목록과 비과적 판단을 함께 표시한다. true는 **비과적 차량**, false는 **비과적으로 분류할 수 없음**으로 표시하며, false가 과적 확정이 아님을 설명한다. `/detect`는 기존 탐지 전용 API로 유지한다.

HTML과 `/static/` 응답에는 `Cache-Control: no-store`를 적용한다. 서버 초기화 시 JS/CSS 내용의 SHA-256으로 버전을 계산해 HTML의 정적 파일 URL에 넣으므로 파일 변경 후 재시작하면 주소도 자동 변경된다. HTML은 서버가 버전 자리를 치환하여 제공하므로 파일을 직접 열지 말고 서버의 `/` 주소로 접속한다.

이 설정은 이미 브라우저에 저장된 과거 HTML을 소급 삭제하지 않는다. 이전 버전에서 업데이트할 때는 서버를 재시작한 후 최초 1회 `http://서버주소:8000/?refresh=cache-fix-1`처럼 새로운 URL로 접속하거나 사이트 캐시를 삭제한다. 새 HTML과 JS/CSS를 받은 뒤에는 서버의 no-store 설정이 적용된다. 이전 코드의 HTML은 캐시 정책이 없었으므로 JS/CSS URL만 변경해도 브라우저가 옛 HTML을 계속 사용하면 변경된 주소에 요청하지 않을 수 있다.

Chrome에서 기존 주소의 화면만 오래된 상태라면 다음 절차로 한 번 갱신한다.

1. 쿼리 문자열을 붙이지 않은 기존 주소를 연다.
2. F12로 개발자 도구를 연다.
3. 새로고침 버튼을 우클릭하고 **캐시 비우기 및 강력 새로고침**을 선택한다.
4. 개발자 도구를 닫고 기존 주소로 다시 접속한다.

`?refresh=...`를 매번 붙일 필요는 없다. 시크릿 창이나 새 URL에서만 정상이라면 기존 주소의 캐시를 확인한다. 새 창에서도 이전 UI라면 실행 중인 서버의 폴더·포트·커밋을 확인한다.

## GPU 없는 자동화 테스트

별도 가상 환경에서 테스트 의존성만 설치한다. PyTorch, Ultralytics, CUDA, 실제 가중치가 필요하지 않다. 운영 requirements를 설치하지 않아도 된다.

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q tests
node --check web/app.js
node --test tests/test_web.cjs
```

Mock Model, 생성 이미지와 임시 마스크로 선택적 재탐지, 정확한 배경 제거 픽셀, 응답 호환성, 정책별 결과, 입력 검증, 설정 오류, 모델 이름 불일치, 정적 리소스를 검증한다. JS 테스트는 최소 DOM 모형으로 OFF/ON·마스크 부재·요청 전송·재탐지 카드 분기를 검증한다. 실제 브라우저 시각 검증이나 실제 YOLO 추론 검증을 대체하지 않는다.

### 검증 기록과 범위

- 비과적 상세 응답·웹 표시 변경 당시 Mock 기반 Python 테스트 81개와 UI 동작 테스트 4개가 통과했다.
- 캐시 보완 후 캐시·정책 단위 테스트 43개와 UI 동작 테스트 4개가 통과했다. 이 단계에서 전체 API 테스트를 재실행한 것은 아니다.
- 사용자가 원격 서버에서 웹 접속, 실제 모델의 화물차 탐지, 비과적 결과 표시 및 Swagger 응답을 수동 확인했다. 기존 주소의 화면 캐시는 Chrome의 캐시 비우기 및 강력 새로고침으로 해결됨을 확인했다.
- 수동 확인은 기능 동작 확인이며, 모든 조건 조합에 대한 실제 모델 검증이나 탐지 정확도·과적 판별 정확도·GPU 성능 측정 결과를 뜻하지 않는다. 이러한 정량 평가와 실제 데이터의 전체 회귀 검증은 별도 수행한다.

배포 후에는 Truck Region OFF/ON, 최초 미탐지 시 재탐지, 탐지 클래스와 판단값의 일치, true 결과 다음 false 결과를 요청할 때 화면 갱신을 확인한다. 클래스 0 또는 3을 포함하거나 미탐지일 때 false인지 확인하며, 사진의 육안 내용이 아니라 실제 탐지된 클래스와 비교한다.

모델 가중치, 실제 CCTV와 민감한 local 설정을 커밋하지 않는다. 서비스는 기존과 같이 사설 환경 운영을 전제로 한다.
