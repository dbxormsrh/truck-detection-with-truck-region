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

`config.json`을 `config.local.json`으로 복사하여 실제 모델 경로와 서버 설정을 지정한다. **config.local.json이 있으면 파일 전체가 config.json 대신 사용된다(병합하지 않음).** 기존 local 파일에도 새 `model_classes`, `non_overload` 항목을 추가해야 한다. 상대 경로는 서비스 디렉터리 기준이다. 설정/정책 변경 후 서버를 재시작한다.

- `model_path`: 실제 YOLO 가중치. 저장소에는 포함하지 않는다.
- `mask_root`: 생성기의 특정 실행 디렉터리. 예: `.../results/20261130_150747_388405` 아래 `IC252_Lane3/truck_region.npy`.
- `inference`: 기존 conf/iou/imgsz/max_det/device/classes 설정을 유지한다. 기본 `device: "0"`은 운영 GPU 설정이다.
- `server`: host/port/max_upload_mb/max_image_pixels. 기존 기본값은 `0.0.0.0:8000`이다. 로컬 전용 실행은 host를 `127.0.0.1`로 설정한다.

실제 서버는 시작 시 모델을 한 번 로드하고 `model.names`를 설정과 정확히 비교한다(dict 또는 순서 있는 이름 목록 지원). 누락/불일치 시 시작을 중단한다. `inference.classes`는 기본 `null`(전체 클래스)로 유지한다. 선택한 정책에서 사용하는 클래스가 하나라도 필터에서 빠지면 시작을 중단한다. 현재 정책은 0–5 모두 필요하므로 `[1,2,3,4,5]`처럼 cargo를 제외하면 안 된다.

마스크 경로가 없거나 비어 있어도 서버를 시작할 수 있다. 시작 시 파일 경로만 수집하고, 활성화 요청 시 해당 마스크를 읽어 검증하고 캐시한다. 마스크 변경/추가 후 재시작한다. 마스크는 비어 있지 않은 2차원 Boolean NumPy 배열이어야 하며 원본 이미지 해상도와 일치해야 한다. 자동 크기 조정은 하지 않는다. 다른 카메라 이미지와 해상도가 같다는 사실만으로 올바른 마스크임을 보장하지 않는다.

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

다음을 모두 충족할 때만 비과적 `true`:

1. 비밴형 차량(1, 2, 4, 5)이 하나 이상 검출됨.
2. 적재물(0)이 없음.
3. 밴형 차량(3)이 없음.

비밴형만 있으면 true, 적재물 또는 밴형이 섞이거나 적재물만 있거나 미탐지이면 false다. **false는 과적으로 확정되었다는 의미가 아니다.** 재탐지한 경우 최종 재탐지 결과로 판단한다.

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

## 서버 코드 업데이트

아래는 Linux 서버 기준이며, 저장소 루트 또는 `truck_detection_service/` 안에서 Git 명령을 실행할 수 있다. 먼저 `git status`로 서버에서 수정한 파일이 있는지 확인하고 보존한다. 기존 `config.local.json`과 모델·마스크 경로를 덮어쓰지 않는다.

PR 병합 전 작업 브랜치를 테스트하는 경우:

```bash
git status
git switch feature/production-non-overload
git pull --ff-only origin feature/production-non-overload
```

GitHub PR을 `main`으로 병합한 뒤 서버도 `main`을 사용하려는 경우:

```bash
git status
git fetch origin
git switch main
git pull --ff-only origin main
git log -1 --oneline
```

GitHub의 Merge는 코드만 합치며 실행 중인 서버를 자동으로 갱신하지 않는다. 코드를 받은 다음 실행 중인 `python main.py`를 Ctrl+C로 종료하고, 기존 YOLO 가상환경에서 서비스 폴더의 `python main.py`를 다시 실행한다. 프로세스 관리자를 사용한다면 해당 서비스의 재시작 절차를 따른다. 설정이나 웹 파일 변경도 재시작 후 반영한다.

`untracked working tree files would be overwritten` 오류가 나오면 기존 테스트 파일을 삭제하거나 강제로 전환하지 말고, 별도 폴더에 해당 브랜치를 clone하여 기존 데이터를 보존한다. 새 폴더의 config를 기준으로 모델·마스크 경로를 설정한다.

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

## 이전 버전에서 변경된 점

- `/is_non_overload` HTTP 응답은 Boolean 단독에서 **탐지 결과 + is_non_overload 필드가 있는 객체**로 변경되었다. 기존 클라이언트는 응답 전체 대신 `response.is_non_overload`를 읽어야 한다. 웹은 새 응답 구조로 갱신했다.

- 기존 요청에 `use_truck_region=true`를 추가해야 이전 재탐지 동작을 유지한다. 생략하면 원본 탐지만 한다.
- IC/Lane은 선택값이며 비활성화 시 응답에는 null을 반환한다.
- 마스크 부재/손상은 기본 탐지 서버 시작을 막지 않는다. 손상 마스크는 해당 ON 요청에서 거부한다.
- 기존 `detector` import 및 `detect(image, mask)` 호출은 유지한다. 마스크를 생략하면 원본만 처리한다.
- local config 전체 우선 적용은 유지하며 새 클래스/정책 설정을 추가해야 한다.
- `/is_non_overload`와 정책 전략을 추가하고 운영/공통 코드를 분리했다.
- Test Server는 후속 작업이다.

모델 가중치, 실제 CCTV와 민감한 local 설정을 커밋하지 않는다. 서비스는 기존과 같이 사설 환경 운영을 전제로 한다.
