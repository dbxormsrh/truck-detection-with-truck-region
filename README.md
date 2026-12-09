# 화물차 탐지 서비스

톨게이트 CCTV 이미지에서 화물차를 탐지하고 비과적 차량 여부를 판단하는 YOLO 기반 서비스입니다. 웹 화면과 REST API를 통해 탐지 결과와 비과적 판단 결과를 함께 확인할 수 있습니다.

화물차 영역(Truck Region) 마스크 없이도 원본 이미지 탐지를 사용할 수 있습니다. 배경 제거와 선택적 재탐지는 필요할 때 활성화하는 기능입니다.

## 폴더별 역할

| 폴더 | 역할 | 상세 문서 |
| --- | --- | --- |
| `truck_detection_service/` | 핵심 서비스: 화물차 탐지, 비과적 판단, REST API, 웹 화면 및 테스트 | [서비스 README](truck_detection_service/README.md) |
| `truck_region_generator/` | 선택적 재탐지에 사용하는 카메라별 영역 마스크 생성 보조 도구 | [영역 생성기 README](truck_region_generator/README.md) |
| `examples/` | 이전 버전 웹 화면의 참고 스크린샷 | — |

API 명세, 판단 정책, 내부 모듈 구조, 테스트 및 문제 해결 방법은 서비스 README에서 설명합니다. 영역 마스크를 먼저 생성하지 않아도 탐지 서비스를 실행할 수 있습니다.

## 시작하기

### 준비사항

- Python 3.10 이상
- 서비스의 클래스 정의와 호환되는 YOLO 모델 가중치 및 테스트 이미지. 학습된 가중치와 원본 CCTV 데이터셋은 저장소에 포함되어 있지 않습니다.
- GPU 추론을 사용할 경우 PyTorch/CUDA 실행 환경

### 설치

```bash
git clone https://github.com/dbxormsrh/truck-detection-with-truck-region.git
cd truck-detection-with-truck-region/truck_detection_service
```

기존 YOLO 실행 환경을 사용하거나 새 가상환경을 생성하고 활성화합니다.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
```

활성화한 환경에 서비스 실행에 필요한 패키지를 설치합니다.

```bash
python -m pip install -r requirements.txt
```

## 빠른 실행

### 1. 설정 파일 준비

`truck_detection_service/` 폴더에서 **기존 `config.local.json`이 없는 경우에만** 기본 설정을 복사합니다.

```bash
# Linux/macOS
cp config.json config.local.json
# Windows PowerShell: Copy-Item config.json config.local.json
```

`config.local.json`에서 실행 환경에 맞게 다음 항목을 수정합니다.

| 설정 | 입력 내용 |
| --- | --- |
| `model_path` | 사용할 YOLO 가중치 경로. 절대 경로를 사용하면 편리합니다. |
| `inference.device` | GPU 번호(예: `"0"`) 또는 CPU 추론용 `"cpu"` |
| `server.host` | 서버 자체에서만 접속할 경우 `"127.0.0.1"`. 외부 PC에서 접속하려면 해당 네트워크에서 접근 가능한 주소로 바인딩합니다. |
| `server.port` | 기본값 `8000`. 이미 사용 중이면 다른 포트를 지정합니다. |

`model_classes`, `non_overload` 등 나머지 기본 설정은 유지합니다. 모델의 클래스 이름은 설정의 클래스 매핑과 일치해야 합니다. `config.local.json`은 기본 설정에 병합되는 것이 아니라 **설정 파일 전체를 대체**합니다. 자세한 내용은 [서비스 설정 안내](truck_detection_service/README.md)를 참고하세요.

### 2. 서버 실행

```bash
python main.py
```

- 웹 화면: **http://127.0.0.1:8000/**
- Swagger API 문서: **http://127.0.0.1:8000/docs**

위 주소는 서버와 같은 컴퓨터의 브라우저에서 접속할 때 사용합니다. 원격 서버는 접속 가능한 서버 주소와 설정한 포트를 사용하세요. 설정 변경이나 코드 업데이트 후에는 서버를 재시작합니다.

### 3. 탐지 및 비과적 판단 확인

웹 화면에서 **Use Truck Region**을 끈 상태로 이미지를 선택하고 **탐지 및 비과적 판단** 버튼을 누릅니다. 탐지 이미지, 객체의 경계 상자와 비과적 판단 결과가 함께 표시됩니다. 이 모드에서는 IC·Lane을 선택할 필요가 없습니다.

API에 이미지를 직접 전송할 수도 있습니다.

```bash
# 객체 탐지만 수행
curl http://127.0.0.1:8000/detect -F "image=@/path/to/sample.jpg"

# 탐지 상세 결과와 비과적 판단을 함께 반환
curl http://127.0.0.1:8000/is_non_overload -F "image=@/path/to/sample.jpg"
```

Windows PowerShell에서는 위 예시의 `curl` 대신 `curl.exe`를 사용합니다. `/is_non_overload`는 내부에서 탐지를 수행하고 탐지 상세 결과와 `is_non_overload` 값을 함께 반환합니다. `false`는 비과적으로 분류할 수 없다는 뜻이며, 과적으로 확정되었다는 의미는 아닙니다.

선택적 재탐지가 필요하면 해당 카메라에 맞는 마스크를 설정하고 **Use Truck Region**을 켭니다. 세부 설정, API 옵션, 테스트, 업데이트 및 브라우저 캐시 문제 해결은 [서비스 README](truck_detection_service/README.md)를 참고하세요.
