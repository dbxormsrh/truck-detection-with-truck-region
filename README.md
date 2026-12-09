# 화물차 탐지 서비스

톨게이트 CCTV 이미지에서 화물차를 탐지하고 비과적 차량 여부를 판단하는 YOLO 기반 서비스입니다. 웹 화면과 REST API를 통해 탐지 결과와 비과적 판단 결과를 함께 확인할 수 있습니다.

화물차 영역(Truck Region) 마스크 없이도 원본 이미지 탐지를 사용할 수 있습니다. 배경 제거와 선택적 재탐지는 필요할 때 활성화하는 기능입니다.

## 폴더별 역할

| 폴더 | 역할 | 상세 문서 |
| --- | --- | --- |
| `truck_detection_service/` | 핵심 서비스: 화물차 탐지, 비과적 판단, REST API, 웹 화면 및 테스트 | [서비스 README](truck_detection_service/README.md) |
| `truck_region_generator/` | 선택적 재탐지에 사용하는 카메라별 영역 마스크 생성 보조 도구 | [영역 생성기 README](truck_region_generator/README.md) |
| `examples/` | 웹 화면의 참고 스크린샷 | — |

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
| `model_path` | 사용할 YOLO 가중치 경로. |
| `inference.device` | GPU 번호(예: `"0"`) 또는 CPU 추론용 `"cpu"` |
| `server.host` | API 서버 접근 IP |
| `server.port` | API 서버 접근 PORT |

`model_classes`, `non_overload` 등 나머지 기본 설정은 유지합니다. 모델의 클래스 이름은 설정의 클래스 매핑과 일치해야 합니다. `config.local.json`은 기본 설정에 병합되는 것이 아니라 **설정 파일 전체를 대체**합니다. 자세한 내용은 [서비스 설정 안내](truck_detection_service/README.md)를 참고하세요.

### 2. 서버 실행

```bash
python main.py
```

- 웹 화면: **http://127.0.0.1:8000/**
- Swagger API 문서: **http://127.0.0.1:8000/docs**

