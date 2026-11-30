# Truck Region Generator

졸업논문 3장의 화물차 영역(Truck Region) 결정 과정을 IC-Lane별로 1회 실행하는 Python 프로그램. UI, YOLO 추론, argparse, 영상 샘플링은 포함하지 않는다.

## 실행

1. Python 3.10 이상 환경에서 `pip install -r requirements.txt` (기존 연구 환경에 해당 패키지가 설치되어 있다면 생략).
2. `dataset.csv`를 실제 폴더 절대 경로로 수정한다. 예시 행은 실제 데이터가 아니다.
3. 필요시 `config.json`을 수정한다.
4. `python main.py`를 실행한다.

CSV 한 행은 하나의 IC-Lane을 나타낸다. `day_img_paths`, `night_img_paths`는 각각 주간/야간 영상 폴더의 절대 경로이다. 폴더 바로 아래의 지원 이미지(.jpg, .jpeg, .png, .bmp, .tif, .tiff, .webp)를 모두 사용하며 하위 폴더는 탐색하지 않는다. 각 폴더에 최소 한 장, 전체 영상 최소 두 장이 필요하며 모든 영상은 동일한 해상도여야 한다. 영상 개수가 많으면 전체 영상 쌍의 메모리 사용량이 제곱에 비례해 증가한다.

## 처리 과정

- 3.1 Entropy-Based Truck Region: 그리드 엔트로피 계산 → 모든 영상 쌍의 변화량 계산 → 변화량/빈도 분위수 기반 그리드 선택 → 고립 그리드 제거 및 Closing.
- 3.2 Lane-Based Truck Region: `main.py`의 `select_lane_image()`에서 차선 추정용 영상을 선택(기본: 파일명 정렬 기준 첫 주간 영상) → 기존 `utils_get_lane.get_lane_info()` → `utils_evaluate_functions.make_truck_region_mask()`. 차선 계수는 이미 OpenCV 좌표계로 반환되므로 과거 CSV 변환을 추가 적용하지 않는다.
- 3.3 Truck Region: 차선 기반 화물차 영역과의 중첩률로 엔트로피 기반 그리드를 제한한 뒤 허용 범위 안에서 확장. 단순 합집합이 아니다.

`entropy_based_truck_region.py`와 `truck_region.py`의 핵심 함수는 `batch_mask_yolo_evaluation_expanded_fixed(1).py`에서 그대로 추출했다. 기존 `utils`는 보존하되 `utils_get_lane.py`의 내부 import를 패키지 상대 import로 변경했다. 기존 `draw_lane_estimation()`은 좌표 재변환 위험이 있어 사용하지 않는다.

## 설정

`config.json`의 엔트로피/최종 화물차 영역 파라미터는 기존 `experiment_config.json`의 실험값(Grid 8×8, 분위수 50–100, 외곽 1, Closing 3, 확장 1, 중첩률 0.5)을 사용한다. 차선 추정 Filter Size=51 및 각도 45–89°, 간격 1°는 논문 표 4-3 기준이며, 나머지 차선 추정 및 영역 파라미터는 utils 함수 기본값을 사용한다. CLAHE는 OpenCV 기본값(40.0, 8×8)을 명시했다. 실제 이전 차선 추정 실험의 CLAHE 설정은 확인되지 않았다.

## 결과

`results/<run_id>/IC252_Lane1/` 등 IC-Lane별 폴더가 생성된다. 실행 설정의 사본은 `results/<run_id>/config.json`에 저장한다.

| 파일 | 의미 |
|---|---|
| `truck_region.npy` | **최종 화물차 영역**, 원본 영상 해상도의 bool 배열(True=보존, False=배경) |
| `truck_region.png` | 최종 영역 확인용 흑백 영상 |
| `truck_region_grid.npy` | 최종 그리드 마스크(기존 extend) |
| `entropy_based_truck_region.npy` / `.png` | 엔트로피 기반 화물차 영역, 픽셀 단위 |
| `entropy_based_truck_region_grid.npy` | 엔트로피 기반 그리드 마스크(기존 simple) |
| `lane_based_truck_region.npy` / `.png` | 차선 기반 화물차 영역(기존 truck_only) |
| `raw_grid.npy`, `frequency.npy`, `truck_coverage.npy`, `truck_allowed.npy` | 기존 실험의 중간 그리드 결과 |
| `metadata.json` | 영상 목록, 해상도, 차선 추정용 영상, 차선 계수 및 영역 정보 |

기존 실험의 `*_truck_region.npy`는 차선 기반 영역이었으므로, 혼동을 피하기 위해 이번 프로그램은 위처럼 논문 용어 기반의 새 파일명을 사용한다. 이후 탐지 프로그램에서는 `truck_region.npy`를 불러오면 된다.

## 범위 및 검증

기본 입력 확인은 포함하지만 IC-Lane 실패 시 자동 복구/건너뛰기 같은 예외 처리 정책은 구현하지 않았다. 기존 차선 추정 함수가 실패하면 프로그램은 중단된다. 차선 추정용 영상 선택은 `select_lane_image()`만 변경하면 된다. 실제 CCTV 영상과 기존 차선 계수 CSV는 제공되지 않아 실제 연구 결과와의 일치 여부는 검증하지 않았다. 모의 영상으로 차선 추정, 전체 실행, 다중 IC-Lane 출력과 마스크 일관성을 검증했다.
