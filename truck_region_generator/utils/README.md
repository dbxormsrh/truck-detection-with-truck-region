# A–D 함수 모듈화

- `src/entropy.py`: A (Grid Entropy / Difference)
- `src/selection.py`: B (Quantile / Frequency)
- `src/region.py`: C (Truck Region / Morphology)
- `src/visualization.py`: D (Pixel Mask / Visualization)
- `1029_background_subtraction_modules.ipynb`: 기존 함수 정의 셀을 `from src... import ...`로 교체한 Notebook

## 적용

기존 Notebook과 **같은 폴더**에 있는 `src/` 디렉터리에 4개 `.py` 파일과 `__init__.py`를 추가하세요. 기존 프로젝트의 `src/ic_lane_with_ab.csv` 등의 파일을 지우지 마세요.

그 후 제공된 Notebook을 기존 Notebook과 같은 작업 디렉터리에서 실행할 수 있습니다. 함수의 계산 과정, 인자, 반환값은 기존 구현을 그대로 사용합니다.

Notebook이 사용하는 원본 이미지, CSV 및 `utils_*` 외부 함수들은 제공된 파일에 포함되지 않았으므로 사용자 환경에서 필요합니다. 이번에는 Config/Cache/Pipeline을 추가하지 않았습니다.

`.py`를 수정한 뒤 Notebook에서 다시 불러올 때는 커널을 재시작하거나 `%load_ext autoreload` + `%autoreload 2`를 사용할 수 있습니다.
