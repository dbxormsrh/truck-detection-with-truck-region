import numpy as np
import cv2

def make_lane_mask(h, w, left_a, left_b, right_a, right_b,
                   line_form="y=ax+b", y_start=0, y_end=None):
    """좌우 차선 사이 영역을 (h, w) 크기의 bool 마스크로 반환.
    평가할 세로 범위: y_start <= y < y_end
    """
    if y_end is None:
        y_end = h

    if not (0 <= y_start < y_end <= h):
        raise ValueError("평가 범위는 0 <= y_start < y_end <= h여야 합니다.")

    params = np.asarray([left_a, left_b, right_a, right_b], dtype=float)
    if not np.isfinite(params).all():
        raise ValueError("차선 계수에 NaN 또는 inf가 있습니다.")

    y = np.arange(h, dtype=float)[:, None]
    x = np.arange(w, dtype=float)[None, :]

    if line_form == "y=ax+b":
        if left_a == 0 or right_a == 0:
            raise ValueError("수평선(a=0)은 좌우 차선 경계로 사용할 수 없습니다.")
        left_x = (y - left_b) / left_a
        right_x = (y - right_b) / right_a
    elif line_form == "x=ay+b":
        left_x = left_a * y + left_b
        right_x = right_a * y + right_b
    else:
        raise ValueError("line_form은 'y=ax+b' 또는 'x=ay+b'여야 합니다.")

    # 좌우 차선이 교차하여 left_x > right_x인 행은 영역에서 제외합니다.
    mask = (x >= left_x) & (x <= right_x)
    mask &= (y >= y_start) & (y < y_end)

    return mask


def calculate_lane_iou(gt_mask, estimated_mask):
    if gt_mask.shape != estimated_mask.shape:
        raise ValueError("두 마스크의 크기가 다릅니다.")

    intersection = np.count_nonzero(gt_mask & estimated_mask)
    union = np.count_nonzero(gt_mask | estimated_mask)

    # 두 영역이 모두 비어 있으면 평가 불가능으로 처리합니다.
    return intersection / union if union > 0 else np.nan

def calculate_coverage(target_mask, covering_mask):
    """
    target_mask의 영역을 covering_mask가 얼마나 포함하는지 계산.

    반환값:
        0.0: 전혀 포함하지 않음
        1.0: 완전히 포함함
        np.nan: 대상 영역이 비어 있어 평가할 수 없음

    두 마스크는 동일한 이미지 좌표계와 (h, w) 크기를 사용해야 합니다.
    """
    target_mask = np.asarray(target_mask, dtype=bool)
    covering_mask = np.asarray(covering_mask, dtype=bool)

    if target_mask.ndim != 2 or covering_mask.ndim != 2:
        raise ValueError("마스크는 (h, w) 형태의 2차원 배열이어야 합니다.")

    if target_mask.shape != covering_mask.shape:
        raise ValueError("두 마스크의 크기가 다릅니다.")

    target_area = np.count_nonzero(target_mask)

    if target_area == 0:
        return np.nan

    intersection = np.count_nonzero(target_mask & covering_mask)
    return intersection / target_area

def make_truck_region_mask(
    h,
    w,
    estimated_lane_info,
    lane_width_m=3.5,
    truck_height_m=4.0,
):
    """OpenCV 좌표계(y = a*x + b)에서 first_line을 위로 이동."""
    if not np.isfinite([lane_width_m, truck_height_m]).all():
        raise ValueError("차로 폭과 화물차 높이는 유한한 값이어야 합니다.")
    if lane_width_m <= 0 or truck_height_m < 0:
        raise ValueError("차로 폭은 양수, 화물차 높이는 0 이상이어야 합니다.")

    left = estimated_lane_info["left_line"]
    right = estimated_lane_info["right_line"]
    first = estimated_lane_info["first_line"]

    for line in (left, right, first):
        if not np.isfinite([line["a"], line["b"]]).all():
            raise ValueError("차선 계수에 NaN 또는 inf가 있습니다.")
        if line["a"] == 0:
            raise ValueError("수평선은 차선 경계로 사용할 수 없습니다.")

    # 영상 최하단에서 차선 사이 너비
    bottom_y = h - 1
    left_x = (bottom_y - left["b"]) / left["a"]
    right_x = (bottom_y - right["b"]) / right["a"]
    bottom_lane_width = right_x - left_x

    if bottom_lane_width <= 0:
        raise ValueError("영상 최하단에서 좌우 차선 순서가 올바르지 않습니다.")

    expand_height = bottom_lane_width * truck_height_m / lane_width_m

    # 기존 차선 영역
    lane_mask = make_lane_mask(
        h, w,
        left["a"], left["b"],
        right["a"], right["b"],
        line_form="y=ax+b",
    )

    # first_line을 위로 이동: 원본 딕셔너리는 수정하지 않음
    expanded_first_line = {
        "a": first["a"],
        "b": first["b"] - expand_height,
    }

    y = np.arange(h, dtype=float)[:, None]
    x = np.arange(w, dtype=float)[None, :]

    original_y = first["a"] * x + first["b"]
    shifted_y = original_y - expand_height

    # 이동 전후 직선 사이 영역
    extension_mask = (
        (y >= shifted_y) & (y <= original_y)
        if expand_height > 0
        else np.zeros((h, w), dtype=bool)
    )

    truck_mask = lane_mask | extension_mask

    return truck_mask, {
        "bottom_lane_width": float(bottom_lane_width),
        "expand_height": float(expand_height),
        "expanded_first_line": expanded_first_line,
    }

def restore_background(img, truck_region_mask, restore_ratio):
    """
    화물차 영역에 가까운 배경부터 지정한 면적 비율만큼 복원.

    Returns:
        restored_img: 배경이 일부 복원된 이미지
        restored_mask: 복원된 배경까지 포함한 bool 마스크
    """
    if not np.isfinite(restore_ratio) or not 0 <= restore_ratio <= 1:
        raise ValueError("restore_ratio는 0~1 사이여야 합니다.")

    mask = np.asarray(truck_region_mask, dtype=bool)

    if mask.ndim != 2 or mask.shape != img.shape[:2]:
        raise ValueError("마스크 크기가 이미지의 (h, w)와 일치해야 합니다.")

    if not mask.any():
        raise ValueError("화물차 영역이 비어 있어 복원 기준을 정할 수 없습니다.")

    restored_mask = mask.copy()
    background_indices = np.flatnonzero(~mask)

    # 복원할 배경 픽셀 개수
    restore_count = int(round(len(background_indices) * restore_ratio))

    if restore_count == len(background_indices):
        restored_mask[:] = True

    elif restore_count > 0:
        # 각 배경 픽셀에서 화물차 영역까지의 거리
        distances = cv2.distanceTransform(
            (~mask).astype(np.uint8),
            cv2.DIST_L2,
            cv2.DIST_MASK_PRECISE,
        )

        background_distances = distances.ravel()[background_indices]

        # 가장 가까운 배경 픽셀부터 선택
        selected = np.argpartition(
            background_distances, restore_count - 1
        )[:restore_count]

        restored_mask.ravel()[background_indices[selected]] = True

    restored_img = img.copy()
    restored_img[~restored_mask] = 0

    return restored_img, restored_mask

def bbox_to_mask(lbl_path, img_width, img_height, gt_class_id=None):
    """
    YOLO 라벨 파일(class cx cy w h)을 읽어 bbox 마스크로 변환.
    좌표는 0~1로 정규화된 YOLO 형식을 사용.
    이미지마다 GT 객체는 정확히 1개라고 가정.

    Args:
        lbl_path: 라벨 파일 경로
        img_width: 이미지 너비
        img_height: 이미지 높이
        gt_class_id: 예상 클래스 ID. None이면 클래스 검사 생략.

    Returns:
        np.ndarray: (img_height, img_width) 형태의 bool 마스크
    """
    with open(lbl_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    if len(lines) != 1:
        raise ValueError(
            f"{lbl_path}: GT 객체가 정확히 1개여야 합니다. "
            f"현재 {len(lines)}개"
        )

    values = np.asarray(list(map(float, lines[0].split())))

    if values.shape != (5,) or not np.isfinite(values).all():
        raise ValueError(f"{lbl_path}: 유효한 YOLO Detection 형식이 아닙니다.")

    class_id, cx, cy, box_w, box_h = values

    if class_id < 0 or not float(class_id).is_integer():
        raise ValueError(f"{lbl_path}: 클래스 ID는 0 이상의 정수여야 합니다.")

    if gt_class_id is not None and int(class_id) != gt_class_id:
        raise ValueError(
            f"{lbl_path}: 예상 GT Class={gt_class_id}, "
            f"실제 Class={int(class_id)}"
        )

    if box_w <= 0 or box_h <= 0:
        raise ValueError(f"{lbl_path}: bbox의 너비와 높이는 양수여야 합니다.")

    # 정규화된 YOLO 좌표 → 픽셀 단위 xyxy
    x1 = np.clip((cx - box_w / 2) * img_width, 0, img_width)
    y1 = np.clip((cy - box_h / 2) * img_height, 0, img_height)
    x2 = np.clip((cx + box_w / 2) * img_width, 0, img_width)
    y2 = np.clip((cy + box_h / 2) * img_height, 0, img_height)

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"{lbl_path}: GT Bounding Box가 유효하지 않습니다.")

    # 픽셀 중심이 bbox 내부에 있는지 판단
    x = np.arange(img_width)[None, :] + 0.5
    y = np.arange(img_height)[:, None] + 0.5

    return (
        (x >= x1) & (x < x2)
        & (y >= y1) & (y < y2)
    )

def calculate_background_removal_ratio(truck_region_mask):
    """전체 이미지 중 화물차 영역 밖으로 제거되는 면적 비율."""
    mask = np.asarray(truck_region_mask, dtype=bool)

    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("비어 있지 않은 2차원 마스크여야 합니다.")

    return float(np.mean(~mask))

def blend_region(mask, color):
    overlay[mask] = (
        0.5 * overlay[mask]
        + 0.5 * np.asarray(color)
    ).astype(np.uint8)