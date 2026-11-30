import numpy as np
import cv2

def make_allowed_grid_mask(
    truck_mask,
    grid_shape,
    border_grids=1,
    min_coverage=1.0
):
    """
    Truck Region에 포함되는 Grid Mask 생성.

    Parameters
    ----------
    truck_mask : np.ndarray
        Shape: (H, W), True = 화물차 추정 영역

    grid_shape : tuple[int, int]
        (grid_h, grid_w)

    border_grids : int
        이미지 외곽에서 제외할 Grid 개수

    min_coverage : float
        Grid 내부에서 Truck Region이 차지해야 하는 최소 비율
        1.0 = 완전히 포함된 Grid만 허용

    Returns
    -------
    allowed_grid : np.ndarray
        Shape: (grid_h, grid_w), dtype=bool
    """
    truck_mask = np.asarray(truck_mask, dtype=bool)

    if truck_mask.ndim != 2:
        raise ValueError("truck_mask must be 2D.")

    if len(grid_shape) != 2:
        raise ValueError("grid_shape must be (H, W).")

    gh, gw = map(int, grid_shape)

    if gh <= 0 or gw <= 0:
        raise ValueError("Invalid grid_shape.")

    if not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be in (0, 1].")

    if not isinstance(border_grids, (int, np.integer)) or border_grids < 0:
        raise ValueError("border_grids must be a nonnegative integer.")

    h, w = truck_mask.shape

    if gh > h or gw > w:
        raise ValueError("grid_shape exceeds image resolution.")

    y_edges = np.linspace(0, h, gh + 1, dtype=int)
    x_edges = np.linspace(0, w, gw + 1, dtype=int)

    allowed_grid = np.zeros((gh, gw), dtype=bool)

    for r in range(gh):
        for c in range(gw):
            region = truck_mask[
                y_edges[r]:y_edges[r + 1],
                x_edges[c]:x_edges[c + 1]
            ]

            coverage = region.mean()

            allowed_grid[r, c] = coverage >= min_coverage

    # 이미지 외곽 Grid 제외
    if border_grids > 0:
        allowed_grid[:border_grids, :] = False
        allowed_grid[-border_grids:, :] = False
        allowed_grid[:, :border_grids] = False
        allowed_grid[:, -border_grids:] = False

    return allowed_grid


def apply_region_filter(grid_mask, allowed_grid):
    """
    허용된 Grid 영역 내부만 유지.

    Parameters
    ----------
    grid_mask : np.ndarray
        Shape: (H, W), dtype=bool

    allowed_grid : np.ndarray
        Shape: (H, W), dtype=bool

    Returns
    -------
    filtered_mask : np.ndarray
        Shape: (H, W), dtype=bool
    """
    grid_mask = np.asarray(grid_mask, dtype=bool)
    allowed_grid = np.asarray(allowed_grid, dtype=bool)

    if grid_mask.shape != allowed_grid.shape:
        raise ValueError("Mask shapes must match.")

    return grid_mask & allowed_grid


def apply_morphology(
    grid_mask,
    allowed_grid,
    operation="closing",
    kernel_size=3,
    kernel_shape="square",
    iterations=1,
    preserve_original=None
):
    """
    Grid Mask에 Morphological 연산 적용.

    Parameters
    ----------
    grid_mask : np.ndarray
        Shape: (H, W)

    allowed_grid : np.ndarray
        Morphology 이후에도 유지할 수 있는 영역

    operation : str
        "opening", "closing", "dilation", "erosion", "none"

    kernel_size : int
        커널 한 변의 크기

    kernel_shape : str
        "square", "cross", "ellipse"

    iterations : int
        Morphological 연산 반복 횟수

    preserve_original : bool or None
        True : 기존 선택 Grid를 반드시 유지
        False: Morphology 결과만 사용
        None : Closing일 때 True, 나머지는 False

    Returns
    -------
    final_mask : np.ndarray
        최종 Grid Mask

    restored_mask : np.ndarray
        새롭게 추가된 Grid

    removed_mask : np.ndarray
        기존 선택에서 제거된 Grid
    """
    grid_mask = np.asarray(grid_mask, dtype=bool)
    allowed_grid = np.asarray(allowed_grid, dtype=bool)

    if grid_mask.ndim != 2 or grid_mask.shape != allowed_grid.shape:
        raise ValueError("Mask shapes must match and be 2D.")

    if not isinstance(kernel_size, (int, np.integer)) or kernel_size < 1:
        raise ValueError("kernel_size must be a positive integer.")

    if not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError("iterations must be a positive integer.")

    operation_types = {
        "opening": cv2.MORPH_OPEN,
        "closing": cv2.MORPH_CLOSE,
        "dilation": cv2.MORPH_DILATE,
        "erosion": cv2.MORPH_ERODE
    }

    kernel_types = {
        "square": cv2.MORPH_RECT,
        "cross": cv2.MORPH_CROSS,
        "ellipse": cv2.MORPH_ELLIPSE
    }

    if operation not in (*operation_types, "none"):
        raise ValueError("Invalid operation.")

    if kernel_shape not in kernel_types:
        raise ValueError("Invalid kernel_shape.")

    if preserve_original is None:
        preserve_original = operation == "closing"

    # 입력 단계부터 허용 영역 제한
    original_mask = grid_mask & allowed_grid

    if operation == "none":
        processed = original_mask.copy()

    else:
        kernel = cv2.getStructuringElement(
            kernel_types[kernel_shape],
            (kernel_size, kernel_size)
        )

        processed = cv2.morphologyEx(
            original_mask.astype(np.uint8),
            operation_types[operation],
            kernel,
            iterations=iterations,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0
        ).astype(bool)

    # 기존 Grid 유지 여부
    if preserve_original:
        processed |= original_mask

    # 최종 허용 영역 제한
    final_mask = processed & allowed_grid

    # 추가 및 제거된 Grid 구분
    restored_mask = final_mask & ~original_mask
    removed_mask = original_mask & ~final_mask

    return final_mask, restored_mask, removed_mask
