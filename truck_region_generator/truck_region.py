"""Algorithm functions extracted unchanged from batch_mask_yolo_evaluation_expanded_fixed.py."""
import cv2
import numpy as np

def grid_coverage(region: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = region.shape
    gh, gw = shape
    if h < gh or w < gw:
        raise ValueError("영상이 Grid 수보다 작습니다.")
    ys = np.linspace(0, h, gh + 1, dtype=int)
    xs = np.linspace(0, w, gw + 1, dtype=int)
    coverage = np.empty(shape, np.float32)
    for r in range(gh):
        for c in range(gw):
            coverage[r, c] = region[ys[r]:ys[r+1], xs[c]:xs[c+1]].mean()
    return coverage


def make_extend_mask(simple, region, allowed, steps, min_coverage):
    coverage = grid_coverage(region, simple.shape)
    region_allowed = (coverage >= min_coverage) & allowed
    start = simple & region_allowed  # B 방식: Simple의 Grid에도 Truck Region 제약
    current = start.copy()
    kernel = np.ones((3, 3), np.uint8)  # 8 방향
    for _ in range(steps):
        candidate = cv2.dilate(current.astype(np.uint8), kernel, iterations=1).astype(bool)
        next_mask = candidate & region_allowed
        if np.array_equal(next_mask, current):
            break
        current = next_mask
    return current, coverage, region_allowed, simple & ~start, current & ~start


def to_pixel_mask(grid: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    gh, gw = grid.shape
    ys = np.linspace(0, h, gh + 1, dtype=int)
    xs = np.linspace(0, w, gw + 1, dtype=int)
    output = np.zeros((h, w), dtype=bool)
    for r in range(gh):
        for c in range(gw):
            if grid[r, c]:
                output[ys[r]:ys[r+1], xs[c]:xs[c+1]] = True
    return output
