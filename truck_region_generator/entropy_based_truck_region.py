"""Algorithm functions extracted unchanged from batch_mask_yolo_evaluation_expanded_fixed.py."""
import cv2
import numpy as np

def grid_entropy(image: np.ndarray, grid_size: int) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("uint8 BGR 영상이 필요합니다.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if h < grid_size or w < grid_size:
        raise ValueError("Grid 수보다 영상 해상도가 작습니다.")
    ys = np.linspace(0, h, grid_size + 1, dtype=int)
    xs = np.linspace(0, w, grid_size + 1, dtype=int)
    out = np.empty((grid_size, grid_size), dtype=np.float32)
    for r in range(grid_size):
        for c in range(grid_size):
            block = gray[ys[r]:ys[r+1], xs[c]:xs[c+1]].ravel()
            hist = np.bincount(block, minlength=256)
            prob = hist[hist > 0] / block.size
            out[r, c] = -(prob * np.log2(prob)).sum()
    return out


def pair_differences(entropy_maps: np.ndarray) -> np.ndarray:
    if entropy_maps.ndim != 3 or len(entropy_maps) < 2:
        raise ValueError("Entropy Map 최소 2개 필요")
    i, j = np.triu_indices(len(entropy_maps), k=1)
    return np.abs(entropy_maps[i] - entropy_maps[j])


def border_mask(shape: tuple[int, int], n: int) -> np.ndarray:
    if not (0 <= n < min(shape) / 2):
        raise ValueError("border_grids는 Grid 크기의 절반 미만이어야 합니다.")
    allowed = np.ones(shape, dtype=bool)
    if n:
        allowed[:n] = False
        allowed[-n:] = False
        allowed[:, :n] = False
        allowed[:, -n:] = False
    return allowed


def raw_mask_from_differences(diffs, diff_q, freq_q, border_grids):
    lo = np.percentile(diffs, diff_q[0], axis=(1, 2), keepdims=True)
    hi = np.percentile(diffs, diff_q[1], axis=(1, 2), keepdims=True)
    freq = ((diffs >= lo) & (diffs <= hi)).mean(axis=0).astype(np.float32)
    allowed = border_mask(freq.shape, border_grids)
    f_low, f_high = np.percentile(freq[allowed], freq_q)
    raw = allowed & (freq >= f_low) & (freq <= f_high)
    return raw, freq, allowed, (float(f_low), float(f_high))


def make_simple_mask(raw, allowed, close_kernel_size):
    if close_kernel_size < 1 or close_kernel_size % 2 == 0:
        raise ValueError("close_kernel_size는 양의 홀수여야 합니다.")
    count = cv2.filter2D(raw.astype(np.uint8), -1, np.ones((3, 3), np.uint8),
                        borderType=cv2.BORDER_CONSTANT)
    isolated = raw & (count == 1)  # 8방향 인접 Grid 0개
    cleaned = raw & ~isolated
    close_kernel = np.ones((close_kernel_size, close_kernel_size), np.uint8)
    closed = cv2.morphologyEx(cleaned.astype(np.uint8), cv2.MORPH_CLOSE, close_kernel).astype(bool)
    simple = (closed | cleaned) & allowed
    return simple, isolated, simple & ~cleaned
