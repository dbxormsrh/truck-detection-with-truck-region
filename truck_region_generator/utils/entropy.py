import numpy as np
import cv2

def compute_grid_entropy_map(img, grid_size=8, color_order="RGB"):
    if img.ndim == 3:
        code = cv2.COLOR_RGB2GRAY if color_order == "RGB" else cv2.COLOR_BGR2GRAY
        gray = cv2.cvtColor(img, code)
    else:
        gray = img.copy()

    h, w = gray.shape
    entropy_map = np.zeros((grid_size, grid_size), dtype=np.float32)

    y_edges = np.linspace(0, h, grid_size + 1, dtype=int)
    x_edges = np.linspace(0, w, grid_size + 1, dtype=int)

    for r in range(grid_size):
        for c in range(grid_size):
            patch = gray[y_edges[r]:y_edges[r+1], x_edges[c]:x_edges[c+1]]

            hist = np.bincount(patch.ravel(), minlength=256)
            p = hist[hist > 0] / patch.size

            entropy_map[r, c] = -np.sum(p * np.log2(p))

    return entropy_map


def compute_entropy_maps(images, grid_size=8):
    """
    여러 이미지의 Grid Entropy Map 계산

    Parameters
    ----------
    images : list[np.ndarray]
        입력 이미지 목록
    grid_size : int
        Grid 분할 크기

    Returns
    -------
    entropy_maps : np.ndarray
        Shape: (N, grid_size, grid_size)
    """
    if len(images) == 0:
        raise ValueError("images is empty.")

    entropy_maps = [
        compute_grid_entropy_map(
            img,
            grid_size=grid_size
        )
        for img in images
    ]

    return np.stack(
        entropy_maps,
        axis=0
    ).astype(np.float32)


def compute_difference_maps(
    entropy_maps,
    target_idx,
    comparison_indices=None
):
    """
    Target Entropy Map 기준 Difference Maps 생성

    Parameters
    ----------
    entropy_maps : np.ndarray
        Shape: (N, H, W)
    target_idx : int
        Target 이미지 인덱스
    comparison_indices : list[int] or None
        비교 대상 이미지 인덱스.
        None이면 Target을 제외한 전체 이미지 사용.

    Returns
    -------
    difference_maps : np.ndarray
        Shape: (M, H, W)
    """
    entropy_maps = np.asarray(
        entropy_maps,
        dtype=np.float32
    )

    if entropy_maps.ndim != 3:
        raise ValueError(
            "entropy_maps must have shape (N, H, W)."
        )

    n_images = len(entropy_maps)

    if not 0 <= target_idx < n_images:
        raise ValueError("Invalid target_idx.")

    # 비교 대상 설정
    if comparison_indices is None:
        comparison_indices = np.arange(n_images)
    else:
        comparison_indices = np.asarray(
            comparison_indices,
            dtype=int
        )

        if comparison_indices.ndim != 1:
            raise ValueError(
                "comparison_indices must be 1D."
            )

        if np.any(
            (comparison_indices < 0) |
            (comparison_indices >= n_images)
        ):
            raise ValueError(
                "Invalid comparison index."
            )

        if len(np.unique(comparison_indices)) != len(comparison_indices):
            raise ValueError(
                "Duplicate comparison indices."
            )

    # 자기 자신과 비교 제외
    comparison_indices = comparison_indices[
        comparison_indices != target_idx
    ]

    if len(comparison_indices) == 0:
        raise ValueError(
            "No comparison images remain."
        )

    # Difference Maps 생성
    target_entropy = entropy_maps[target_idx]

    difference_maps = np.abs(
        entropy_maps[comparison_indices]
        - target_entropy
    )

    return difference_maps
