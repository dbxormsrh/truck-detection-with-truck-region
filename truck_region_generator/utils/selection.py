import numpy as np

def select_difference_quantiles(
    difference_maps,
    quantile_range=(25, 75)
):
    """
    각 Difference Map에서 지정한 분위수 범위의 Grid 선택.

    Parameters
    ----------
    difference_maps : np.ndarray
        Shape: (N, H, W)
    quantile_range : tuple[float, float]
        선택할 분위수 범위. (0~100)

    Returns
    -------
    difference_masks : np.ndarray
        Shape: (N, H, W), dtype=bool
        True = 선택된 Grid
    """
    maps = np.asarray(difference_maps, dtype=np.float32)

    if maps.ndim != 3 or maps.shape[0] == 0:
        raise ValueError(
            "difference_maps must have shape (N, H, W), N >= 1."
        )

    if not np.all(np.isfinite(maps)):
        raise ValueError("difference_maps contains NaN or Inf.")

    if len(quantile_range) != 2:
        raise ValueError("quantile_range must contain two values.")

    lower, upper = quantile_range

    if not (0 <= lower <= upper <= 100):
        raise ValueError("Invalid quantile_range.")

    # 각 Map에서 독립적인 분위수 경계 계산
    q_lower, q_upper = np.percentile(
        maps,
        [lower, upper],
        axis=(1, 2)
    )

    # 분위수 범위에 속하는 Grid 선택
    difference_masks = (
        (maps >= q_lower[:, None, None]) &
        (maps <= q_upper[:, None, None])
    )

    return difference_masks


def compute_frequency_map(difference_masks):
    """
    Difference Masks로부터 Grid별 선택 빈도 계산.

    Parameters
    ----------
    difference_masks : np.ndarray
        Shape: (N, H, W), dtype=bool

    Returns
    -------
    frequency_map : np.ndarray
        Shape: (H, W)
        Value range: [0, 1]
    """
    masks = np.asarray(difference_masks)

    if masks.ndim != 3 or masks.shape[0] == 0:
        raise ValueError(
            "difference_masks must have shape (N, H, W), N >= 1."
        )

    if masks.dtype != np.bool_:
        raise TypeError("difference_masks must be boolean.")

    frequency_map = masks.mean(axis=0)

    return frequency_map


def select_frequency_mask(
    frequency_map,
    threshold_mode="percentile",
    threshold_value=50
):
    """
    Frequency Map에 Threshold를 적용하여 Grid Mask 생성.

    Parameters
    ----------
    frequency_map : np.ndarray
        Shape: (H, W), values in [0, 1]

    threshold_mode : str
        "percentile" : Frequency 분포의 분위수 사용
        "absolute"   : Frequency 절댓값 사용

    threshold_value : float
        percentile 모드: 0~100
        absolute 모드: 0~1

    Returns
    -------
    frequency_mask : np.ndarray
        Shape: (H, W), dtype=bool

    threshold : float
        실제 적용된 Frequency Threshold
    """
    frequency_map = np.asarray(
        frequency_map, dtype=np.float64
    )

    if frequency_map.ndim != 2:
        raise ValueError(
            "frequency_map must have shape (H, W)."
        )

    if (
        not np.all(np.isfinite(frequency_map))
        or np.any(frequency_map < 0)
        or np.any(frequency_map > 1)
    ):
        raise ValueError(
            "frequency_map must contain finite values in [0, 1]."
        )

    if threshold_mode == "percentile":

        if not 0 <= threshold_value <= 100:
            raise ValueError(
                "Percentile threshold must be in [0, 100]."
            )

        threshold = np.percentile(
            frequency_map,
            threshold_value
        )

    elif threshold_mode == "absolute":

        if not 0 <= threshold_value <= 1:
            raise ValueError(
                "Absolute threshold must be in [0, 1]."
            )

        threshold = float(threshold_value)

    else:
        raise ValueError(
            "threshold_mode must be 'percentile' or 'absolute'."
        )

    frequency_mask = frequency_map >= threshold

    return frequency_mask, threshold
