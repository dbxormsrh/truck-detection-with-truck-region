import numpy as np
import matplotlib.pyplot as plt

def grid_to_pixel_mask(grid_mask, image_shape):
    """Grid Mask (gh, gw)를 영상 크기의 Boolean Pixel Mask (H, W)로 변환한다.

    A/C 단계와 동일하게 np.linspace(..., dtype=int)로 Grid 경계를 나눈다.
    image_shape은 img.shape 또는 (H, W)를 전달한다.
    """
    grid_mask = np.asarray(grid_mask, dtype=bool)

    if grid_mask.ndim != 2:
        raise ValueError("grid_mask must be 2D.")
    if len(image_shape) < 2:
        raise ValueError("image_shape must contain at least (H, W).")

    h, w = map(int, image_shape[:2])
    gh, gw = grid_mask.shape
    if h <= 0 or w <= 0 or gh > h or gw > w:
        raise ValueError("Invalid image_shape or grid_mask shape.")

    y_edges = np.linspace(0, h, gh + 1, dtype=int)
    x_edges = np.linspace(0, w, gw + 1, dtype=int)

    pixel_mask = np.zeros((h, w), dtype=bool)
    for r in range(gh):
        for c in range(gw):
            if grid_mask[r, c]:
                pixel_mask[
                    y_edges[r]:y_edges[r + 1],
                    x_edges[c]:x_edges[c + 1]
                ] = True

    return pixel_mask


def apply_pixel_mask(img, pixel_mask, fill_value=0):
    """Mask=True인 원본 픽셀만 유지하고 나머지를 fill_value로 채운다.

    img는 (H, W) 또는 (H, W, C), pixel_mask는 (H, W)여야 한다.
    fill_value는 스칼라 또는 채널별 시퀀스를 사용할 수 있다.
    """
    img = np.asarray(img)
    pixel_mask = np.asarray(pixel_mask, dtype=bool)

    if img.ndim not in (2, 3):
        raise ValueError("img must be (H, W) or (H, W, C).")
    if pixel_mask.shape != img.shape[:2]:
        raise ValueError("pixel_mask shape must match img.shape[:2].")

    masked_image = np.empty_like(img)
    masked_image[...] = fill_value
    masked_image[pixel_mask] = img[pixel_mask]
    return masked_image


def make_mask_overlay(img, pixel_mask, color=(255, 0, 0), alpha=0.4):
    """RGB 원본 영상에서 pixel_mask=True인 픽셀만 지정된 색으로 강조한다.

    img: (H, W, 3), uint8 RGB. Mask 밖의 픽셀은 변경하지 않는다.
    """
    img = np.asarray(img)
    pixel_mask = np.asarray(pixel_mask, dtype=bool)
    color = np.asarray(color, dtype=np.float32)

    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError("img must be an RGB uint8 image (H, W, 3).")
    if pixel_mask.shape != img.shape[:2]:
        raise ValueError("pixel_mask shape must match img.shape[:2].")
    if color.shape != (3,) or not np.all(np.isfinite(color)) or np.any((color < 0) | (color > 255)):
        raise ValueError("color must be three RGB values in [0, 255].")
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1].")

    overlay = img.copy()
    overlay[pixel_mask] = np.rint(
        (1 - alpha) * img[pixel_mask].astype(np.float32)
        + alpha * color
    ).astype(np.uint8)
    return overlay


def visualize_multiple_targets(
    images,
    target_results,
    labels=None,
    overlay_alpha=0.4,
    figsize_per_target=(16, 3.4),
    show=True
):
    """여러 Target의 [원본, Region, Morphology, 최종 Masked]를 행별로 비교한다.

    target_results: 다음 key를 가지는 dict의 리스트
        target_idx, region_mask, final_mask, restored_mask,
        removed_mask, masked_image

    region/final/restored/removed는 Grid 단위 Boolean Mask이다.
    Morphology 열은 기존 유지=빨강, 추가=초록, 제거=파랑으로 표시한다.
    반환: (fig, axes), axes.shape == (Target 수, 4)
    """
    if len(target_results) == 0:
        raise ValueError("target_results is empty.")
    if labels is not None and len(labels) != len(images):
        raise ValueError("labels must have the same length as images.")

    n = len(target_results)
    fig, axes = plt.subplots(
        n, 4,
        figsize=(figsize_per_target[0], figsize_per_target[1] * n),
        squeeze=False
    )
    column_titles = ("Original", "Region Filter", "Morphology", "Masked")

    for row, result in enumerate(target_results):
        idx = result["target_idx"]
        if not isinstance(idx, (int, np.integer)) or not 0 <= idx < len(images):
            raise ValueError(f"Invalid target_idx at result {row}.")

        img = np.asarray(images[idx])
        region = np.asarray(result["region_mask"], dtype=bool)
        final = np.asarray(result["final_mask"], dtype=bool)
        restored = np.asarray(result["restored_mask"], dtype=bool)
        removed = np.asarray(result["removed_mask"], dtype=bool)
        masked_img = np.asarray(result["masked_image"])

        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("visualize_multiple_targets requires RGB images.")
        if any(m.shape != region.shape for m in (final, restored, removed)):
            raise ValueError("All Grid Masks of a target must have matching shapes.")
        if masked_img.shape != img.shape:
            raise ValueError("masked_image shape must match original image shape.")

        region_px = grid_to_pixel_mask(region, img.shape)
        core_px = grid_to_pixel_mask(final & ~restored, img.shape)
        restored_px = grid_to_pixel_mask(restored, img.shape)
        removed_px = grid_to_pixel_mask(removed, img.shape)

        region_img = make_mask_overlay(img, region_px, color=(255, 0, 0), alpha=overlay_alpha)
        morph_img = make_mask_overlay(img, core_px, color=(255, 0, 0), alpha=overlay_alpha)
        morph_img = make_mask_overlay(morph_img, restored_px, color=(0, 255, 0), alpha=overlay_alpha)
        morph_img = make_mask_overlay(morph_img, removed_px, color=(0, 80, 255), alpha=overlay_alpha)

        for col, display_img in enumerate((img, region_img, morph_img, masked_img)):
            ax = axes[row, col]
            ax.imshow(display_img)
            ax.set_title(column_titles[col])
            ax.axis("off")

        description = f"Target {idx}"
        if labels is not None:
            description += f" | {labels[idx]}"
        axes[row, 0].set_ylabel(description, rotation=0, ha="right", va="center", labelpad=12)
        # axis('off') 환경에서도 제목은 유지한다. 식별 정보는 첫 열의 위쪽에 기재한다.
        axes[row, 0].set_title(f"Original\n{description}")

    fig.tight_layout()
    if show:
        plt.show()
    return fig, axes
