"""Truck Region Determination: one offline run for all IC-Lane rows."""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from entropy_based_truck_region import (
    grid_entropy, pair_differences, raw_mask_from_differences, make_simple_mask,
)
from truck_region import make_extend_mask, to_pixel_mask
from utils.utils_get_lane import get_lane_info
from utils.utils_evaluate_functions import make_truck_region_mask

BASE_DIR = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def list_images(directory: str) -> list[Path]:
    """All images directly inside the given absolute directory (no sampling)."""
    folder = Path(directory).expanduser()
    if not folder.is_absolute():
        raise ValueError(f'Absolute image directory required: {folder}')
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f'No images: {folder}')
    return paths


def load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Image read failed: {path}')
    return image


def select_lane_image(day_paths: list[Path], night_paths: list[Path]) -> Path:
    """Change only this function to alter the lane-estimation image selection."""
    return day_paths[0]


def determine_entropy_based_truck_region(paths: list[Path], config: dict):
    """3.1 Entropy-Based Truck Region. All pairs, no random sampling."""
    entropy_maps = []
    shape = None
    for path in paths:
        image = load_image(path)
        if shape is None:
            shape = image.shape[:2]
        if image.shape[:2] != shape:
            raise ValueError(f'Image shape mismatch: {path}: {image.shape[:2]} != {shape}')
        entropy_maps.append(grid_entropy(image, config['grid_size']))
    diffs = pair_differences(np.stack(entropy_maps))
    raw, frequency, allowed, _ = raw_mask_from_differences(
        diffs, config['diff_quantile'], config['freq_quantile'], config['border_grids'])
    region, _, _ = make_simple_mask(raw, allowed, config['close_kernel'])
    return region, raw, frequency, allowed, shape


def determine_lane_based_truck_region(image: np.ndarray, config: dict):
    """3.2 Lane-Based Truck Region. get_lane_info already returns OpenCV coordinates."""
    params = config['lane_estimation'].copy()
    clahe = cv2.createCLAHE(clipLimit=params.pop('clahe_clip_limit'),
                            tileGridSize=tuple(params.pop('clahe_tile_grid_size')))
    lane_info, candidate_pixels = get_lane_info(image, clahe, **params)
    h, w = image.shape[:2]
    mask, region_info = make_truck_region_mask(h, w, lane_info, **config['lane_based_truck_region'])
    if not mask.any():
        raise ValueError('Lane-Based Truck Region is empty.')
    return mask, lane_info, region_info, candidate_pixels


def determine_truck_region(entropy_region, lane_region, allowed, config):
    """3.3 Truck Region. Restrict then extend; not a union."""
    region, coverage, region_allowed, _, _ = make_extend_mask(
        entropy_region, lane_region, allowed, config['extend_steps'], config['truck_min_coverage'])
    return region, coverage, region_allowed


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default), encoding='utf-8')


def process_ic_lane(row: dict, config: dict, run_dir: Path):
    ic, lane = int(row['ic']), int(row['lane'])
    day_paths = list_images(row['day_img_paths'])
    night_paths = list_images(row['night_img_paths'])
    paths = day_paths + night_paths
    print(f'IC {ic} / Lane {lane}: day={len(day_paths)}, night={len(night_paths)}', flush=True)

    entropy_region, raw, frequency, allowed, shape = determine_entropy_based_truck_region(
        paths, config['entropy_based_truck_region'])
    lane_path = select_lane_image(day_paths, night_paths)
    lane_image = load_image(lane_path)
    if lane_image.shape[:2] != shape:
        raise ValueError('Lane estimation image shape does not match the entropy images.')
    lane_region, lane_info, region_info, _ = determine_lane_based_truck_region(lane_image, config)
    region, coverage, region_allowed = determine_truck_region(
        entropy_region, lane_region, allowed, config['truck_region'])

    output = run_dir / f'IC{ic}_Lane{lane}'
    output.mkdir()
    masks = {
        'entropy_based_truck_region_grid': entropy_region,
        'entropy_based_truck_region': to_pixel_mask(entropy_region, shape),
        'lane_based_truck_region': lane_region,
        'truck_region_grid': region,
        'truck_region': to_pixel_mask(region, shape),
        'raw_grid': raw,
        'frequency': frequency,
        'truck_coverage': coverage,
        'truck_allowed': region_allowed,
    }
    for name, value in masks.items():
        np.save(output / f'{name}.npy', value)
    for name in ('entropy_based_truck_region', 'lane_based_truck_region', 'truck_region'):
        cv2.imwrite(str(output / f'{name}.png'), masks[name].astype(np.uint8) * 255)
    write_json(output / 'metadata.json', {
        'ic': ic, 'lane': lane, 'image_shape': list(shape),
        'day_images': day_paths, 'night_images': night_paths,
        'lane_estimation_image': lane_path, 'lane_info': lane_info,
        'lane_region_info': region_info, 'pair_count': len(paths) * (len(paths) - 1) // 2,
        'truck_region_grid_count': int(region.sum()),
    })
    print(f'  Saved: {output / "truck_region.npy"}', flush=True)


def main():
    config = json.loads((BASE_DIR / 'config.json').read_text(encoding='utf-8'))
    with (BASE_DIR / config['dataset_csv']).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = {'ic', 'lane', 'day_img_paths', 'night_img_paths'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'CSV columns required: {sorted(required)}')
        rows = list(reader)
    if not rows:
        raise ValueError('Dataset CSV is empty.')
    keys = [(int(row['ic']), int(row['lane'])) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate IC-Lane rows in dataset CSV.')
    run_dir = BASE_DIR / config['output_dir'] / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run_dir.mkdir(parents=True)
    write_json(run_dir / 'config.json', config)
    for row in rows:
        process_ic_lane(row, config, run_dir)
    print(f'Completed: {run_dir}')


if __name__ == '__main__':
    main()
