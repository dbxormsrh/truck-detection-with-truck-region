import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from . import utils_get_conv_map as uc

def _find_best_line(
    edge,
    slopes,
    x_range,
    search_top_ratio=0.5
):
    h, w = edge.shape
    search_top = int(h * search_top_ratio)
    y_img, x_img = np.nonzero(
        edge[
            search_top:,
            x_range[0]:x_range[1],
        ]
    )

    if len(x_img) == 0:
        return None

    y_img += search_top
    x_img += x_range[0]

    X = x_img.astype(np.float32)
    Y = (h - 1 - y_img).astype(np.float32)

    best_line = None
    best_vote = -1

    for degree in slopes:
        a = np.tan(np.deg2rad(degree))
        normalizer = np.sqrt(a * a + 1.0)
        
        rho_values = (
            Y - a * X
        ) / normalizer
        
        rho_bins = np.rint(
            rho_values
        ).astype(np.int32)
        
        rho_min = int(rho_bins.min())
        
        counts = np.bincount(
            rho_bins - rho_min
        )
        
        max_index = int(np.argmax(counts))
        
        rho = max_index + rho_min
        vote = int(counts[max_index])
        
        # 기존 코드에서 사용할 수 있도록 다시 b로 변환
        b = rho * normalizer
        
        if vote > best_vote:
            best_vote = vote
            best_line = {
                "degree": degree,
                "a": float(a),
                "b": float(b),
                "vote": vote,
            }
    if best_line == None:
        best_line = {
            "degree": 45,
            "a": 0,
            "b": 0,
            "vote": -1,
            }
        
    return best_line

def estimate_lane_from_edge(
    edge,
    search_region,
    slope_range=(45, 89),
    slope_step=1,
    search_top_ratio=0.5,
    is_left = True
):
    slope_min, slope_max = slope_range
    first_search_region, second_search_region = search_region
    
    h, w = edge.shape
    
    slopes = np.arange(
        slope_min,
        slope_max,
        slope_step,
    )
    
    first_line = _find_best_line(
        edge=edge,
        slopes=slopes,
        x_range=first_search_region,
        search_top_ratio=search_top_ratio
    )

    if is_left:
        second_slope_range = np.arange(
            first_line['degree']+slope_step, 
            slope_max, 
            slope_step
        )
    else:
        second_slope_range = np.arange(
            slope_min, 
            first_line['degree']+slope_step, 
            slope_step
        )
        
    second_line = _find_best_line(
        edge=edge,
        slopes=second_slope_range,
        x_range=second_search_region,
        search_top_ratio=search_top_ratio
    )
    first_line['a'] = -first_line['a']
    first_line['b'] = h-1-first_line['b']
    
    second_line['a'] = -second_line['a']
    second_line['b'] = h-1-second_line['b']

    if is_left:
        left_line = first_line
        right_line = second_line
    else:
        left_line = second_line
        right_line = first_line
    
    return {
        "first_line": first_line,
        "second_line": second_line,
        "left_line": left_line,
        "right_line": right_line,
        "first_search_region": first_search_region,
        "second_search_region": second_search_region,
        "search_top": int(h * search_top_ratio),
        "slope_range": slope_range,
        "slope_step": slope_step,
    }

def get_lane_info(
    img, 
    clahe, 
    kernel_size=31, 
    penalty_mag=1, 
    lane_roi_region_ratio=0.5,
    lane_candidate_pixel_ratio=20,
    angle_min = 45,
    angle_max = 89,
    angle_step = 1
):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe_gray = clahe.apply(gray_img)
    
    h, w = gray_img.shape
    roi_top = int(h*lane_roi_region_ratio)
    
    left_conv_map, right_conv_map = uc.conv2d(clahe_gray[roi_top:, :], kernel_size = kernel_size, penalty_mag = penalty_mag)
    left_slope_range = (angle_min, angle_max)
    right_slope_range = (180-angle_max, 180-angle_min)
    
    center_x = w // 2
    left_region = (0, center_x)
    right_region = (center_x, w)
    
    left_search_region = (left_region, right_region)
    right_search_region = (right_region, left_region)
    
    results = []
    for conv_map, slope_range, search_region, is_left in [[left_conv_map, left_slope_range, left_search_region, True], 
                                                          [right_conv_map, right_slope_range, right_search_region, False]]:
        conv_map[conv_map<0] = 0
        map_threshold = np.percentile(conv_map[conv_map>0], 100-lane_candidate_pixel_ratio)
        lane_candidate_pixels = np.zeros((h, w))
        lane_candidate_pixels[roi_top:, :] = np.where(conv_map>=map_threshold, conv_map, 0)
    
        estimated_lane_info = estimate_lane_from_edge(
            lane_candidate_pixels,
            search_region=search_region,
            slope_range=slope_range,
            slope_step=angle_step,
            search_top_ratio=lane_roi_region_ratio,
            is_left = is_left
        )
    
        results.append([estimated_lane_info, lane_candidate_pixels])
        
    left_lane_info, left_lane_candidate_pixels  = results[0]
    right_lane_info, right_lane_candidate_pixels = results[1]
    
    left_vote = left_lane_info['first_line']['vote'] + left_lane_info['second_line']['vote']
    right_vote = right_lane_info['first_line']['vote'] + right_lane_info['second_line']['vote']
    
    if left_vote > right_vote:
        estimated_lane_info = left_lane_info
        lane_candidate_pixels = left_lane_candidate_pixels
    else:
        estimated_lane_info = right_lane_info
        lane_candidate_pixels = right_lane_candidate_pixels
    return estimated_lane_info, lane_candidate_pixels


def draw_line_by_ab(image, slope, intercept, color=(0, 255, 0), thickness=2):
    """
    기울기와 y절편으로 영상에 직선을 그리는 함수. (OpenCV 좌표계 사용. 좌상단 원점)

    Parameters
    ----------
    image : np.ndarray
        입력 영상
    slope : float
        직선의 기울기
    intercept : float
        직선의 y절편
    color : tuple
        직선 색상 (BGR)
    thickness : int
        직선 두께

    Returns
    -------
    np.ndarray
        직선이 그려진 영상 (원본 유지)
    """
    result = image.copy()
    h, w = result.shape[:2]

    # y = slope * x + intercept
    pt1 = (0, int(round(intercept)))
    pt2 = (w - 1, int(round(slope * (w - 1) + intercept)))

    # 영상 경계에 맞춰 직선 클리핑
    success, pt1, pt2 = cv2.clipLine((0, 0, w, h), pt1, pt2)

    if success:
        cv2.line(result, pt1, pt2, color, thickness)

    return result

    
def draw_lane_estimation(
    image,
    edge,
    result,
    line_thickness=4,
    draw_search_regions=True,
    color = None
):
    """원본과 edge image 양쪽에 추정 차선과 독립 탐색 구역을 표시한다."""
    image_output = image.copy()
    edge_uint8 = ((edge > 0).astype(np.uint8) * 255)
    edge_output = cv2.cvtColor(edge_uint8, cv2.COLOR_GRAY2RGB)
    h, w = edge.shape
    search_top = result["search_top"]

    def draw_line(target, line, color):
        if line is None:
            return
    
        a = line["a"]
        b = line["b"]
    
        # ROI가 아니라 이미지 전체 너비를 대상으로 직선 계산
        x_values = np.arange(w)
    
        # 논문 좌표계: Y = aX + b
        y_bottom = a * x_values + b
    
        # OpenCV 좌표계로 변환
        y_img = h - 1 - y_bottom
    
        # 이미지 내부에 들어오는 직선 구간만 사용
        valid = (
            (y_img >= 0) &
            (y_img < h)
        )
    
        valid_x = x_values[valid]
        valid_y = y_img[valid]
    
        if len(valid_x) < 2:
            return
    
        point1 = (
            int(valid_x[0]),
            int(valid_y[0]),
        )
    
        point2 = (
            int(valid_x[-1]),
            int(valid_y[-1]),
        )
        overlay = target.copy()

        cv2.line(
            overlay,
            point1,
            point2,
            color,
            line_thickness,
        )
        cv2.addWeighted(overlay, 0.4, target, 0.6, 0, target)
        
    first_range = result["first_search_region"]
    second_range = result["second_search_region"]
    
    if color == None:
        first_color = (0, 255, 0)      # green
        second_color = (255, 0, 0)     # red (RGB image)
    else:
        first_color = color
        second_color = color
        
    for target in (image_output, edge_output):
        draw_line(target, result["first_line"], first_color)
        draw_line(target, result["second_line"], second_color)
        if draw_search_regions:
            cv2.rectangle(target, (first_range[0], search_top),
                          (first_range[1] - 1, h - 1), first_color, 2)
            cv2.rectangle(target, (second_range[0], search_top),
                          (second_range[1] - 1, h - 1), second_color, 2)

    return image_output, edge_output


if __name__ == '__main__':
    import pandas as pd
    df = pd.read_csv('../src/ic_lane_img_ab.csv')
    row = df.loc[0]
    _, ic, lane, img_path, left_a, left_b, right_a, right_b = row
    edge_img = cv2.imread('../test_output/conv_res1.jpg', cv2.IMREAD_GRAYSCALE)
    img = cv2.imread('../src/003_01_20260507040439_00715.JPG')
    estimate_result = estimate_lane_from_edge(edge_img)
    image_output, edge_output = draw_lane_estimation(img, edge_img, estimate_result)
    fig, axes = plt.subplots(1, 2)

    axes[0].imshow(image_output)
    axes[0].set_title("Image with lane")

    axes[1].imshow(edge_output)
    axes[1].set_title("edge with lane")

    plt.savefig('../test_output/estimated_lane_result.png')

    # {
    #     "left_line": left_line,
    #     "right_line": right_line,
    #     "split_x": split_x,
    #     "left_x_range": left_x_range,
    #     "right_x_range": right_x_range,
    #     "search_top": int(h * search_top_ratio),
    #     "slope_range": slope_range,
    #     "slope_step": slope_step,
    # }
