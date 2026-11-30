import cv2
import numpy as np
import time
import pandas as pd
import matplotlib.pyplot as plt

def make_kernels(size=5, panelty_mag = 1):
    kernel_left = np.full(
        (size, size),
        -1 / (size - 1) * panelty_mag,
        dtype=np.float32,
    )
    
    kernel_left[
        np.arange(size),
        np.arange(size - 1, -1, -1)
    ] = 1.0
    
    kernel_right = np.full(
        (size, size),
        -1 / (size - 1) * panelty_mag,
        dtype=np.float32,
    )
    
    kernel_right[
        np.arange(size),
        np.arange(size)
    ] = 1.0
    
    return [kernel_left, kernel_right]

def conv2d(
    array,
    kernel_size=5,
    penalty_mag=1,
    padding=True,
):
    array = np.asarray(array, dtype=np.float32)

    kernel_left, kernel_right = make_kernels(
        kernel_size,
        penalty_mag,
    )

    outputs = []
    for kernel in [kernel_left, kernel_right]:
    # OpenCV 내부의 C++ 구현으로 convolution 계산
        output = cv2.filter2D(
            src=array,
            ddepth=cv2.CV_32F,
            kernel=kernel,
            borderType=cv2.BORDER_CONSTANT,
        )
        outputs.append(output)
            
    return outputs

if __name__ == '__main__':
    df = pd.read_csv('../src/ic_lane_img_ab.csv')
    row = df.loc[0]
    _, ic, lane, img_path, left_a, left_b, right_a, right_b = row
    gray_img = cv2.imread('../src/003_01_20260507040439_00715.JPG', cv2.IMREAD_GRAYSCALE)
    clahe = cv2.createCLAHE()
    clahe_gray = clahe.apply(gray_img)
    conv_response = conv2d(clahe_gray)
    cv2.imwrite('../test_output/conv_res1.jpg',conv_response[0])
    cv2.imwrite('../test_output/conv_res2.jpg',conv_response[1])
