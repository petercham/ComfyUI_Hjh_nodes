import cv2
import numpy as np

# 梯度法
def by_sobel(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sobelx = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
    sharpness = np.mean(gradient_magnitude)
    return sharpness

# 频域法
def by_frequency(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    f = np.fft.fft2(gray_image)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 * np.log(np.abs(fshift))
    # 可以取中心区域（对应高频部分）的平均幅值等作为衡量指标
    center_x, center_y = magnitude_spectrum.shape[0] // 2, magnitude_spectrum.shape[1] // 2
    high_frequency_region = magnitude_spectrum[center_x - 10:center_x + 10, center_y - 10:center_y + 10]
    sharpness = np.mean(high_frequency_region)
    return sharpness

# 噪声方差法
def by_noise_variance(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variance = np.var(gray_image)
    return variance

# 中值滤波法
def by_noise_median_difference(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    median_filtered_image = cv2.medianFilter(gray_image, 3)
    difference_image = np.abs(gray_image - median_filtered_image)
    noise_level = np.mean(difference_image)
    return noise_level
