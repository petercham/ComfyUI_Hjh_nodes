import cv2
import numpy as np

def detect_image_blur(image, method="variance"):
    """
    检测图像模糊程度。

    :param image: 输入图像，形状为 (h, w, c) 的 uint8 型 Numpy
    :param method: 模糊检测方法，可选值为 "variance", "laplacian", "fft"
    :return: 模糊程度，归一化到 0 - 1
    """
    if method == "variance":
        gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        variance = np.var(gray_image)
        return variance / (255.0 ** 2)  # 归一化到 0 - 1
    elif method == "laplacian":
        gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        laplacian_result = cv2.Laplacian(gray_image, cv2.CV_64F)
        variance = np.var(laplacian_result)
        return variance / (np.sum(np.abs(laplacian_result)) + 1e-6)  # 归一化到 0 - 1，加一个小常数防止除零
    elif method == "fft":
        gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        fft_result = np.fft.fft2(gray_image)
        fft_shift_result = np.fft.fftshift(fft_result)
        magnitude_spectrum = 20 * np.log(np.abs(fft_shift_result))
        center_x, center_y = magnitude_spectrum.shape[0] // 2, magnitude_spectrum.shape[1] // 2
        high_frequency_energy = np.sum(magnitude_spectrum[center_x - 10:center_x + 10, center_y - 10:center_y + 10])
        total_energy = np.sum(magnitude_spectrum)
        return high_frequency_energy / (total_energy + 1e-6)  # 归一化到 0 - 1，加一个小常数防止除零
    else:
        raise ValueError("不支持的模糊检测方法")