import random
import os
from typing import Optional, Union, List, Tuple, Any

import numpy as np
import cv2

from .logger import logger


class ImageAnomalySimulator:

        # 物理应用顺序：光学 → 几何 → 传感器
    _EFFECTS_ORDER = [
        "glare", "flash_overexposure", "lens_dirt", "haze", "backlight",
        "radial_distortion", "chromatic_aberration", "rotation_tilt", "scaling", "crop_error",
        "occlusion",
        "color_shift", "saturation", "dynamic_range_error",
        "motion_blur", "focus_error",
        "noise"
    ]

    def __init__(self, seed: Optional[int] = None):
        """
        初始化图像异常模拟器

        Args:
            seed: 随机种子，用于结果可复现
        """
        if seed is not None:
            # 确保 seed 在 numpy 支持范围内
            seed = int(seed) & 0xFFFFFFFF  # 限制为 32 位无符号整数
            random.seed(seed)
            np.random.seed(seed)

    # -------------------------- 公共工具方法 --------------------------
    def _map_intensity(self, norm_intensity: float, default_range: Tuple[float, float]) -> float:
        """将归一化强度映射到实际参数范围"""
        if not (-1.0 <= norm_intensity <= 1.0):
            raise ValueError("norm_intensity 必须在 [-1, 1] 范围内")
        min_val, max_val = default_range
        return (norm_intensity + 1) / 2 * (max_val - min_val) + min_val
    
    def _get_valid_kernel_size(self, size: float) -> int:
        """确保 kernel size 为 ≥3 的奇数"""
        size = int(round(size))
        size = max(1, size)
        if size % 2 == 0:
            size += 1
        return max(3, size)  # OpenCV GaussianBlur 至少需要 3x3

    def _generate_gaussian_mask(self, img_shape: Tuple[int, ...], center: Tuple[int, int], 
                               radius: float, max_intensity: float) -> np.ndarray:
        """生成高斯蒙版（内存高效）"""
        h, w = img_shape[:2]
        y, x = np.ogrid[:h, :w]
        dist_sq = (x - center[0]) ** 2 + (y - center[1]) ** 2
        mask = np.exp(-dist_sq / (2 * (radius ** 2))) * max_intensity
        return np.clip(mask, 0, max_intensity)

    def _adjust_color_channel(self, img: np.ndarray, channel_idx: int, gain: float) -> np.ndarray:
        """调整单通道增益"""
        img = img.astype(np.float32)
        img[..., channel_idx] = np.clip(img[..., channel_idx] * gain, 0, 255)
        return img.astype(np.uint8)

    def _apply_affine_transform(self, img: np.ndarray, M: np.ndarray) -> np.ndarray:
        """应用仿射变换"""
        h, w = img.shape[:2]
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    def _apply_motion_blur_kernel(self, img: np.ndarray, kernel_size: float, angle: float) -> np.ndarray:
        """使用Bresenham风格生成连续运动模糊核"""
        kernel_size = max(3, int(kernel_size))
        if kernel_size % 2 == 0:
            kernel_size += 1

        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        center = kernel_size // 2
        length = kernel_size // 2
        radians = np.deg2rad(angle)
        cos_val, sin_val = np.cos(radians), np.sin(radians)

        # 生成连续路径上的点
        for i in range(-length, length + 1):
            x = int(center + i * cos_val)
            y = int(center + i * sin_val)
            if 0 <= x < kernel_size and 0 <= y < kernel_size:
                kernel[y, x] = 1

        if kernel.sum() == 0:
            kernel[center, center] = 1
        else:
            kernel /= kernel.sum()

        return cv2.filter2D(img, -1, kernel)

    def _sample_color_from_image(self, img: np.ndarray, patch_size: int = 20) -> Tuple[int, int, int]:
        """从图像随机区域采样平均颜色"""
        h, w = img.shape[:2]
        if h < patch_size or w < patch_size:
            mean_color = img.mean(axis=(0, 1))
        else:
            x = random.randint(0, w - patch_size)
            y = random.randint(0, h - patch_size)
            patch = img[y:y+patch_size, x:x+patch_size]
            mean_color = patch.mean(axis=(0, 1))
        noise = np.random.normal(0, 20, 3)
        color = np.clip(mean_color + noise, 0, 255)
        return tuple(int(c) for c in color)

    def _estimate_atmospheric_light(self, img: np.ndarray) -> np.ndarray:
        """估计大气光（取最亮0.1%像素的平均值）"""
        pixels = img.reshape(-1, 3)
        brightness = np.mean(pixels, axis=1)
        threshold = np.percentile(brightness, 99.9)
        bright_pixels = pixels[brightness >= threshold]
        if len(bright_pixels) > 0:
            return bright_pixels.mean(axis=0)
        return np.array([220, 220, 220], dtype=np.float32)

    # -------------------------- 效果实现方法（仅处理BGR） --------------------------
    def add_color_shift(self, img: np.ndarray, norm_intensity: float) -> np.ndarray:
        """偏色异常"""
        gain = self._map_intensity(norm_intensity, (0.8, 1.2))
        channel = random.choice([0, 1, 2])
        return self._adjust_color_channel(img.copy(), channel, gain)

    def add_saturation(self, img: np.ndarray, norm_intensity: float) -> np.ndarray:
        """饱和度异常"""
        sat_gain = self._map_intensity(norm_intensity, (0.2, 1.8))
        hsv = cv2.cvtColor(img.copy(), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] *= sat_gain
        hsv = np.clip(hsv, 0, 255).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def add_occlusion(self, img: np.ndarray, norm_intensity: float) -> np.ndarray:
        """遮挡异常"""
        img = img.copy()
        h, w = img.shape[:2]
        max_area_ratio = self._map_intensity(norm_intensity, (0.02, 0.1))
        max_area = h * w * max_area_ratio

        occl_h = random.randint(20, int(np.sqrt(max_area) * 1.5))
        occl_w = random.randint(20, int(np.sqrt(max_area) * 1.5))
        occl_h = min(occl_h, h)
        occl_w = min(occl_w, w)
        x = random.randint(0, w - occl_w) if w > occl_w else 0
        y = random.randint(0, h - occl_h) if h > occl_h else 0

        color = self._sample_color_from_image(img)

        if random.choice([True, False]):
            cv2.rectangle(img, (x, y), (x + occl_w, y + occl_h), color, -1)
        else:
            radius = min(occl_h, occl_w) // 2
            center = (x + occl_w // 2, y + occl_h // 2)
            cv2.circle(img, center, radius, color, -1)
        return img

    def add_glare(self, img: np.ndarray, norm_intensity: float) -> np.ndarray:
        """眩光效果"""
        glare_intensity = self._map_intensity(norm_intensity, (0.3, 1.0))
        h, w = img.shape[:2]
        num_glare = random.randint(1, 3)
        img_float = img.astype(np.float32)

        for _ in range(num_glare):
            center = (random.randint(0, w - 1), random.randint(0, h - 1))
            radius = random.randint(10, min(h, w) // 5)
            mask = self._generate_gaussian_mask(img.shape, center, radius, glare_intensity)
            img_float = 255 - (255 - img_float) * (1 - mask[..., np.newaxis])

        return np.clip(img_float, 0, 255).astype(np.uint8)

    def add_lens_dirt(self, img: np.ndarray, norm_intensity: float) -> np.ndarray:
        """镜头污渍"""
        img = img.copy()
        num_dirts = int(self._map_intensity(norm_intensity, (3, 10)))
        h, w = img.shape[:2]
        base_color = self._sample_color_from_image(img, patch_size=50)
        color = tuple(max(0, int(c * 0.3 + random.randint(0, 30))) for c in base_color)

        for _ in range(num_dirts):
            center = (random.randint(0, w - 1), random.randint(0, h - 1))
            radius = random.randint(1, 5)
            cv2.circle(img, center, radius, color, -1)

        for _ in range(num_dirts // 2):
            start = (random.randint(0, w - 1), random.randint(0, h - 1))
            end = (random.randint(0, w - 1), random.randint(0, h - 1))
            thickness = random.randint(1, 2)
            cv2.line(img, start, end, color, thickness)
        return img

    def add_motion_blur(self, img: np.ndarray, norm_intensity: float) -> np.ndarray:
        """运动模糊"""
        kernel_size = self._map_intensity(norm_intensity, (3, 15))
        angle = random.uniform(0, 180)
        return self._apply_motion_blur_kernel(img.copy(), kernel_size, angle)

    def add_rotation_tilt(self, img: np.ndarray, norm_intensity: float) -> np.ndarray:
        """旋转/倾斜"""
        angle = self._map_intensity(norm_intensity, (-15, 15))
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        return self._apply_affine_transform(img.copy(), M)

    def add_crop_error(self, img: np.ndarray, norm_intensity: float) -> np.ndarray:
        """裁剪不当"""
        crop_ratio = self._map_intensity(norm_intensity, (0.6, 0.9))
        h, w = img.shape[:2]
        crop_h, crop_w = max(1, int(h * crop_ratio)), max(1, int(w * crop_ratio))
        x = random.randint(0, w - crop_w) if w > crop_w else 0
        y = random.randint(0, h - crop_h) if h > crop_h else 0
        cropped = img[y:y + crop_h, x:x + crop_w]
        return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    def add_radial_distortion(self, img: np.ndarray, norm_intensity: float) -> np.ndarray:
        """径向畸变（正确实现）"""
        k = self._map_intensity(norm_intensity, (-0.2, 0.2))
        h, w = img.shape[:2]
        # 相机内参（假设主点在中心）
        camera_matrix = np.array([[w, 0, w/2], [0, h, h/2], [0, 0, 1]], dtype=np.float32)
        # 径向畸变系数 [k1, k2, p1, p2]
        dist_coeffs = np.array([k, 0, 0, 0], dtype=np.float32)
        
        # 生成畸变映射（注意：R=None, newCameraMatrix=None 表示不校正，只加畸变）
        map_x, map_y = cv2.initUndistortRectifyMap(
            camera_matrix, dist_coeffs, None, camera_matrix, (w, h), cv2.CV_32FC1
        )
        return cv2.remap(img.copy(), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def add_chromatic_aberration(self, img: np.ndarray, norm_intensity: float) -> np.ndarray:
        """色差"""
        shift = int(self._map_intensity(norm_intensity, (1, 5)))
        h, w = img.shape[:2]
        b, g, r = cv2.split(img)

        direction = random.choice(['horizontal', 'vertical'])
        if direction == 'horizontal':
            M_b = np.float32([[1, 0, shift], [0, 1, 0]])
            M_r = np.float32([[1, 0, -shift], [0, 1, 0]])
        else:
            M_b = np.float32([[1, 0, 0], [0, 1, shift]])
            M_r = np.float32([[1, 0, 0], [0, 1, -shift]])

        shifted_b = cv2.warpAffine(b, M_b, (w, h), borderMode=cv2.BORDER_REPLICATE)
        shifted_r = cv2.warpAffine(r, M_r, (w, h), borderMode=cv2.BORDER_REPLICATE)
        return cv2.merge([shifted_b, g, shifted_r])

    def add_backlight(self, img: np.ndarray, norm_intensity: float) -> np.ndarray:
        """逆光过暗"""
        darken_intensity = self._map_intensity(norm_intensity, (0.3, 0.7))
        h, w = img.shape[:2]
        center = (random.randint(w // 4, 3 * w // 4), random.randint(h // 4, 3 * h // 4))
        radius = random.randint(min(h, w) // 4, min(h, w) // 2)
        mask = self._generate_gaussian_mask(img.shape, center, radius, 1.0)
        dark_mask = 1.0 - (1.0 - darken_intensity) * mask
        img_float = img.astype(np.float32) * dark_mask[..., np.newaxis]
        return np.clip(img_float, 0, 255).astype(np.uint8)

    def add_haze(self, img: np.ndarray, norm_intensity: float) -> np.ndarray:
        """雾霾效果（动态大气光）"""
        haze_intensity = self._map_intensity(norm_intensity, (0.3, 0.7))
        atmospheric_light = self._estimate_atmospheric_light(img)
        img_float = img.astype(np.float32)
        img_hazy = img_float * (1 - haze_intensity) + atmospheric_light * haze_intensity
        return np.clip(img_hazy, 0, 255).astype(np.uint8)

    def add_flash_overexposure(self, img: np.ndarray, norm_intensity: float) -> np.ndarray:
        """闪光灯过曝"""
        flash_intensity = self._map_intensity(norm_intensity, (0.6, 1.0))
        h, w = img.shape[:2]
        center = (random.randint(0, w - 1), random.randint(0, h - 1))
        radius = random.randint(min(h, w) // 5, min(h, w) // 3)
        mask = self._generate_gaussian_mask(img.shape, center, radius, flash_intensity)
        img_float = img.astype(np.float32) + 255 * mask[..., np.newaxis]
        return np.clip(img_float, 0, 255).astype(np.uint8)

    def add_focus_error(self, img: np.ndarray, norm_intensity: float) -> np.ndarray:
        """对焦错误（高斯模糊）"""
        h, w = img.shape[:2]
        kernel_size = self._map_intensity(norm_intensity, (3, min(min(h, w) // 5, 20)))
        ksize = self._get_valid_kernel_size(kernel_size)
        return cv2.GaussianBlur(img.copy(), (ksize, ksize), 0)

    def add_dynamic_range_error(self, img: np.ndarray, norm_intensity: float) -> np.ndarray:
        """动态范围不足"""
        contrast = self._map_intensity(norm_intensity, (0.5, 0.8))
        hsv = cv2.cvtColor(img.copy(), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 2] = (hsv[..., 2] - 127) * contrast + 127
        hsv = np.clip(hsv, 0, 255).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def add_noise(self, img: np.ndarray, norm_intensity: float) -> np.ndarray:
        """高斯噪声"""
        noise_std = self._map_intensity(norm_intensity, (5, 30))
        noise = np.random.normal(0, noise_std, img.shape).astype(np.float32)
        img_noisy = img.astype(np.float32) + noise
        return np.clip(img_noisy, 0, 255).astype(np.uint8)

    def add_scaling(self, img: np.ndarray, norm_intensity: float) -> np.ndarray:
        """缩放异常"""
        scale = self._map_intensity(norm_intensity, (0.7, 1.3))
        h, w = img.shape[:2]
        new_h, new_w = max(1, int(h * scale)), max(1, int(w * scale))
        scaled = cv2.resize(img.copy(), (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        if new_h >= h and new_w >= w:
            x = random.randint(0, new_w - w)
            y = random.randint(0, new_h - h)
            result = scaled[y:y + h, x:x + w]
        else:
            pad_h = max(0, h - new_h)
            pad_w = max(0, w - new_w)
            top, bottom = pad_h // 2, pad_h - pad_h // 2
            left, right = pad_w // 2, pad_w - pad_w // 2
            padded = cv2.copyMakeBorder(scaled, top, bottom, left, right, cv2.BORDER_REPLICATE)
            result = padded[:h, :w]
        return result


    # -------------------------- 主控制方法 --------------------------

    def _select_effects(
        self,
        effect_names: Optional[Union[str, List[str]]],
        num_effects: int,
        preserve_order: bool
    ) -> List[str]:
        """
        选择最终要应用的效果列表
        
        Args:
            effect_names: 用户指定的效果（None / str / list）
            num_effects: 总效果数量
            preserve_order: 是否保持用户指定顺序
            
        Returns:
            选中的效果名称列表（无重复，长度=num_effects）
        """
        all_effects = list(self._EFFECTS_ORDER)  # 所有可用效果
        
        # 解析用户输入
        user_effects = []
        if effect_names is not None:
            if isinstance(effect_names, str):
                user_effects = [effect_names]
            else:
                user_effects = list(effect_names)
            
            # 验证用户效果是否存在
            for name in user_effects:
                if name not in all_effects:
                    raise ValueError(f"未知效果: '{name}'. 可选效果: {all_effects}")
        
        # 去重（用户可能重复输入）
        user_effects = list(dict.fromkeys(user_effects))
        
        # 如果用户指定数量超过总效果数，截断
        if len(user_effects) > num_effects:
            selected = user_effects[:num_effects]
            logger.warning(f"⚠️  用户指定效果数量 ({len(user_effects)}) 超过 num_effects ({num_effects})，已截断")
        else:
            # 从剩余效果中随机补充
            remaining_effects = [e for e in all_effects if e not in user_effects]
            need_random = num_effects - len(user_effects)
            if need_random > 0:
                if need_random > len(remaining_effects):
                    # 可用效果不足，用全部剩余
                    random_effects = remaining_effects
                    logger.warning(f"⚠️  可用效果不足，实际应用效果数: {len(user_effects) + len(random_effects)}")
                else:
                    random_effects = random.sample(remaining_effects, need_random)
                selected = user_effects + random_effects
            else:
                selected = user_effects

        # 排序（除非 preserve_order=True）
        if not preserve_order:
            selected.sort(key=lambda x: self._EFFECTS_ORDER.index(x))
        
        return selected

    def select_effects_and_intensities(
        self,
        effect_names: Optional[Union[str, List[str]]] = None,
        num_effects: int = 1,
        intensity_min: float = -1.0,
        intensity_max: float = 1.0,
        preserve_order: bool = False
    ) -> Tuple[List[str], List[float]]:
        """
        纯随机决策：选择效果名称和对应强度（不涉及图像处理）
        
        Returns:
            effect_names: 选中的效果名称列表
            intensities: 对应的强度值列表（每个 ∈ [intensity_min, intensity_max]）
        """
        intensity_max = min(1.0, max(-1.0, intensity_max))
        intensity_min = max(-1.0, min(intensity_max, intensity_min))
        
        # 选择效果名称
        selected_names = self._select_effects(effect_names, num_effects, preserve_order)
        
        # 为每个效果生成独立强度
        intensities = [
            random.uniform(intensity_min, intensity_max)
            for _ in selected_names
        ]
        
        return selected_names, intensities

    def apply_effect(
        self,
        img: np.ndarray,
        effect_names: List[str],
        intensities: List[float]
    ) -> np.ndarray:
        """
        按指定的效果名称和强度列表应用效果（无随机性）
        """
        if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("输入图像必须为 np.uint8, shape (H, W, 3), BGR 格式")
        if len(effect_names) != len(intensities):
            raise ValueError("effect_names 和 intensities 长度必须一致")

        effects = {
            "color_shift": self.add_color_shift,
            "saturation": self.add_saturation,
            "occlusion": self.add_occlusion,
            "glare": self.add_glare,
            "lens_dirt": self.add_lens_dirt,
            "motion_blur": self.add_motion_blur,
            "rotation_tilt": self.add_rotation_tilt,
            "crop_error": self.add_crop_error,
            "radial_distortion": self.add_radial_distortion,
            "chromatic_aberration": self.add_chromatic_aberration,
            "backlight": self.add_backlight,
            "haze": self.add_haze,
            "flash_overexposure": self.add_flash_overexposure,
            "focus_error": self.add_focus_error,
            "dynamic_range_error": self.add_dynamic_range_error,
            "noise": self.add_noise,
            "scaling": self.add_scaling
        }

        result = img.copy()
        for name, intensity in zip(effect_names, intensities):
            if name not in effects:
                raise ValueError(f"未知效果: {name}")
            try:
                result = effects[name](result, intensity)
            except Exception as e:
                raise RuntimeError(f"效果 '{name}' (强度={intensity:.2f}) 执行失败: {e}")
        return result