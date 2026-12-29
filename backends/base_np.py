import numpy as np
from typing import Union, Tuple, List, Optional

class BaseNumpy:

    def __init__(self, dtype: np.dtype = np.float32):
        self.dtype = dtype

    def zeros(self, shape: Tuple[int, ...]) -> np.ndarray:
        return np.zeros(shape, dtype=self.dtype)

    def ones(self, shape: Tuple[int, ...]) -> np.ndarray:
        return np.ones(shape, dtype=self.dtype)

    def arange(self, start: int, stop: int, step: int = 1) -> np.ndarray:
        return np.arange(start, stop, step, dtype=self.dtype)

    def random(self, shape: Tuple[int, ...]) -> np.ndarray:
        return np.random.random(shape).astype(self.dtype)

    def random_integers(self, low: int, high: int, size: Tuple[int, ...]) -> np.ndarray:
        return np.random.randint(low, high, size, dtype=self.dtype)

    def epsilon(self) -> np.ndarray:
        return np.finfo(self.dtype).eps

    # 计算最小、平均、最大统计
    def get_stats(data: Union[np.ndarray, List[float]]) -> Tuple[float, float, float]:
        if data is None: return None
        return (
            np.min(data),
            np.mean(data),
            np.max(data)
        )

    # ========== 正/逆归一化 ==========   
    @staticmethod
    def _shape_to_max_bound_coord(shape_arr: np.ndarray, sdim: int, dtype: np.dtype) -> np.ndarray:
        """NumPy 版本：动态适应任意维度的缩放系数生成"""
        # 1. 坐标轴对齐、截取维度、计算 shape-1
        scale = (
            shape_arr[..., ::-1]        # 反转最后一个维度 (h,w) → (w,h)
            [..., :sdim]  # 截取前 sdim 个维度
            - 1                         # 各轴 -1 是实际形状内的有效像素范围，即得到坐标系极值坐标
        )
        # 2. 处理 0 尺寸的轴
        return np.where(scale == 0, 1.0, scale).astype(dtype)

    @staticmethod
    def _shape_to_axes_length(shape_arr: np.ndarray, sdim: int, dtype: np.dtype) -> np.ndarray:
        """NumPy 版本：动态适应任意维度的缩放系数生成"""
        # 1. 坐标轴对齐、截取维度
        length = (
            shape_arr[..., ::-1]  # 反转最后一个维度 (h,w) → (w,h)
            .astype(dtype)[..., :sdim] 
        )
        # 2. 处理 0 尺寸
        epsilon = np.finfo(dtype).eps
        return np.where(length == 0, epsilon, length)

    @staticmethod
    def _expand_to_2sdim(arr: np.ndarray, sdim: int) -> np.ndarray:
        """ 转为 Numpy 设计的 JIT兼容：扩展缩放系数、或坐标系极值坐标到起点终点的 box 结构 """
        expanded = np.empty((*arr.shape[:-1], 2*sdim), dtype=arr.dtype)
        expanded[..., :sdim] = arr
        expanded[..., sdim:] = arr
        return expanded