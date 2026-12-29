import numpy as np
from .base_np import BaseNumpy


class ShapeNumpy(BaseNumpy):

    @staticmethod
    def _to_box(shape_arr: np.ndarray, sdim: int, dtype: np.dtype) -> np.ndarray:
        # 1. 计算终点坐标（复用 _to_scale）
        ends = ShapeNumpy._shape_to_max_bound_coord (shape_arr, sdim, dtype)
        
        # 2. 创建起点全0数组 (显式指定数据类型)
        starts = np.zeros_like(ends)
        
        # 3. 手动合并起点和终点，避免 np.concatenate
        box = np.empty((*ends.shape[:-1], 2 * sdim), dtype=ends.dtype)
        box[..., :sdim] = starts     # 起点填充
        box[..., sdim:] = ends       # 终点填充
        return box