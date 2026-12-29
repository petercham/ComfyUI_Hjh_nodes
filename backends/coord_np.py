import numpy as np

# 工具类
from .base_np import BaseNumpy
from ..utils.logger import logger

# -------------------- Numpy加速器 --------------------
class CoordNumpy(BaseNumpy):

    @staticmethod
    def _norm(coord: np.ndarray, shape_arr: np.ndarray, sdim: int) -> np.ndarray:
        """坐标归一化到 [0,1] 范围"""
        scale = CoordNumpy._shape_to_max_bound_coord (shape_arr, sdim, coord.dtype)
        normalized = coord.copy()
        normalized[..., :sdim] /= scale  # 仅处理前 sdim 个坐标字段
        return normalized

    @staticmethod
    def _denorm(norm_coord: np.ndarray, shape_arr: np.ndarray, sdim: int) -> np.ndarray:
        """从 [0,1] 范围还原实际坐标"""
        scale = CoordNumpy._shape_to_max_bound_coord (shape_arr, sdim, norm_coord.dtype)
        denorm = norm_coord.copy()
        denorm[..., :sdim] *= scale
        return denorm

    @staticmethod
    def _norm_to_box(coord: np.ndarray, box: np.ndarray, sdim: int) -> np.ndarray:
        # 分离边界框的 min 和 max 坐标
        box_min = box[..., :sdim]
        box_max = box[..., sdim:2*sdim]

        # 计算范围
        scale = box_max - box_min

        # 归一化
        return (coord - box_min) / scale  # normalized_coord

    @staticmethod
    def _denorm_from_box(norm_coord: np.ndarray, box: np.ndarray, sdim: int) -> np.ndarray:
        # 分离边界框的 min 和 max 坐标
        box_min = box[..., :sdim]
        box_max = box[..., sdim:2*sdim]

        # 计算范围
        scale = box_max - box_min

        # 反归一化
        return norm_coord * scale + box_min  # actual_coord
