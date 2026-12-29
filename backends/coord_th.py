import torch

from .base_th import BaseTorch
from ..utils.logger import logger



# -------------------- PyTorch加速器 --------------------
class CoordTorch(BaseTorch):
    @classmethod
    def _norm(cls, coord: torch.Tensor, shape_arr: torch.Tensor, sdim: int) -> torch.Tensor:
        scales = cls._shape_to_max_bound_coord (shape_arr, sdim, coord.dtype, coord.device)
        normalized = coord.clone()
        normalized[..., :sdim] /= scales
        return normalized

    @classmethod
    def _denorm(cls, norm_coord: torch.Tensor, shape_arr: torch.Tensor, sdim: int) -> torch.Tensor:
        scales = cls._shape_to_max_bound_coord (shape_arr, sdim, norm_coord.dtype, norm_coord.device)
        denorm = norm_coord.clone()
        denorm[..., :sdim] *= scales
        return denorm

    @staticmethod
    def _norm_to_box(coord: torch.Tensor, box: torch.Tensor, sdim: int) -> torch.Tensor:
        # 分离边界框的 min 和 max 坐标
        box_min = box[..., :sdim]  # (..., sdim)
        box_max = box[..., sdim:]  # (..., sdim)

        # 计算范围
        scale = box_max - box_min  # (..., sdim)

        # 归一化
        return (coord - box_min) / scale  # (..., sdim)  # norm_coord

    @staticmethod
    def _denorm_from_box(norm_coord: torch.Tensor, box: torch.Tensor, sdim: int) -> torch.Tensor:
        # 分离边界框的 min 和 max 坐标
        box_min = box[..., :sdim]  # (..., sdim)
        box_max = box[..., sdim:]  # (..., sdim)

        # 计算范围
        scale = box_max - box_min  # (..., sdim)

        # 反归一化
        return norm_coord * scale + box_min  # (..., sdim)， actual_coord