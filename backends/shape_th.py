import torch
from .base_th import BaseTorch


class ShapeTorch(BaseTorch):
    @staticmethod
    def _to_box(shape_arr: torch.Tensor, sdim: int, dtype: torch.dtype) -> torch.Tensor:
        # 1. 计算终点坐标（最大索引）
        ends = ShapeTorch._shape_to_max_bound_coord (shape_arr, sdim, dtype, shape_arr.device)
        # 2. 创建起点全0张量
        starts = torch.zeros_like(ends)
        # 3. 使用 torch.cat 拼接起点和终点
        return torch.cat([starts, ends], dim=-1)
