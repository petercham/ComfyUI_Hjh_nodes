import torch
import torch.nn.functional as F

from typing import List, Tuple

from ..utils.logger import logger

class BaseTorch:
    def __init__(self, device, dtype: torch.dtype = torch.float32):
        self.device = device
        self.dtype = dtype

    # ========== 基础张量生成 ==========
    @torch.jit.script
    def zero(self, shape: List[int]) -> torch.Tensor:
        """生成全零张量（显式指定 shape 为整数列表）"""
        return torch.zeros(shape, device=self.device, dtype=self.dtype)

    @torch.jit.script
    def one(self, shape: List[int]) -> torch.Tensor:
        """生成全一张量"""
        return torch.ones(shape, device=self.device, dtype=self.dtype)

    @torch.jit.script
    def rand(self, shape: List[int]) -> torch.Tensor:
        """生成均匀分布随机张量"""
        return torch.rand(shape, device=self.device, dtype=self.dtype)

    @torch.jit.script
    def randn(self, shape: List[int]) -> torch.Tensor:
        """生成标准正态分布随机张量"""
        return torch.randn(shape, device=self.device, dtype=self.dtype)

    # ========== 对齐计算 ==========
    @staticmethod
    @torch.jit.script
    def _int_floor(value: int, unit: int) -> int:
        """返回 floor 对齐值（下取整）"""
        return max(unit, (value // unit) * unit)

    @staticmethod
    @torch.jit.script
    def _int_ceiling(value: int, unit: int) -> int:
        """返回 ceil 对齐值（上取整）"""
        return max(unit, ((value + unit - 1) // unit) * unit)

    @staticmethod
    @torch.jit.script
    def _int_nearest(value: int, unit: int) -> int:
        """返回 near 对齐值（四舍五入）"""
        return max(unit, int(round(value / unit)) * unit)

    #@staticmethod
    #@torch.jit.script
    #def _int_multiple(value: int, unit: int) -> Tuple[int, int, int]:
    #    """返回 (floor, ceiling, nearest) 对齐值"""
    #    floor = BaseTorch._int_floor(value, unit)
    #    ceiling = BaseTorch._int_ceiling(value, unit)
    #    nearest = BaseTorch._int_nearest(value, unit)
    #    return (floor, ceiling, nearest)

    # ========== 归一化工具 ==========
    @staticmethod
    @torch.jit.script
    def _shape_to_max_bound_coord(
        shape_arr: torch.Tensor, 
        sdim: int, 
        dtype: torch.dtype,
        device: torch.device  # 显式传递 device
    ) -> torch.Tensor:
        """动态生成缩放系数"""
        coord = (
            shape_arr.flip(-1)
            .to(dtype=dtype, device=device)[..., :sdim]  # 显式指定 device
            - 1
        )
        one = torch.tensor(1.0, dtype=dtype, device=device)
        return torch.where(coord == 0, one, coord)

    @staticmethod
    @torch.jit.script
    def _shape_to_axes_length(shape_arr: torch.Tensor, sdim: int, dtype: torch.dtype) -> torch.Tensor:
        """
        PyTorch 版本：动态适应任意维度的缩放系数生成

        参数：
            shape_arr (torch.Tensor): 输入的形状张量。
            sdim (int): 需要截取的空间维度数。
            dtype (torch.dtype): 输出张量的数据类型。

        返回：
            torch.Tensor: 处理后的缩放系数张量。
        """        
        # 1. 反转最后一个维度 (h,w) → (w,h)
        reversed_shape = shape_arr.flip(-1)

        # 2. 截取前 sdim 个维度
        size = reversed_shape[..., :sdim]

        # 3. 处理 0 尺寸，替换为 epsilon
        # epsilon = torch.finfo(dtype).eps
        # return torch.where(size == 0, epsilon, size)
        return size
    @staticmethod
    @torch.jit.script
    def _expand_to_2sdim(arr: torch.Tensor) -> torch.Tensor:
        # 1. 沿最后一个维度平铺两次（核心逻辑）
        return torch.cat([arr, arr], dim=-1)