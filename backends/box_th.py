import torch
import numpy as np
from typing import Optional, Tuple

from .base_th import BaseTorch
from ..config.accelerator import torch_jit_if_enabled


# Box 类型数据的 PyTorch 运算核心类
class BoxTorch(BaseTorch):

    # ---------------------- 基本属性方法 ----------------------
    @staticmethod
    @torch_jit_if_enabled(cache=True)
    def _slice_by_sdim(box_se: torch.Tensor, sdim: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """将边界框按空间维度拆解为2片切片（显式类型注解）"""
        slice1 = box_se[..., :sdim]    # 起点坐标 (x1, y1) 或 (x1, y1, z1)
        slice2 = box_se[..., sdim:2*sdim]  # 终点坐标 (x2, y2) 或 (x2, y2, z2)
        return slice1, slice2

    @staticmethod
    @torch_jit_if_enabled(cache=True)
    def _center_by_se(box_se: torch.Tensor, sdim: int) -> torch.Tensor:
        """根据起点和终点计算中心点坐标（显式类名调用）"""
        starts, ends = BoxTorch._slice_by_sdim(box_se, sdim)  # 通过类名调用
        return (starts + ends) / 2.0

    @staticmethod
    @torch_jit_if_enabled(cache=True)
    def _size_by_se(box_se: torch.Tensor, sdim: int) -> torch.Tensor:
        """根据起点和终点计算尺寸（显式类名调用）"""
        starts, ends = BoxTorch._slice_by_sdim(box_se, sdim)  # 通过类名调用
        return ends - starts

    # ---------------------- 归一化/逆归一化 ----------------------

    @staticmethod
    @torch_jit_if_enabled(cache=True)
    def _norm(box: torch.Tensor, shape_arr: torch.Tensor, sdim: int) -> torch.Tensor:
        scale = BaseTorch._shape_to_max_bound_coord(shape_arr, sdim, box.dtype, box.device)  # (..., D)
        expanded_scale = torch.cat([scale, scale], dim=-1)  # (..., 2*D)
        normalized_box = box.clone()
        normalized_box[..., :2*sdim] /= expanded_scale
        return normalized_box

    @staticmethod
    @torch_jit_if_enabled(cache=True)
    def _norm_to_box(box: torch.Tensor, ref_box: torch.Tensor, sdim: int) -> torch.Tensor:
        """实际坐标 → 参考框局部坐标 [0,1] (JIT兼容)"""
        # 1. 计算参考框尺寸和偏移量
        ref_size = BoxTorch._size_by_se(ref_box, sdim)
        offset = ref_box[..., :sdim]

        # 2. 扩展缩放系数和偏移量
        expanded_scale = torch.cat([ref_size, ref_size], dim=-1)
        expanded_offset = torch.cat([offset, offset], dim=-1)

        # 3. 处理除零错误并归一化
        scale = torch.where(expanded_scale == 0, torch.ones_like(expanded_scale), expanded_scale)
        normalized = (box - expanded_offset) / scale
        return normalized

    @staticmethod
    @torch_jit_if_enabled(cache=True)
    def _denorm(norm_box: torch.Tensor, shape_arr: torch.Tensor, sdim: int) -> torch.Tensor:
        scale = BaseTorch._shape_to_max_bound_coord(shape_arr, sdim, norm_box.dtype, norm_box.device)
        expanded_scale = torch.cat([scale, scale], dim=-1)  # (..., 2*D)
        denorm_box = norm_box.clone()
        denorm_box[..., :2*sdim] *= expanded_scale
        return denorm_box

    @staticmethod
    @torch_jit_if_enabled(cache=True)
    def _denorm_from_box(norm_box: torch.Tensor, ref_box: torch.Tensor, sdim: int) -> torch.Tensor:
        """JIT兼容：将归一化坐标从参考框局部坐标系还原到实际坐标系"""
        # 1. 计算参考框的尺寸和偏移量
        ref_size = BoxTorch._size_by_se(ref_box, sdim)
        offset = ref_box[..., :sdim]
        
        # 2. 扩展缩放系数和偏移量到坐标字段维度
        expanded_scale = torch.cat([ref_size, ref_size], dim=-1)  # (..., 2*sdim)
        expanded_offset = torch.cat([offset, offset], dim=-1)     # (..., 2*sdim)
        
        # 3. 处理除零错误（若参考框尺寸为0，缩放系数设为1.0）
        expanded_scale = torch.where(expanded_scale == 0, torch.ones_like(expanded_scale), expanded_scale)
        
        # 4. 反归一化：坐标 = 归一化坐标 * 缩放系数 + 偏移量
        denorm_box = norm_box.clone()
        denorm_coords = denorm_box[..., :2*sdim] * expanded_scale + expanded_offset
        denorm_box[..., :2*sdim] = denorm_coords
        return denorm_box



    # ---------------------- 转换方法 ----------------------
    @staticmethod
    def _from_se(box_se, sdim):
        """将原点-终点型边界框拆解为中心-尺寸（cs）和原点-尺寸（os）组件"""
        starts, ends = BoxTorch._slice_by_sdim(box_se, sdim)
        # 使用向量运算计算中心点坐标和尺寸
        centers = (starts + ends) / 2.0   # 中心点坐标 (cx, cy) 或 (cx, cy, cz)
        sizes = ends - starts + 1  # 尺寸数组 (w, h) 或 (w, h, d)

        # 组合 box_cs 和 box_ss
        box_cs = torch.cat((centers, sizes), dim=-1)
        box_ss = torch.cat((starts, sizes), dim=-1)

        return box_cs, box_ss

    @staticmethod
    def _se_to_cs(box_se, sdim):
        """将原点-终点型边界框转换为中心-尺寸型边界框"""
        return BoxTorch._from_se(box_se, sdim)[0]

    @staticmethod
    def _se_to_ss(box_se, sdim):
        """将原点-终点型边界框转换为原点-尺寸型边界框"""
        return BoxTorch._from_se(box_se, sdim)[1]
    
    @staticmethod
    def _from_cs(box_cs, sdim):
        """将中心-尺寸型边界框转换为原点-终点型"""
        # 拆解中心坐标和尺寸
        centers, sizes = BoxTorch._slice_by_sdim(box_cs, sdim)
        
        # 计算起点和终点坐标
        starts = centers - sizes / 2.0  # 起点 = 中心 - 尺寸/2
        ends = centers + sizes / 2.0    # 终点 = 中心 + 尺寸/2
        
        # 拼接为原点-终点型边界框
        box_se = torch.cat((starts, ends), dim=-1)
        box_ss = torch.cat((starts, sizes), dim=-1)

        return box_se, box_ss
    
    @staticmethod
    def _cs_to_se(box_cs, sdim):
        """将中心-尺寸型边界框转换为原点-终点型边界框"""
        return BoxTorch._from_cs(box_cs, sdim)[0]

    @staticmethod
    def _cs_to_ss(box_cs, sdim):
        """将中心-尺寸型边界框转换为原点-尺寸型边界框"""
        return BoxTorch._from_cs(box_cs, sdim)[1]


    # ---------------------- 缩放方法 ----------------------
    @staticmethod
    def _scales_by_reference(dst_box: torch.Tensor, ref_box: torch.Tensor, sdim: int) -> tuple:
        """PyTorch 核心缩放计算"""
        dst_size = BoxTorch._size_by_se(dst_box, sdim)
        ref_size = BoxTorch._size_by_se(ref_box, sdim)

        min_union_size = torch.maximum(ref_size, dst_size)
        max_intersection_size = torch.minimum(ref_size, dst_size)

        # epsilon = torch.finfo(torch.float32).eps
        per_dim_union_scale = min_union_size / dst_size  # + epsilon)
        per_dim_intersection_scale = max_intersection_size / dst_size  # + epsilon)

        cover_scale = torch.amax(per_dim_union_scale, dim=-1, keepdim=True)
        contain_scale = torch.amin(per_dim_intersection_scale, dim=-1, keepdim=True)

        return cover_scale, contain_scale

    @staticmethod
    def scale_by_start(box: torch.Tensor, scale: torch.Tensor, sdim: int) -> torch.Tensor:
        """ 以 box 起点为中心缩放，直接扩展终点，是单纯以缩放为目的最捷径的方法。相对抽象坐标运算量节省50% """
        # 分割起点和尺寸（尺寸 = 终点 - 起点）
        starts, ends = BoxTorch._slice_by_sdim(box, sdim)
        size = ends - starts
        
        # 直接缩放尺寸（仅终点方向扩展）
        scaled_ends = starts + size * scale
        
        # 合并结果（起点不变）
        return torch.cat([starts, scaled_ends], dim=1)

    @staticmethod
    def scale_by_center(box: torch.Tensor, scale: torch.Tensor, sdim: int) -> torch.Tensor:
        """ 以 box 的中心点缩放，有较广泛的应用场景。比抽象坐标运算量节省33% """
        # 分割起点和终点
        starts, ends = BoxTorch._slice_by_sdim(box, sdim)
        
        # 计算中心点和原尺寸
        center = (starts + ends) / 2
        size = ends - starts
        
        # 计算缩放后尺寸
        scaled_size = size * scale
        
        # 新起点和终点（中心不变）
        new_starts = center - scaled_size / 2
        new_ends = center + scaled_size / 2
        
        return torch.cat([new_starts, new_ends], dim=1)

    @staticmethod
    def _scale_by_coord(box: torch.Tensor, scale: torch.Tensor, coord: torch.Tensor, sdim: int) -> torch.Tensor:
        """ 以坐标为缩放控制点，确保缩放前后相对位置一致。适合对位置关系对齐有较高要求的场景。 """
        starts, ends = BoxTorch._slice_by_sdim(box, sdim)
        size = ends - starts
        
        # 添加 epsilon 避免除零
        # epsilon = torch.finfo(box.dtype).eps
        norm_coord = (coord - starts) / size  # + epsilon)  # 除零后期再考虑是否可以放在校验环节规避
        
        scaled_size = size * scale
        new_starts = coord - norm_coord * scaled_size
        new_ends = new_starts + scaled_size
        
        return torch.cat([new_starts, new_ends], dim=1)


    # ---------------------- 对齐方法 ----------------------
    @staticmethod
    def _align_by_coord(box, coord, ref_coord, sdim):
        """通过坐标偏移直接对齐边界框（支持所有框架）"""
        # 1. 计算坐标偏移量（直接向量运算）
        delta = ref_coord[..., :sdim] - coord[..., :sdim]  # 形状 (..., sdim)
        # 2. 将偏移量扩展到与边界框相同的维度
        delta_expanded = torch.cat([delta, delta], dim=-1)  # 形状 (..., 2*sdim)
        # 3. 直接应用偏移到整个边界框
        return box + delta_expanded

    @staticmethod
    def _get_vertices(box: torch.Tensor, sdim: int) -> torch.Tensor:
        """适用JIT加速的顶点生成方法（支持任意维度输入）"""
        orig_shape = box.shape
        device = box.device
        
        # 重组数据为 [..., sdim, 2]
        box_reshaped = box.view(*orig_shape[:-1], sdim, 2)
        
        # 生成顶点组合索引 (2^sdim, sdim)
        axes_indices = torch.stack(torch.meshgrid([torch.tensor([0,1], device=device) for _ in range(sdim)]), dim=-1)
        axes_indices = axes_indices.reshape(-1, sdim)
        
        # 扩展索引维度以匹配输入
        expanded_indices = axes_indices.view((1,)*len(orig_shape[:-1]) + (2**sdim, sdim, 1))
        expanded_indices = expanded_indices.expand(*box_reshaped.shape[:-2], -1, -1, -1)
        
        # 收集顶点坐标
        vertices = torch.gather(box_reshaped, -1, expanded_indices)  # 形状 (..., 2^sdim, sdim)
        return vertices.squeeze(-1)  # 形状 (..., 2^sdim, sdim)

    @staticmethod
    def _calc_vertex_based_shifts(delta: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """适用JIT加速的平移量计算"""
        distances = torch.norm(delta, p=2, dim=-1)
        min_idx = torch.argmin(distances, dim=-1)
        max_idx = torch.argmax(distances, dim=-1)
        
        min_shift = delta[..., min_idx, :].mean(dim=-2)  # 最小平移量
        max_shift = delta[..., max_idx, :].mean(dim=-2)  # 最大平移量
        avg_shift = delta.mean(dim=(-3, -2))            # 平均平移量
        return min_shift, max_shift, avg_shift

    @staticmethod
    def _apply_shift(box: np.ndarray, shift: np.ndarray, sdim: int) -> np.ndarray:
        """应用平移向量"""
        box[..., :sdim] += shift
        box[..., sdim:2*sdim] += shift
        return box

    @staticmethod
    def _shift_to_vertex_align(box: torch.Tensor, ref_box: torch.Tensor, sdim: int) -> Tuple[torch.Tensor, ...]:
        # 输入数据已通过OpsBox预处理，无需校验
        vertices = BoxTorch._get_vertices(box, sdim)
        ref_vertices = BoxTorch._get_vertices(ref_box, sdim)
        
        delta = ref_vertices - vertices  # 顶点偏移量
        min_shift, max_shift, avg_shift = BoxTorch._calc_vertex_based_shifts(delta)
        
        return (
            BoxTorch._apply_shift(box, min_shift),
            BoxTorch._apply_shift(box, max_shift),
            BoxTorch._apply_shift(box, avg_shift)
        )

    @staticmethod
    def _calc_axis_shift_vectors(box: torch.Tensor, ref_box: torch.Tensor, sdim: int) -> tuple:
        box_mins, box_maxs = BoxTorch._slice_by_sdim(box, sdim)
        ref_mins, ref_maxs = BoxTorch._slice_by_sdim(ref_box, sdim)
        return ref_mins - box_mins, ref_maxs - box_maxs

    @staticmethod
    def _shift_to_axis_align(box: torch.Tensor, ref_box: torch.Tensor, sdim: int) -> tuple:
        left_shift, right_shift = BoxTorch._calc_axis_shift_vectors(box, ref_box, sdim)
        min_shift = torch.minimum(left_shift, right_shift)
        max_shift = torch.maximum(left_shift, right_shift)
        avg_shift = (left_shift + right_shift) / 2.0
        return (
            BoxTorch._apply_shift(box, min_shift),
            BoxTorch._apply_shift(box, max_shift),
            BoxTorch._apply_shift(box, avg_shift)
        )

    @staticmethod
    def _cover_box_by_shift(box: torch.Tensor, ref_box: torch.Tensor, sdim: int) -> torch.Tensor:
        left_shift, right_shift = BoxTorch._calc_axis_shift_vectors(box, ref_box, sdim)
        left_overflow = left_shift < 0
        right_overflow = right_shift > 0
        
        shift = torch.zeros_like(left_shift)
        shift = torch.where(left_overflow, left_shift, shift)
        shift = torch.where(~left_overflow & right_overflow, right_shift, shift)
        return BoxTorch._apply_shift(box, shift, sdim)

    @staticmethod
    def _into_box_by_shift(box: torch.Tensor, ref_box: torch.Tensor, sdim: int) -> torch.Tensor:
        left_shift, right_shift = BoxTorch._calc_axis_shift_vectors(ref_box, box, sdim)
        
        left_overflow = left_shift < 0
        right_overflow = right_shift > 0
        
        shift = torch.zeros_like(left_shift)
        shift = torch.where(left_overflow, left_shift, shift)
        shift = torch.where(~left_overflow & right_overflow, right_shift, shift)
        
        return BoxTorch._apply_shift(box, shift, sdim)

    @staticmethod
    def _into_box_by_deform(box: torch.Tensor, ref_box: torch.Tensor, sdim: int) -> torch.Tensor:
        """通过截断坐标将 box 强制放入 ref_box（原地修改张量切片）"""
        box_starts, box_ends = BoxTorch._slice_by_sdim(box, sdim)
        ref_starts, ref_ends = BoxTorch._slice_by_sdim(ref_box, sdim)
        
        # 原地更新（需确保输入张量允许 in-place 操作。即不是视图而是clone）
        torch.maximum(box_starts, ref_starts, out=box_starts)
        torch.minimum(box_ends, ref_ends, out=box_ends)
        return box

    @staticmethod
    def _into_shape_by_deform(box: torch.Tensor, shape: torch.Tensor, sdim: int) -> torch.Tensor:
        # 分割起点和终点
        box_starts, box_ends = BoxTorch._slice_by_sdim(box, sdim)
        
        # 反转shape并减1
        ref_ends = torch.tensor(shape.tolist()[::-1], device=box.device) - 1
        
        # 应用限制
        box_starts = torch.clamp_min(box_starts, 0)
        box_ends = torch.clamp_max(box_ends, ref_ends)
        
        # 合并结果
        return torch.cat([box_starts, box_ends], dim=-1)

    @staticmethod
    def _map_to_box(box: torch.Tensor, ref_box: torch.Tensor, sdim: int) -> torch.Tensor:
        offset, _ = BoxTorch._slice_by_sdim(ref_box, sdim)
        return box - offset.repeat_interleave(2, dim=-1)