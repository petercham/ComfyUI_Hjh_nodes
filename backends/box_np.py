import numpy as np
from typing import Union, Tuple, List

from .base_np import BaseNumpy
from ..config.accelerator import numba_jit_if_enabled

# Box 类型数据的 Numpy 运算核心类
class BoxNumpy(BaseNumpy):

    # ====================== JIT 核心方法 ======================
    @staticmethod
    @numba_jit_if_enabled(cache=True)
    def _shape_to_max_bound_coord (shape_arr: np.ndarray, sdim: int, dtype: np.dtype) -> np.ndarray:
        """JIT兼容：生成归一化缩放系数"""
        reversed_dims = shape_arr[..., ::-1].astype(np.float64)
        scale = reversed_dims[..., :sdim] - 1.0
        for i in range(scale.shape[-1]):
            if scale[..., i] == 0:
                scale[..., i] = 1.0
        return scale.astype(dtype)

    @staticmethod
    @numba_jit_if_enabled(cache=True)
    def _expand_to_2sdim(scale: np.ndarray, sdim: int) -> np.ndarray:
        """JIT兼容：扩展缩放系数到起点终点结构"""
        expanded = np.empty((*scale.shape[:-1], 2*sdim), dtype=scale.dtype)
        expanded[..., :sdim] = scale
        expanded[..., sdim:] = scale
        return expanded

    # ====================== 归一化/逆归一化 ======================
    @staticmethod
    @numba_jit_if_enabled(cache=True)
    def _norm(box: np.ndarray, shape_arr: np.ndarray, sdim: int) -> np.ndarray:
        """JIT兼容：实际坐标 → 归一化坐标 [0,1]"""
        # 生成缩放系数并扩展
        scale = BoxNumpy._shape_to_max_bound_coord (shape_arr, sdim, box.dtype)
        expanded_scale = BoxNumpy._expand_to_2sdim(scale, sdim)
        
        # 归一化坐标字段
        normalized = box.copy()
        normalized[..., :2*sdim] = normalized[..., :2*sdim] / expanded_scale
        return normalized

    @staticmethod
    @numba_jit_if_enabled(cache=True)
    def _norm_to_box(box: np.ndarray, ref_box: np.ndarray, sdim: int) -> np.ndarray:
        """JIT兼容：实际坐标 → 参考框局部坐标 [0,1]"""
        # 计算参考框尺寸和偏移量
        ref_size = BoxNumpy._size_by_se(ref_box, sdim)
        offset = ref_box[..., :sdim]
        
        # 扩展缩放系数和偏移量
        expanded_scale = BoxNumpy._expand_to_2sdim(ref_size, sdim)
        expanded_offset = BoxNumpy._expand_to_2sdim(offset, sdim)
        
        # 归一化操作
        normalized = (box - expanded_offset) / np.where(expanded_scale == 0, 1.0, expanded_scale)
        return normalized

    @staticmethod
    @numba_jit_if_enabled(cache=True)
    def _denorm(norm_box: np.ndarray, shape_arr: np.ndarray, sdim: int) -> np.ndarray:
        """JIT兼容：归一化坐标 → 实际坐标"""
        # 生成缩放系数并扩展
        scale = BoxNumpy._shape_to_max_bound_coord (shape_arr, sdim, norm_box.dtype)
        expanded_scale = BoxNumpy._expand_to_2sdim(scale, sdim)
        
        # 反归一化坐标字段
        denorm = norm_box.copy()
        denorm[..., :2*sdim] = denorm[..., :2*sdim] * expanded_scale
        return denorm

    @staticmethod
    @numba_jit_if_enabled(cache=True)
    def _denorm_from_box(norm_box: np.ndarray, ref_box: np.ndarray, sdim: int) -> np.ndarray:
        """JIT兼容：将归一化坐标从参考框局部坐标系还原到实际坐标系"""
        # 1. 计算参考框的尺寸和偏移量
        ref_size = BoxNumpy._size_by_se(ref_box, sdim)
        offset = ref_box[..., :sdim]
        
        # 2. 扩展缩放系数和偏移量到坐标字段维度
        expanded_scale = BoxNumpy._expand_to_2sdim(ref_size, sdim)
        expanded_offset = BoxNumpy._expand_to_2sdim(offset, sdim)
        
        # 3. 处理除零错误（若参考框尺寸为0，缩放系数设为1.0）
        expanded_scale = np.where(expanded_scale == 0, 1.0, expanded_scale)
        
        # 4. 反归一化：坐标 = 归一化坐标 * 缩放系数 + 偏移量
        denorm_box = norm_box.copy()
        denorm_box[..., :2*sdim] = (
            denorm_box[..., :2*sdim] * expanded_scale + expanded_offset
        )
        return denorm_box


    # ---------------------- 基本属性方法 ----------------------
    @staticmethod
    @numba_jit_if_enabled(cache=True)
    def _slice_by_sdim(box_se: np.ndarray, sdim: int) -> Tuple[np.ndarray, np.ndarray]:
        """JIT兼容：将边界框拆分为起点和终点切片"""
        starts = box_se[..., :sdim]    # 起点坐标 (x1, y1, ...)
        ends = box_se[..., sdim:2*sdim] # 终点坐标 (x2, y2, ...)
        return starts, ends

    @staticmethod
    @numba_jit_if_enabled(cache=True)
    def _center_by_se(box_se: np.ndarray, sdim: int) -> np.ndarray:
        """JIT兼容：计算中心点坐标"""
        starts, ends = BoxNumpy._slice_by_sdim(box_se, sdim)
        return (starts + ends) * 0.5  # 等价于 /2.0，但乘法在JIT中更快

    @staticmethod
    @numba_jit_if_enabled(cache=True)
    def _size_by_se(box_se: np.ndarray, sdim: int) -> np.ndarray:
        """JIT兼容：计算边界框尺寸 (终点 - 起点)"""
        starts, ends = BoxNumpy._slice_by_sdim(box_se, sdim)
        return ends - starts

    @staticmethod
    @numba_jit_if_enabled(cache=True)
    def _to_scale(box: np.ndarray, sdim: int) -> np.ndarray:
        """JIT兼容：生成缩放系数并处理除零错误"""
        size = BoxNumpy._size_by_se(box, sdim)
        scale = size - 1.0
        for i in range(scale.shape[-1]):
            if scale[..., i] == 0.0:
                scale[..., i] = 1.0
        return scale


    # ---------------------- 转换方法 ----------------------
    @classmethod
    def _from_se(cls, box_se, sdim):
        """将原点-终点型边界框拆解为中心-尺寸（cs）和原点-尺寸（os）组件"""
        starts, ends = cls._slice_by_sdim(box_se, sdim)
        # 使用向量运算计算中心点坐标和尺寸
        centers = (starts + ends) / 2.0   # 中心点坐标 (cx, cy) 或 (cx, cy, cz)
        sizes = ends - starts   # 尺寸数组 (w, h) 或 (w, h, d)

        # 组合 box_cs 和 box_ss
        box_cs = np.concatenate((centers, sizes), axis=-1)
        box_ss = np.concatenate((starts, sizes), axis=-1)

        return box_cs, box_ss

    @classmethod
    def _se_to_cs(cls, box_se, sdim):
        """将原点-终点型边界框转换为中心-尺寸型边界框"""
        return cls._from_se(box_se, sdim)[0]

    @classmethod
    def _se_to_ss(cls, box_se, sdim):
        """将原点-终点型边界框转换为原点-尺寸型边界框"""
        return cls._from_se(box_se, sdim)[1]
    
    @classmethod
    def _from_cs(cls, box_cs, sdim):
        """将中心-尺寸型边界框转换为原点-终点型"""
        # 拆解中心坐标和尺寸
        centers, sizes = cls._slice_by_sdim(box_cs, sdim)
        
        # 计算起点和终点坐标
        starts = centers - sizes / 2.0  # 起点 = 中心 - 尺寸/2
        ends = centers + sizes / 2.0    # 终点 = 中心 + 尺寸/2
        
        # 拼接为原点-终点型边界框
        box_se = np.concatenate([starts, ends], axis=-1)
        box_ss = np.concatenate([starts, sizes], axis=-1)

        return box_se, box_ss
    
    @classmethod
    def _cs_to_se(cls, box_cs, sdim):
        """将中心-尺寸型边界框转换为原点-终点型边界框"""
        return cls._from_cs(box_cs, sdim)[0]

    @classmethod
    def _cs_to_ss(cls, box_cs, sdim):
        """将中心-尺寸型边界框转换为原点-尺寸型边界框"""
        return cls._from_cs(box_cs, sdim)[1]


    # ---------------------- 缩放方法 ----------------------
    @staticmethod
    def _scales_by_reference(box: np.ndarray, ref_box: np.ndarray, sdim: int) -> Tuple[np.ndarray, np.ndarray]:
        """NumPy核心缩放计算"""
        dst_size = BoxNumpy._size_by_se(box, sdim)
        ref_size = BoxNumpy._size_by_se(ref_box, sdim)

        min_union_size = np.maximum(ref_size, dst_size)  # 形状 (..., sdim)，取最大值，即最小并集尺寸
        max_intersection_size = np.minimum(ref_size, dst_size)  # 形状 (..., sdim)，取最小值，即最大交集尺寸

        epsilon = np.finfo(box.dtype).eps  # 与 dtype 相同的浮点数类型的最小正数
        per_dim_union_scale = min_union_size / (dst_size + epsilon)  # 形状 (..., sdim)，避免除以零错误
        per_dim_intersection_scale = max_intersection_size / (dst_size + epsilon)  # 形状 (..., sdim)，避免除以零错误

        cover_scale = np.amax(per_dim_union_scale, axis=-1, keepdims=True)  # 形状 (..., 1)，取最大值，用于等比放大
        contain_scale = np.amin(per_dim_intersection_scale, axis=-1, keepdims=True)  # 形状 (..., 1)，取最小值，用于等比缩小

        return cover_scale, contain_scale

    @staticmethod
    @numba_jit_if_enabled(cache=True)
    def scale_by_start(box: np.ndarray, scale: np.ndarray, sdim: int) -> np.ndarray:
        """预分配内存 + 避免拷贝"""
        starts, ends = BoxNumpy._slice_by_sdim(box, sdim)
        size = ends - starts
        scaled_ends = starts + size * scale
        
        # 直接修改预分配内存
        out = np.empty_like(box)
        out[..., :sdim] = starts
        out[..., sdim:2*sdim] = scaled_ends
        return out

    @staticmethod
    @numba_jit_if_enabled(cache=True)
    def scale_by_center(box: np.ndarray, scale: np.ndarray, sdim: int) -> np.ndarray:
        """N维中心缩放优化"""
        starts, ends = BoxNumpy._slice_by_sdim(box, sdim)
        center = (starts + ends) / 2
        scaled_size = (ends - starts) * scale
        new_starts = center - scaled_size / 2
        new_ends = center + scaled_size / 2
        
        # 预分配内存避免拼接
        out = np.empty_like(box)
        out[..., :sdim] = new_starts
        out[..., sdim:2*sdim] = new_ends
        return out

    @staticmethod
    @numba_jit_if_enabled(cache=True)
    def _scale_by_coord(box: np.ndarray, scale: np.ndarray, coord: np.ndarray, sdim: int) -> np.ndarray:
        """动态维度 + 数值安全"""
        starts, ends = BoxNumpy._slice_by_sdim(box, sdim)
        size = ends - starts
        epsilon = 1e-7
        norm_coord = (coord - starts) / (size + epsilon)
        scaled_size = size * scale
        new_starts = coord - norm_coord * scaled_size
        new_ends = new_starts + scaled_size
        
        # 预分配输出
        out = np.empty_like(box)
        out[..., :sdim] = new_starts
        out[..., sdim:2*sdim] = new_ends
        return out


    @classmethod
    def within_box(cls,
        box: np.ndarray, 
        ref_box: np.ndarray,  # 已统一结构的参考框，如 [0,0,w,h] 或 [0,0,0,w,h,d]
        sdim: int,            # 空间维度数（2=2D, 3=3D）
    ) -> np.ndarray:
        """
        将边界框限制在参考框范围内
        
        参数说明：
        box: 输入边界框数组，形状为 (..., 2*sdim)
        ref_box: 基准框数组，形状与box相同
        sdim: 空间维度数（2=2D, 3=3D）
        
        返回：
        np.ndarray: 裁剪后的边界框，形状与输入一致
        """
        # 分割基准框的起止坐标
        box_mins, box_maxs = cls._slice_by_sdim(box, sdim)
        ref_mins, ref_maxs = cls._slice_by_sdim(ref_box, sdim)
        
        # 坐标裁剪（向量化操作）
        clipped_mins = np.maximum(box_mins, ref_mins)
        clipped_maxs = np.minimum(box_maxs, ref_maxs)
        
        # 合并结果
        return np.concatenate([clipped_mins, clipped_maxs], axis=-1)


    # ---------------------- 对齐方法 ----------------------
    @staticmethod
    def _align_by_coord(box, coord, ref_coord, sdim):
        """通过坐标偏移直接对齐边界框（支持所有框架）"""
        # 1. 计算坐标偏移量（直接向量运算）
        delta = ref_coord[..., :sdim] - coord[..., :sdim]  # 形状 (..., sdim)
        # 2. 将偏移量扩展到与边界框相同的维度
        delta_expanded = np.concatenate([delta, delta], axis=-1)  # 形状 (..., 2*sdim)
        # 3. 直接应用偏移到整个边界框
        return box + delta_expanded

    @staticmethod
    def _get_vertices(box: np.ndarray, sdim: int) -> np.ndarray:
        """生成顶点坐标（支持任意维度输入）"""
        orig_shape = box.shape

        # 重组数据为 [..., sdim, 2]
        box_reshaped = box.reshape(*orig_shape[:-1], sdim, 2)

        # 生成顶点组合索引 (2^sdim, sdim)
        grid = np.array(np.meshgrid(*[[0,1] for _ in range(sdim)]))
        axes_indices = grid.reshape(sdim, -1).T  # [2^sdim, sdim]

        # 高级索引收集顶点
        vertices = np.zeros(orig_shape[:-1] + (2**sdim, sdim), dtype=box.dtype)
        for i in range(2**sdim):
            vertices[..., i, :] = box_reshaped[..., np.arange(sdim), axes_indices[i]]
        return vertices

    @staticmethod
    def _calc_vertex_match_shifts(delta: np.ndarray) -> tuple:
        """基于顶点偏移计算三种位移模式（最小/最大/平均）"""
        distances = np.linalg.norm(delta, axis=-1)  # [..., 2^sdim]

        # 获取极值索引
        min_idx = np.argmin(distances, axis=-1)[..., np.newaxis, np.newaxis]
        max_idx = np.argmax(distances, axis=-1)[..., np.newaxis, np.newaxis]

        # 提取平移向量
        min_shift = np.take_along_axis(delta, min_idx, axis=-2).squeeze(-2)
        max_shift = np.take_along_axis(delta, max_idx, axis=-2).squeeze(-2)
        avg_shift = np.mean(delta, axis=(-3, -2))  # 全局平均

        return min_shift, max_shift, avg_shift

    @staticmethod
    def _apply_shift(box: np.ndarray, shift: np.ndarray, sdim: int) -> np.ndarray:
        """应用平移向量"""
        box[..., :sdim] += shift
        box[..., sdim:2*sdim] += shift
        return box


    @classmethod
    def _shift_to_vertex_align(cls, box: np.ndarray, ref_box: np.ndarray, sdim: int) -> tuple:
        # 生成顶点
        vertices = cls._get_vertices(box, sdim)
        ref_vertices = cls._get_vertices(ref_box, sdim)

        # 计算偏移量
        delta = ref_vertices - vertices  # [..., 2^sdim, sdim]
        min_shift, max_shift, avg_shift = cls._calc_vertex_match_shifts(delta)

        # 应用平移
        return (
            cls._apply_shift(box, min_shift, sdim),
            cls._apply_shift(box, max_shift, sdim),
            cls._apply_shift(box, avg_shift, sdim)
        )

    @classmethod
    def _calc_axis_shift_vectors(cls, box: np.ndarray, ref_box: np.ndarray, sdim: int) -> tuple:
        """计算与参考框在各轴上的左移/右移偏移向量（支持 3D 空间维度）"""
        # 提取当前框和参考框的极值（起点/终点）
        box_mins, box_maxs = cls._slice_by_sdim(box, sdim)    # [..., sdim]
        ref_mins, ref_maxs = cls._slice_by_sdim(ref_box, sdim)  # [..., sdim]
        
        # 计算各轴左移和右移的偏移量
        left_shift = ref_mins - box_mins    # 左移量 [..., sdim]
        right_shift = ref_maxs - box_maxs   # 右移量 [..., sdim]
        return left_shift, right_shift

    @classmethod
    def _shift_to_axis_align(cls, box: np.ndarray, ref_box: np.ndarray, sdim: int) -> tuple:
        """通过轴对齐生成三种位移框（最小/最大/平均位移）"""
        # 获取各轴左移和右移偏移量
        left_shift, right_shift = cls._calc_axis_shift_vectors(box, ref_box, sdim)
        
        # 计算三种位移模式
        min_shift = np.minimum(left_shift, right_shift)  # 各轴取代数最小偏移
        max_shift = np.maximum(left_shift, right_shift)   # 各轴取代数最大偏移
        avg_shift = (left_shift + right_shift) / 2.0      # 各轴平均偏移
        
        # 应用位移生成平移框
        return (
            cls._apply_shift(box, min_shift, sdim),
            cls._apply_shift(box, max_shift, sdim),
            cls._apply_shift(box, avg_shift, sdim)
        )

    @staticmethod
    def _cover_box_by_shift(box: np.ndarray, ref_box: np.ndarray, sdim: int) -> np.ndarray:
        """ 通过位移确保 box 完整覆盖 ref_box，独立处理各轴溢出方向（调用前确保 box 尺寸足够覆盖 ref_box） """
        # 获取各轴左移和右移偏移量
        left_shift, right_shift = BoxNumpy._calc_axis_shift_vectors(box, ref_box, sdim)

        # 检测溢出方向
        left_overflow = left_shift < 0    # [..., sdim] 左侧溢出标记，ref_box - box < 0
        right_overflow = right_shift > 0  # [..., sdim] 右侧溢出标记，ref_box - box > 0

        # 分步计算位移向量
        shift = np.zeros_like(left_shift)
        # 优先处理左侧溢出
        shift = np.where(left_overflow, left_shift, shift)
        # 左侧无溢出时处理右侧溢出
        shift = np.where(~left_overflow & right_overflow, right_shift, shift)

        # 应用位移
        return BoxNumpy._apply_shift(box, shift, sdim)

    @staticmethod
    def _into_box_by_shift(box: np.ndarray, ref_box: np.ndarray, sdim: int) -> np.ndarray:
        """确保 box 被 ref_box 覆盖（通过调换参数复用 cover 逻辑）"""
        # 调换 box 和 ref_box 顺序，计算 ref_box 到 box 的位移
        left_shift, right_shift = BoxNumpy._calc_axis_shift_vectors(ref_box, box, sdim)

        # 复用 cover 的溢出判断和位移计算
        left_overflow = left_shift < 0
        right_overflow = right_shift > 0

        shift = np.zeros_like(left_shift)
        shift = np.where(left_overflow, left_shift, shift)
        shift = np.where(~left_overflow & right_overflow, right_shift, shift)

        return BoxNumpy._apply_shift(box, shift, sdim)

    @staticmethod
    def _into_box_by_clip(box: np.ndarray, ref_box: np.ndarray, sdim: int) -> np.ndarray:
        """通过截断坐标将 box 强制放入 ref_box（直接修改原数组切片，避免 concatenate）"""
        # 切片 box 和 ref_box 的起点和终点的内存视图（无需拷贝）
        box_starts, box_ends = BoxNumpy._slice_by_sdim(box, sdim)  # 终点切片视图
        ref_starts, ref_ends = BoxNumpy._slice_by_sdim(ref_box, sdim)

        # 直接修改原数组的切片（向量化操作）
        np.maximum(box_starts, ref_starts, out=box_starts)  # 查找最大左侧值，并原地更新 box 起点
        np.minimum(box_ends, ref_ends, out=box_ends)        # 查找最小右侧值，并原地更新 box 终点

        return box  # 返回修改后的原数组（或副本，根据需求）

    @staticmethod
    def _into_shape_by_clip(box: np.ndarray, shape: np.ndarray, sdim: int) -> np.ndarray:
        # 1. 分割 box 的起点和终点坐标
        box_starts, box_ends = BoxNumpy._slice_by_sdim(box, sdim)
        # 2. 反转 shape 以匹配 box 的坐标轴顺序（例如 box 的坐标轴顺序为 (w, h)）
        ref_ends = shape[::-1] - 1  # (h, w) → (w, h)，适配 box 的坐标顺序，并减 1
        np.maximum(box_starts, 0, out=box_starts)
        np.minimum(box_ends, ref_ends, out=box_ends)
        return box

    @staticmethod
    def _map_to_box(box: np.ndarray, ref_box: np.ndarray, sdim: int) -> np.ndarray:
        """将 box 映射到 ref_box 的局部坐标系（原点为 ref_box 的起点）"""
        offset, _ = BoxNumpy._slice_by_sdim(ref_box, sdim)    # 参照框起点 [..., sdim]
        # 将 offset 平铺两次，映射到局部坐标系
        return box - np.tile(offset, 2)