import numpy as np
import torch

from typing import Union, Tuple

from ..utils.common_utils import OpsType, calc_long_short_by_res_ratio, calc_int_multiple
from ..utils.logger import logger

from ..backends.shape_np import ShapeNumpy
from ..backends.shape_th import ShapeTorch


class OpsShape(OpsType):
    SHAPE_PYTHON_NATIVE_TYPES = (list, tuple)
    _numpy_core = ShapeNumpy
    _torch_core = ShapeTorch

    _min_unit = 1  # 可配置的最小对齐单位
    _max_unit = 1024

    @classmethod
    def _validate_unit(cls, unit: int):
        """统一校验unit参数"""
        if not isinstance(unit, int) or unit < cls._min_unit or unit > cls._max_unit:
            raise ValueError(f"Unit must be an integer between {cls._min_unit} and {cls._max_unit}")

    @classmethod
    def validate(cls, shape: object) -> Tuple[tuple, int]:
        """高性能形状校验方法，返回 (tuple格式形状, 空间维度数)."""
        # ---------------------- 快速类型校验 ----------------------
        if not isinstance(shape, (tuple, list, np.ndarray, torch.Tensor)):
            raise ValueError("Invalid input type")

        # ---------------------- 统一转换为 tuple ----------------------
        try:
            # 框架类型处理（确保一维展开）
            if isinstance(shape, (np.ndarray, torch.Tensor)):
                if hasattr(shape, "ndim") and shape.ndim != 1:  # 适用于 np.ndarray
                    raise ValueError
                elif hasattr(shape, "dim") and shape.dim() != 1:  # 适用于 torch.Tensor
                    raise ValueError
                shape = tuple(shape.tolist())  # 高效展开为 Python 列表再转 tuple
            else:
                shape = tuple(shape)  # list/tuple 直接转
        except:
            raise ValueError("Failed to convert shape to tuple")

        # ---------------------- 维度数量校验 ----------------------
        if (sdim := len(shape)) not in (2, 3):
            raise ValueError("Invalid spatial dimensions")

        # ---------------------- 数值校验（性能优化） ----------------------
        if any(not isinstance(d, (int, float)) or d <= 0 for d in shape):
            raise ValueError("Invalid dimension value")

        return shape, sdim

    @classmethod
    def to_box(cls, shape: Union[tuple, list], dtype, validity=None) -> Union[np.ndarray, torch.Tensor]:
        """
        将形状转换为原点-终点型边界框（终点坐标为形状值-1），直接基于原生Python类型操作，最后转换为目标框架
        """
        # 1. 校验输入形状返回空间维度为 2 或 3，并按dtype转换
        shape, sdim = validity or cls.validate(shape)  # 2 or 3
        shape_arr = cls.convert(shape, dtype)

        # 2. 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(shape_arr)
        logger.debug(f"Converting shape to box: {shape_arr}, sdim={sdim}, dtype={dtype}, ops_core: {ops_core}")
        return ops_core._to_box(shape_arr, sdim, dtype)

    @classmethod
    def to_bound_coord(cls, shape, dtype, validity=None):
        """ 将形状转换为边界坐标（各轴的最右侧坐标） """
        # 1. 校验输入形状返回空间维度为 2 或 3，并按dtype转换
        shape, sdim = validity or cls.validate(shape)  # 2 or 3
        shape_arr = cls.convert(shape, dtype)

        # 2. 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(shape_arr)
        return ops_core._shape_to_max_bound_coord(shape_arr, sdim, dtype)  # 这是 Base 类继承来的方法，所以方法名不是简单加_前缀

    @classmethod
    def to_axes_length(cls, shape, dtype, validity=None):
        """ 将形状转换为轴长度数组 """
        # 1. 校验输入形状返回空间维度为 2 或 3，并按dtype转换
        shape, sdim = validity or cls.validate(shape)  # 2 or 3
        shape_arr = cls.convert(shape, dtype)

        # 2. 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(shape_arr)
        return ops_core._shape_to_axes_length(shape_arr, sdim, dtype)  # 这是 Base 类继承来的方法，所以方法名不是简单加_前缀


    # region 基础对齐方法
    @classmethod
    def align_single(cls, value: int, unit: int = 32) -> int:
        """单边高度对齐"""
        cls._validate_unit(unit)
        floor, ceil, near = calc_int_multiple(value, unit)
        return (floor, ceil, near)

    @classmethod
    def align_floor(cls, shape: tuple, unit: int = 32) -> tuple:
        """双边向下对齐"""
        h, w = shape
        return (
            cls.align_single(h, unit)[0],
            cls.align_single(w, unit)[0]
        )

    @classmethod
    def align_ceil(cls, shape: tuple, unit: int = 32) -> tuple:
        """双边向上对齐"""
        h, w = shape
        return (
            cls.align_single(h, unit)[1],
            cls.align_single(w, unit)[1]
        )

    @classmethod
    def align_near(cls, shape: tuple, unit: int = 32) -> tuple:
        """双边最近对齐"""
        h, w = shape
        return (
            cls.align_single(h, unit)[2],
            cls.align_single(w, unit)[2]
        )
    # endregion

    # region 按比例计算
    @classmethod
    def contain_by_ratio(cls, shape: tuple, aspect_ratio, unit: int = 1) -> tuple:
        """包含模式计算"""
        cls._validate_unit(unit)
        cls.validate(shape)
        return cls._calc_shape_by_ratio(shape, aspect_ratio, unit, contain=True)

    @classmethod
    def cover_by_ratio(cls, shape: tuple, aspect_ratio, unit: int = 1) -> tuple:
        """覆盖模式计算"""
        cls._validate_unit(unit)
        cls.validate(shape)
        return cls._calc_shape_by_ratio(shape, aspect_ratio, unit, contain=False)

    @classmethod
    def _calc_shape_by_ratio(cls, shape: tuple, aspect_ratio: float, unit: int, contain: bool) -> tuple:
        """核心比例计算逻辑"""
        # 解析宽高比
        ratio = cls.parse_aspect_ratio(aspect_ratio)
        h, w = shape

        candidates = []

        # 方向一：固定高度计算宽度
        base_h_group = cls.align_single(h, unit)
        base_h = base_h_group[0] if contain else base_h_group[1]
        calc_w = base_h * ratio
        aligned_w_group = cls.align_single(int(calc_w), unit)
        aligned_w = aligned_w_group[0] if contain else aligned_w_group[1]
        if (contain and aligned_w <= w) or (not contain and aligned_w >= w):
            candidates.append( (base_h, aligned_w) )

        # 方向二：固定宽度计算高度
        base_w_group = cls.align_single(w, unit)
        base_w = base_w_group[0] if contain else base_w_group[1]
        calc_h = base_w / ratio
        aligned_h_group = cls.align_single(int(calc_h), unit)
        aligned_h = aligned_h_group[0] if contain else aligned_h_group[1]
        if (contain and aligned_h <= h) or (not contain and aligned_h >= h):
            candidates.append( (aligned_h, base_w) )

        # 选择最优解
        if not candidates:
            logger.warning("No valid candidates found, returning default")
            return (unit, unit) if contain else cls.align_up(shape, unit)

        key_func = lambda x: x[0] * x[1]
        return max(candidates, key=key_func) if contain else min(candidates, key=key_func)
    # endregion

    # region 按指定参考计算
    @classmethod
    def contain_by_reference(cls, shape: tuple, ref_shape: tuple, unit: int = 1) -> tuple:
        # 根据 ref_shape 计算宽高比
        cls._validate_unit(unit)
        cls.validate(shape)
        cls.validate(ref_shape)
        ratio = ref_shape[1] / ref_shape[0]
        """调用 _calc_shape_by_ratio 计算"""
        return cls._calc_shape_by_ratio(shape, ratio, unit, contain=True)

    @classmethod
    def cover_by_reference(cls, shape: tuple, ref_shape: tuple, unit: int = 1) -> tuple:
        # 根据 ref_shape 计算宽高比
        cls._validate_unit(unit)
        cls.validate(shape)
        cls.validate(ref_shape)
        ratio = ref_shape[1] / ref_shape[0]
        """调用 _calc_shape_by_ratio 计算"""
        return cls._calc_shape_by_ratio(shape, ratio, unit, contain=False)

    @classmethod
    def by_res_ratio(cls, resolution: int, aspect_ratio=None, ref_shape: Tuple[int, int] = None, orientation: str = None, unit=1) -> Tuple[int, int]:
        """
        根据目标分辨率、源图像形状和宽高比计算目标尺寸（仅支持 2D 形状，即 h,w 型 shape）。
        """
        # logger 所有输入参数
        logger.debug(f"OpsShape input args. Target resolution: {resolution}, aspect_ratio: {aspect_ratio}, ref_shape: {ref_shape}, orientation: {orientation}, unit: {unit}")
        cls._validate_unit(unit)
        resolution = cls.align_single(resolution, unit=1)[2] if isinstance(resolution, float) else resolution

        # 参数验证。orientation 无需验证，aspect_ratio 和 unit 在后续函数中会验证
        if ref_shape is None and aspect_ratio is None:
            raise ValueError("Source shape or Aspect ratio Parameters must be provided.")

        if ref_shape is None and orientation is None:
            raise ValueError("Source shape or Orientation Parameters must be provided.")

        if ref_shape is not None:
            ref_shape, _ = cls.validate(ref_shape)
            # 无论输入是 2D (h,w) 还是 3D (d,h,w)，均提取后两个维度
            source_height, source_width = ref_shape[-2:]

        # 如果没有指定 aspect_ratio，则验证 ref_shape 并使用源图像的宽高比
        if aspect_ratio is None:
            if source_height <= 0 or source_width <= 0:
                raise ValueError("Source height and width must be positive integers.")
            aspect_ratio = source_width / source_height
            logger.debug(f"Aspect ratio calculated from source shape: {aspect_ratio}")
        else:
            aspect_ratio = cls.parse_aspect_ratio(aspect_ratio)

        # 计算长边和短边
        long_side, short_side = calc_long_short_by_res_ratio(resolution, aspect_ratio, unit)
        logger.debug(f"Long side: {long_side}, Short side: {short_side}")

        # 计算目标宽度和高度。
        dst_shape = None
        # 如果指定了方向，则遵循指定
        if orientation is not None:
            orientation = orientation.lower()
            if "h" in orientation:
                dst_shape = (short_side, long_side)
            elif "v" in orientation:
                dst_shape = (long_side, short_side)
            logger.info(f"OpsShape by_res_ratio Output. Target shape: {dst_shape} by Orientation")

        # 如果没有指定方向，则根据源图像的方向确定
        if dst_shape is None:
            if source_width >= source_height:
                dst_shape = (short_side, long_side)
            else:
                dst_shape = (long_side, short_side)
            logger.info(f"OpsShape by_res_ratio Output. Target shape: {dst_shape} by Reference shape")

        # 返回目标形状
        return dst_shape
    # endregion

    # region 辅助方法
    @staticmethod
    def parse_aspect_ratio(ratio) -> float:
        """解析宽高比（兼容字符串和数值）"""
        if isinstance(ratio, str):
            if ':' not in ratio:
                raise ValueError("Invalid aspect ratio format, use 'width:height'")
            parts = ratio.split(':')
            if len(parts) != 2:
                raise ValueError("Aspect ratio must have exactly two parts")
            try:
                w = float(parts[0])
                h = float(parts[1])
            except ValueError:
                raise ValueError("Aspect ratio parts must be numeric")

            if w <= 0 or h <= 0:
                raise ValueError("Aspect ratio values must be positive")
            return w / h

        try:
            ratio = float(ratio)
            if ratio <= 0:
                raise ValueError("Aspect ratio must be positive")
            return ratio
        except (TypeError, ValueError):
            raise ValueError("Invalid aspect ratio type, must be string or number")
    # endregion

    @classmethod
    def get_box_by_coord_align(cls,
        shape: tuple,
        coord: Union[np.ndarray, torch.Tensor],
        ref_coord: Union[np.ndarray, torch.Tensor],
        dtype: Union[np.dtype, torch.dtype] = np.float32,
        validity: int = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        计算一个形状基于参考坐标对齐映射到另一个参考坐标系中的边界框

        参数:
        - shape: tuple[int], 目标形状的尺寸，如 (D, H, W) 或 (H, W)
        - coord: torch.Tensor of shape (N, D), 目标形状内的对齐点坐标
        - ref_coord: torch.Tensor of shape (N, D) 或 (1, D), 参考坐标系中的对齐点

        返回:
        - torch.Tensor of shape (N, 2D), 目标形状在参考坐标系中的边界框，各维度起点和终点依次排列
        """
        from .coord import OpsCoord
        # 1. 校验基础数据及核心数据
        shape, s_sdim = validity or cls.validate(shape)
        coord, c_ndim, c_sdim = OpsCoord.validate(coord)
        ref_coord, rc_ndim, rc_sdim = OpsCoord.validate(ref_coord)

        dtype = dtype or coord.dtype
        ndim = max(2, c_ndim, rc_ndim)
        sdim = min(s_sdim, c_sdim, rc_sdim)

        # 将形状转为 box
        box = cls.to_box(shape, dtype)

        # 强制统一参数后端框架、数据类型和数据维度
        logger.debug(f"box: {box}, coord: {coord}, ref_coord: {ref_coord}, dtype: {dtype}, ndim: {ndim}")
        box, coord, ref_coord = cls.unify_inputs(box, coord, ref_coord, dtype=dtype, ndim=ndim)

        # 调用 OpsBox 相关方法的运算核心
        from .box import OpsBox
        ops_box_core = OpsBox.get_ops_core(box)
        aligned_box = ops_box_core._align_by_coord(box, coord, ref_coord, sdim)
        return aligned_box  # (N, D)

    @classmethod
    def cover_box_by_coord_align(cls,
        shape: tuple,
        coord: Union[np.ndarray, torch.Tensor],
        ref_coord: Union[np.ndarray, torch.Tensor],
        ref_box: Union[np.ndarray, torch.Tensor],
        dtype: Union[np.dtype, torch.dtype],
        validity: int = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        动态维度版覆盖框计算
        
        参数说明:
        - shape: 目标空间各维度尺寸（D, H, W）或（H, W）等
        - coord: 目标坐标系中的定位点 (N, D)
        - ref_coord: 参考坐标系中的对应点 (N, D)
        - ref_box: 参考坐标系中的边界框 (N, 2D)
        
        返回:
        - align_box: 对齐后的基准框 (N, 2D)
        - cover_box: 覆盖参考框的最终框 (N, 2D)
        """
        from .box import OpsBox
        from .coord import OpsCoord

        # 步骤1：校验基础数据和核心数据，其他参数交给 map 方法校验
        shape, sdim = validity or cls.validate(shape)

        # 步骤2：计算初始对齐框
        aligned_box = cls.get_box_by_coord_align(shape, coord, ref_coord, dtype, validity=(shape, sdim))

        # 步骤3：调用 OpsBox.cover_box_by_coord_align 计算覆盖框
        covered_box = OpsBox.cover_box_by_coord_align(aligned_box, coord, ref_box, ref_coord, dtype=dtype, validity=(shape, sdim))

        return covered_box