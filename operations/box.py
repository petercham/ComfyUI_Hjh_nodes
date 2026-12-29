import numpy as np
import torch

from typing import Union, Tuple, List, Dict, Any

from ..utils.common_utils import OpsType

from ..backends.box_np import BoxNumpy
from ..backends.box_th import BoxTorch

from ..utils.logger import logger

'''
以下是操作 Bounding Box 数据的方法
'''
class OpsBox(OpsType):
    BOX_PYTHON_NATIVE_TYPES = (list, tuple)

    _torch_core = BoxTorch
    _numpy_core = BoxNumpy

    def __init__(self):
        pass
    @classmethod
    def validate(cls, box):
        """输入验证（简化版）"""
        if isinstance(box, cls.BOX_PYTHON_NATIVE_TYPES):
            # 将 list 或 tuple 类型且内部全部都是标量的 box 转换为 numpy 类型
            if all(isinstance(i, (int, float)) for i in box):
                box_arr = np.array(box)
            else:  # 否则提取第一个元素，判断是否是 BASE_TYPES 类型
                logger.warning("box is not a list or tuple of scalars, try to extract the `first` element.")
                box_arr = box[0]
        else:
            box_arr = box
        
        if not isinstance(box_arr, cls.BASE_TYPES):
            raise TypeError(f"The OpsBox class requires that a valid Bounding Box type must be numpy, torch. But box type: {type(box_arr)}")
        # 维度检查
        sdim = box_arr.shape[-1] // 2
        # logger.debug(f"OpsBox.validate: sdim: {sdim}")
        if sdim not in (2, 3):
            raise ValueError(f"The last dimension of the Bounding Box must be 4 (2d) or 6 (3d). But sdim: {sdim}")
        
        ndim = box_arr.ndim
        # logger.debug(f"OpsBox.validate: ndim: {ndim}")
        if ndim not in (1, 2):
            raise ValueError(f"The Bounding Box must be 1D or 2D. But ndim: {ndim}")
        return box_arr, ndim, sdim

    @classmethod
    def norm(cls, 
        box: Union[np.ndarray, torch.Tensor],  # 形状为 (..., sdim) 的归一化边界框数组/张量
        shape: Tuple[Union[int, float], ...],  # 结构为 (h, w) 或 (d, h, w) 的所在坐标系的形状
        dtype=None,  # 返回的边界框数组的类型，默认为输入的边界框数组的类型
        device=None,  # 统一设备参数，仅在 torch.Tensor 时才有效
        validity: Tuple[Union[np.ndarray, torch.Tensor], int, int]=None,  # (box, ndim, sdim)，用于跳过输入验证的元组
    ) -> Union[np.ndarray, torch.Tensor]:  # (..., sdim)，反归一化后的边界框数组/张量，形状与输入相同
        from .shape import OpsShape
        # 核心参数校验，并确定 dtype
        box, b_ndim, b_sdim = validity or cls.validate(box)
        shape, s_sdim = OpsShape.validate(shape)  # 校验形状的合法性和空间维度
        dtype = dtype or box.dtype
        sdim = min(b_sdim, s_sdim)  # 输入空间维度和形状空间维度取最小值
        # 统一输入参数的类型、维度
        box, shape_arr = cls.unify_inputs(box, shape, dtype=dtype, ndim=b_ndim, device=device)  # 按 box 的维度统一 shape

        # 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(box)
        return ops_core._norm(box, shape_arr, sdim=sdim)

    @classmethod
    def norm_to_box(cls, 
        box: Union[np.ndarray, torch.Tensor],  # 形状为 (..., sdim) 的归一化边界框数组/张量
        ref_box: Union[np.ndarray, torch.Tensor],  # 结构为 (h, w) 或 (d, h, w) 的所在坐标系的形状
        dtype=None,  # 返回的边界框数组的类型，默认为输入的边界框数组的类型
        device=None,  # 统一设备参数，仅在 torch.Tensor 时才有效
        validity: Tuple[Union[np.ndarray, torch.Tensor], int, int]=None,  # (box, ndim, sdim)，用于跳过输入验证的元组
    ) -> Union[np.ndarray, torch.Tensor]:  # (..., sdim)，反归一化后的边界框数组/张量，形状与输入相同
        from .shape import OpsShape
        # 核心参数校验，并确定 dtype
        box, b_ndim, b_sdim = validity or cls.validate(box)
        ref_box, r_ndim, r_sdim = cls.validate(ref_box)
        dtype = dtype or box.dtype
        ndim = max(b_ndim, r_ndim)  # 输入空间维度和形状空间维度取最大值
        sdim = min(b_sdim, r_sdim)  # 输入空间维度和形状空间维度取最小值
        # 统一输入参数的类型、维度
        box, ref_box = cls.unify_inputs(box, ref_box, dtype=dtype, ndim=ndim, device=device)  # 按 box 的维度统一 shape

        # 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(box)
        return ops_core._norm_to_box(box, ref_box, sdim=sdim)

    @classmethod
    def denorm(cls, 
        norm_box: Union[np.ndarray, torch.Tensor],  # 形状为 (..., sdim) 的归一化边界框数组/张量
        shape: Tuple[Union[int, float], ...],  # 结构为 (h, w) 或 (d, h, w) 的所在坐标系的形状
        dtype=None,  # 返回的边界框数组的类型，默认为输入的边界框数组的类型
        device=None,  # 统一设备参数，仅在 torch.Tensor 时才有效
        validity: Tuple[Union[np.ndarray, torch.Tensor], int, int]=None,  # (box, ndim, sdim)，用于跳过输入验证的元组
    ) -> Union[np.ndarray, torch.Tensor]:  # (..., sdim)，反归一化后的边界框数组/张量，形状与输入相同
        """ 将归一化的边界框反归一化回原始坐标 """
        from .shape import OpsShape
        # 核心参数校验，并确定 dtype
        norm_box, b_ndim, b_sdim = validity or cls.validate(norm_box)
        shape, s_sdim = OpsShape.validate(shape)  # 校验形状的合法性和空间维度
        dtype = dtype or norm_box.dtype
        sdim = min(b_sdim, s_sdim)  # 输入空间维度和形状空间维度取最小值
        # 统一输入参数的类型、维度
        norm_box, shape_arr = cls.unify_inputs(norm_box, shape, dtype=dtype, ndim=b_ndim, device=device)  # 按 norm_box 的维度统一 shape

        # 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(norm_box)
        return ops_core._denorm(norm_box, shape_arr, sdim=sdim)

    @classmethod
    def denorm_from_box(cls, 
        norm_box: Union[np.ndarray, torch.Tensor],  # 形状为 (..., sdim) 的归一化边界框数组/张量
        ref_box: Union[np.ndarray, torch.Tensor],  # 结构为 (h, w) 或 (d, h, w) 的所在坐标系的形状
        dtype=None,  # 返回的边界框数组的类型，默认为输入的边界框数组的类型
        device=None,  # 统一设备参数，仅在 torch.Tensor 时才有效
        validity: Tuple[Union[np.ndarray, torch.Tensor], int, int]=None,  # (norm_box, ndim, sdim)，用于跳过输入验证的元组
    ) -> Union[np.ndarray, torch.Tensor]:  # (..., sdim)，反归一化后的边界框数组/张量，形状与输入相同
        from .shape import OpsShape
        # 核心参数校验，并确定 dtype
        norm_box, b_ndim, b_sdim = validity or cls.validate(norm_box)
        ref_box, r_ndim, r_sdim = cls.validate(ref_box)
        dtype = dtype or norm_box.dtype
        ndim = max(b_ndim, r_ndim)  # 输入空间维度和形状空间维度取最大值
        sdim = min(b_sdim, r_sdim)  # 输入空间维度和形状空间维度取最小值
        # 统一输入参数的类型、维度
        norm_box, ref_box = cls.unify_inputs(norm_box, ref_box, dtype=dtype, ndim=ndim, device=device)  # 按 norm_box 的维度统一 shape

        # 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(norm_box)
        return ops_core._denorm_from_box(norm_box, ref_box, sdim=sdim)

    @classmethod
    def get_size(cls, box, integer=False, validity=None):
        box, ndim, sdim = validity or cls.validate(box)

        # 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(box)
        size = ops_core._size_by_se(box, sdim)
        return cls.convert(size, dtype="int") if integer else size

    @classmethod
    def to_shape(cls, box, integer=True, validity=None):
        box, ndim, sdim = validity or cls.validate(box)

        # 调用 get_size 方法
        size = cls.get_size(box, integer=integer, validity=(box, ndim, sdim))  # (w,h) or (w,h,d), array or tensor

        while ndim > 1:
            size = size[0]
            ndim -= 1

        return tuple(size[::-1]) # (w,h) or (w,h,d) -> (h,w) or (d,h,w)

    @classmethod
    def start_end_to_center_size(cls, box_se, dtype=None, validity=None):
        """
        将原点终点 xyxy/xyzxyz 型的边界框转换为中心尺寸 xywh/xyzwhd 型
        参数：
            box_se: 输入边界框，形状为 (4,) 或 (n,4)
                     支持类型：np.ndarray, torch.Tensor
        返回：
            xywh 格式的边界框，形状与输入一致
        异常：
            ValueError: 输入形状不合法时抛出
        """
        # 统一输入检查，转换，拆解
        # 输入验证与标准化
        box, ndim, sdim = validity or cls.validate(box_se)  # ndim 就是已验证为数组或张量的 box 的 ndim 属性，sdim 是末维长度，即坐标系空间维度。
        dtype = dtype or box.dtype
        box_se = cls.unify_inputs(box, dtype=dtype, ndim=2)  # (2D,) 或 (3D,) -> (1, 2D) 或 (1, 3D)

        # 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(box_se)
        box_cs = ops_core._se_to_cs(box_se, sdim)
        return box_cs[0] if ndim == 1 else box_cs

    @classmethod
    def start_end_to_start_size(cls, box_se, dtype=None, validity=None):
        """
        将原点终点 xyxy/xyzxyz 型的边界框转换为原点尺寸 x1y1wh/x1y1z1whd 型
        参数：
            box_se: 输入边界框，形状为 (4,) 或 (n,4)
                     支持类型：np.ndarray, torch.Tensor
        返回：
            xywh 格式的边界框，形状与输入一致
        异常：
            ValueError: 输入形状不合法时抛出
        """
        # 输入验证与标准化
        box, ndim, sdim = validity or cls.validate(box_se)  # ndim 就是已验证为数组或张量的 box 的 ndim 属性，sdim 是末维长度，即坐标系空间维度。
        dtype = dtype or box.dtype
        logger.debug(f"box: {box}, ndim: {ndim}, sdim: {sdim}; dtype: {dtype}.")
        box_se = cls.unify_inputs(box, dtype=dtype, ndim=2)  # (2D,) 或 (3D,) -> (1, 2D) 或 (1, 3D)
        logger.debug(f'box_se: {box_se}, shape: {box_se.shape}, dtype: {box_se.dtype}')

        # 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(box_se)
        box_ss = ops_core._se_to_ss(box_se, sdim)
        return box_ss[0] if ndim == 1 else box_ss

    @classmethod
    def into_box_by_deform(cls, box, ref_box, dtype=None, validity=None):
        """ 通过形变，将溢出参考框范围的边界框坐标移入。 """
        # 1. 输入验证
        box, b_ndim, b_sdim = validity or cls.validate(box)
        ref_box, r_ndim, r_sdim = cls.validate(ref_box)
        dtype = dtype or box.dtype
        ndim = max(b_ndim, r_ndim, 2)
        sdim = min(b_sdim, r_sdim)

        # 2. 数据准备
        box, ref_box = cls.unify_inputs(box, ref_box, dtype=dtype, ndim=ndim)

        # 3. 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(box)
        deformed_box = ops_core._into_box_by_deform(box, ref_box, sdim=sdim)
        return deformed_box if b_ndim != 1 else deformed_box[0]

    @classmethod
    def into_shape_by_deform(cls, box, shape, dtype=None, validity=None):
        """ 通过形变，将溢出参考形状范围的边界框坐标移入 """
        dtype = dtype or box.dtype
        from .shape import OpsShape
        ref_box = OpsShape.to_box(shape, dtype=dtype)
        return cls.into_box_by_deform(box, ref_box, dtype=dtype, validity=validity)

    @classmethod
    def get_center(cls, box, validity=None):
        """获取中心点坐标"""
        # 输入验证与预处理
        box, ndim, sdim = validity if validity is not None else cls.validate(box)

        # 统一接口智能分发
        ops_core = cls.get_ops_core(box)
        return ops_core._center_by_se(box, sdim=sdim)


    # 待 debug
    @classmethod
    def scale_by_coord(cls,
        box: Union[np.ndarray, torch.Tensor], # (N, 2D) 边界框数组，格式 [x1,y1,...,x2,y2,...]
        scale: Union[np.ndarray, torch.Tensor, Tuple[float, ...], List[float], int, float], # (1, D) 或 (N, D) 各维度缩放比例
        coord: Union[np.ndarray, torch.Tensor] = None, # (N, D) 缩放中心点坐标
        dtype: Union[np.dtype, torch.dtype] = None, # 运算精度参数
        validity: Tuple[Union[np.ndarray, torch.Tensor], int, int] = None, # 元组，(有效边界框，数据维度，空间维度)，减少重复验证
    ) -> Union[np.ndarray, torch.Tensor]:   # (N, 2D) 边界框数组，格式 [x1,y1,...,x2,y2,...]
        from .coord import OpsCoord
        box, b_ndim, b_sdim = validity or cls.validate(box)
        coord = coord if coord is not None else cls.get_center(box, validity=(box, b_ndim, b_sdim))
        coord, c_ndim, c_sdim = OpsCoord.validate(coord)  # 不能使用 box 的 validity
        
        # 强制统一数据维度，并转换为一致的数据类型
        dtype = dtype or box.dtype
        ndim = max(b_ndim, c_ndim, 2)
        # scale 是张量或数组，且维度大于 1 ，且最后一个维度大于 1 时，认为最后一维长度为空间维度
        if isinstance(scale, cls.BASE_TYPES) and scale.ndim > 0 and scale.shape[-1] > 1:
            sdim = min(b_sdim, c_sdim, scale.shape[-1])
        # scale 是列表或元组，且长度大于 1 时，认为长度为空间维度
        elif isinstance(scale, (list, tuple)):
            sdim = min(b_sdim, c_sdim, len(scale))
        else:  # scale 是标量或单一元素的容器时，不参考其空间维度
            sdim = min(b_sdim, c_sdim)
        box, scale, coord = cls.unify_inputs(box, scale, coord, dtype=dtype, ndim=ndim)
        logger.debug(f"box: {box}, coord: {coord}, scale: {scale}; sdim: {sdim}.")

        # 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(box)
        scaled_box = ops_core._scale_by_coord(box, scale, coord, sdim=sdim)

        return scaled_box

    @classmethod
    def scale_by_reference(cls,
        box: Union[np.ndarray, torch.Tensor], # (N, 2D) 边界框数组，格式 [x1,y1,...,x2,y2,...]
        ref_box: Union[np.ndarray, torch.Tensor], # (N, 2D) 参考边界框数组，格式 [x1,y1,...,x2,y2,...]
        coord:Union[np.ndarray, torch.Tensor] = None,
        dtype: np.dtype = None,
        validity: Tuple[Union[np.ndarray, torch.Tensor], int, int] = None,
    ) -> Union[np.ndarray, torch.Tensor]:
        """ 根据参考边界框的尺寸缩放边界框 """
        # 1. 验证输入参数
        from .coord import OpsCoord
        box, b_ndim, b_sdim = validity or cls.validate(box, validity) # 确保box是数组或张量，并获取边界框的数据维度和空间维度
        ref_box, r_ndim, r_sdim = cls.validate(ref_box) # 确保ref_box是数组或张量，并获取参考边界框的数据维度和空间维度
        coord = coord if coord is not None else cls.get_center(box, validity=(box, b_ndim, b_sdim)) # 如果没有提供对齐点坐标，则使用边界框的中心点作为对齐点坐标
        coord, c_ndim, c_sdim = OpsCoord.validate(coord) # 确保coord是数组或张量，并获取对齐点坐标的数据维度和空间维度
        dtype = dtype or ref_box.dtype
        ndim = max(b_ndim, r_ndim, c_ndim, 2)  # 获取最大数据维度，确保数据维度一致
        sdim = min(b_sdim, r_sdim, c_sdim)  # 获取最小空间维度，确保空间维度一致

        # 2. 强制统一所有参数的后端框架、数据维度和数据类型
        box, ref_box, coord = cls.unify_inputs(box, ref_box, coord, dtype=dtype, ndim=ndim)

        # 3. 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(box) # 获取box的框架
        cover_scale, contain_scale = ops_core._scales_by_reference(box, ref_box, sdim=sdim) # 计算最小覆盖及最大包含的缩放比例
        cover_scaled_box = ops_core._scale_by_coord(box, cover_scale, coord, sdim=sdim) # 根据最小覆盖的缩放比例缩放边界框
        contain_scaled_box = ops_core._scale_by_coord(box, contain_scale, coord, sdim=sdim) # 根据最大包含的缩放比例缩放边界框
        return cover_scaled_box, contain_scaled_box # 返回最小覆盖及最大包含的边界框


    @classmethod
    def shift_to_cover(
        cls,
        box: np.ndarray,        # (4,) or (b,4)
        ref_box: np.ndarray,    # (4,) or (b,4)
        coord: np.ndarray,      # (2,) or (b,2) 对齐点坐标
        dtype: np.dtype = np.float32
    ) -> np.ndarray:
        """平移边界框以覆盖参考框的公共方法"""
        # 输入维度统一
        box = box.astype(dtype)
        ref_box = ref_box.astype(dtype)
        coord = coord.astype(dtype)
        if box.ndim == 1:
            box = box.reshape(1, -1)
        if ref_box.ndim == 1:
            ref_box = ref_box.reshape(1, -1)
        if coord.ndim == 1:
            coord = coord.reshape(1, -1)
        
        # 提取坐标
        x1, y1, x2, y2 = box[:, 0], box[:, 1], box[:, 2], box[:, 3]
        rx1, ry1, rx2, ry2 = ref_box[:, 0], ref_box[:, 1], ref_box[:, 2], ref_box[:, 3]
        cx, cy = coord[:, 0], coord[:, 1]
        
        # 计算允许的平移范围
        dx_min = rx1 - x1
        dx_max = rx2 - x2
        dy_min = ry1 - y1
        dy_max = ry2 - y2
        
        # 计算最优平移量（保持对齐点不变的最小移动）
        dx = np.where(dx_min > 0, dx_min, np.where(dx_max < 0, dx_max, 0))
        dy = np.where(dy_min > 0, dy_min, np.where(dy_max < 0, dy_max, 0))
        
        # 应用平移
        new_x1 = x1 + dx
        new_y1 = y1 + dy
        new_x2 = x2 + dx
        new_y2 = y2 + dy
        
        return np.column_stack((new_x1, new_y1, new_x2, new_y2)).astype(dtype)

    @classmethod
    def align_by_coord(cls, box, coord, ref_coord, dtype=None, validity=None):
        """通过坐标偏移对齐边界框，仅处理前 sdim 个坐标维度（支持所有框架）"""
        # 1. 校验参数数据
        from .coord import OpsCoord
        box, b_ndim, b_sdim = validity or cls.validate(box)
        coord, c_ndim, c_sdim = OpsCoord.validate(coord)
        ref_coord, rc_ndim, rc_sdim = OpsCoord.validate(ref_coord)
        dtype = dtype or ref_coord.dtype
        ndim = max(2, b_ndim, c_ndim, rc_ndim)
        sdim = min(ndim, b_sdim, c_sdim, rc_sdim)

        # 2. 强制统一参数的后端框架、数据类型、数据维度
        box, coord, ref_coord = cls.unify_inputs(box, coord, ref_coord, dtype=dtype, ndim=ndim)

        # 3. 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(box)
        aligned_box = ops_core._align_by_coord(box, coord, ref_coord, sdim=sdim)
        return aligned_box


    @classmethod
    def calc_scales(
        cls,
        dst_box: Union[np.ndarray, torch.Tensor],
        ref_box: Union[np.ndarray, torch.Tensor],
        dtype: Union[type, torch.dtype] = None,
    ) -> Tuple[Any, Any]:
        """统一入口方法"""
        # 数据校验
        dst_box, d_ndim, d_sdim = OpsBox.validate(dst_box)
        ref_box, r_ndim, r_sdim = OpsBox.validate(ref_box)

        # 统一数据格式
        dtype = dtype or getattr(dst_box, 'dtype', None)
        ndim = max(d_ndim, r_ndim, 2)
        sdim = min(d_sdim, r_sdim)
        dst_box, ref_box = OpsBox.unify_inputs(dst_box, ref_box, dtype=dtype, ndim=ndim)

        # 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(dst_box)
        return ops_core._scales_by_reference(dst_box, ref_box, sdim=sdim)

    def get_vertices(cls,
        box: Union[np.ndarray, torch.Tensor],
        dtype: Union[np.dtype, torch.dtype] = None,
        validity: Tuple[Union[np.ndarray, torch.Tensor], int, int] = None,
    ) -> Union[np.ndarray, torch.Tensor]:
        """统一入口函数 (自动识别框架)"""
        # 校验基础参数
        box, ndim, sdim = validity or cls.validate(box)
        dtype = dtype or box.dtype
        box = cls.convert(box, dtype)

        # 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(box)
        return ops_core._get_vertices(box, dtype, sdim)

    @classmethod
    def align_by_shift(cls, 
        box: Union[np.ndarray, torch.Tensor],
        ref_box: Union[np.ndarray, torch.Tensor],
        dtype: Union[np.dtype, torch.dtype] = None,
        validity: Tuple[Union[np.ndarray, torch.Tensor], int, int] = None,
    ) -> Tuple[np.ndarray, torch.Tensor]:  # 返回最小距离的顶点对齐框，最大距离对齐框，平均距离对齐框
        """ 计算按与参考框对应位置的顶点配对前提下的最小距离对齐框，最大距离对齐框，平均距离（中心）对齐框"""
        # 校验基础参数
        box, ndim, sdim = validity or cls.validate(box)
        ref_box, ref_ndim, ref_sdim = cls.validate(ref_box)
        dtype = dtype or box.dtype
        ndim = max(ndim, ref_ndim, 2)
        sdim = min(sdim, ref_sdim)

        # 强制统一框架、数据类型、维度
        box, ref_box = cls.unify_inputs(box, ref_box, dtype, ndim=ndim)

        # 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(box)
        return ops_core._shift_to_vertex_align(box, ref_box, sdim)  # 返回最小距离的顶点对齐框，最大距离对齐框，平均距离（中心）对齐框

    @classmethod
    def cover_box_by_shift(cls, box, ref_box, coord=None, dtype=None, validity=None):
        """ 按参照坐标对齐，并根据需要缩放位移以覆盖参考框 """
        # 1. 校验参数数据
        from .coord import OpsCoord
        box, b_ndim, b_sdim = validity or cls.validate(box)
        ref_box, rb_ndim, rb_sdim = cls.validate(ref_box)
        coord = coord if coord is not None else cls.get_center(box, validity=(box, b_ndim, b_sdim))
        coord, c_ndim, c_sdim = OpsCoord.validate(coord)
        dtype = dtype or ref_box.dtype
        ndim = max(2, b_ndim, c_ndim, rb_ndim)
        sdim = min(b_sdim, c_sdim, rb_sdim)

        # 2. 强制统一参数的后端框架、数据类型、数据维度
        box, coord, ref_box = cls.unify_inputs(box, coord, ref_box, dtype=dtype, ndim=ndim)
        logger.debug(f'box: {box}, coord: {coord}, ref_box: {ref_box}')

        # 3. 调用运算核心
        ops_core = cls.get_ops_core(box)

        cover_scale, _ = ops_core._scales_by_reference(box, ref_box, sdim)  # 计算最小覆盖必须的各轴等比缩放比例 (..., 1) 形状
        logger.debug(f'cover_scale: {cover_scale}')
        scaled_box = ops_core._scale_by_coord(box, cover_scale, coord, sdim)  # 按参照坐标缩放，确保足够覆盖，如无需缩放则保持原状
        logger.debug(f'scaled_box: {scaled_box}')

        covered_box = ops_core._cover_box_by_shift(scaled_box, ref_box, sdim)  # 按最小平移实现覆盖，如果没有溢出则保持原状
        logger.debug(f'covered_box: {covered_box}')
        # map_ref_box = ops_core._map_to_box(ref_box, covered_box, sdim)  # 将参考框映射到覆盖框的局部坐标系
        return covered_box
    @classmethod
    def cover_shape_by_shift(cls, box, shape, coord=None, dtype=None, validity=None):
        """ 按参照坐标对齐，并根据需要缩放位移以覆盖参考框 """
        # 1. 校验参数数据
        from .shape import OpsShape
        from .coord import OpsCoord
        box, b_ndim, b_sdim = validity or cls.validate(box)
        ref_box = OpsShape.to_box(shape, dtype=dtype)  # 将 shape 转换为 ref_box
        ref_box, rb_ndim, rb_sdim = cls.validate(ref_box)
        coord = coord if coord is not None else cls.get_center(box, validity=(box, b_ndim, b_sdim))
        coord, c_ndim, c_sdim = OpsCoord.validate(coord)
        dtype = dtype or ref_box.dtype
        ndim = max(2, b_ndim, c_ndim, rb_ndim)
        sdim = min(ndim, b_sdim, c_sdim, rb_sdim)

        # 2. 强制统一参数的后端框架、数据类型、数据维度
        box, coord, ref_box = cls.unify_inputs(box, coord, ref_box, dtype=dtype, ndim=ndim)

        # 3. 调用运算核心
        ops_core = cls.get_ops_core(box)

        cover_scale, _ = ops_core._scales_by_reference(box, ref_box, sdim)  # 计算最小覆盖必须的各轴等比缩放比例 (..., 1) 形状
        scaled_box = ops_core._scale_by_coord(box, cover_scale, coord, sdim)  # 按参照坐标缩放，确保足够覆盖，如无需缩放则保持原状

        covered_box = ops_core._cover_box_by_shift(scaled_box, ref_box, sdim)  # 按最小平移实现覆盖，如果没有溢出则保持原状
        # map_ref_box = ops_core._map_to_box(ref_box, covered_box, sdim)  # 将参考框映射到覆盖框的局部坐标系
        return covered_box

    @classmethod
    def cover_box_by_coord_align(cls, box, coord, ref_box, ref_coord, dtype=None, validity=None):
        """ 按参照坐标对齐，并根据需要缩放位移以覆盖参考框 """
        # 1. 校验参数数据
        from .coord import OpsCoord
        box, b_ndim, b_sdim = validity or cls.validate(box)
        coord, c_ndim, c_sdim = OpsCoord.validate(coord)
        ref_box, rb_ndim, rb_sdim = validity or cls.validate(ref_box)
        ref_coord, rc_ndim, rc_sdim = OpsCoord.validate(ref_coord)
        dtype = dtype or ref_coord.dtype
        ndim = max(2, b_ndim, c_ndim, rb_ndim, rc_ndim)
        sdim = min(ndim, b_sdim, c_sdim, rb_sdim, rc_sdim)

        # 2. 强制统一参数的后端框架、数据类型、数据维度
        box, coord, ref_box, ref_coord = cls.unify_inputs(box, coord, ref_box, ref_coord, dtype=dtype, ndim=ndim)

        # 3. 调用运算核心
        ops_core = cls.get_ops_core(box)
        aligned_box = ops_core._align_by_coord(box, coord, ref_coord, sdim=sdim)  # 按参照坐标对齐

        cover_scale, _ = ops_core._scales_by_reference(aligned_box, ref_box, sdim)  # 计算最小覆盖必须的各轴等比缩放比例 (..., 1) 形状
        scaled_box = ops_core._scale_by_coord(aligned_box, cover_scale, ref_coord, sdim)  # 按参照坐标缩放，确保足够覆盖，如无需缩放则保持原状

        covered_box = ops_core._cover_box_by_shift(scaled_box, ref_box, sdim)  # 按最小平移实现覆盖，如果没有溢出则保持原状
        # map_ref_box = ops_core._map_to_box(ref_box, covered_box, sdim)  # 将参考框映射到覆盖框的局部坐标系
        return covered_box
    @classmethod
    def into_box_by_shift(cls, box, ref_box, coord=None, dtype=None, validity=None):
        """ 按参照坐标对齐，并根据需要缩放位移以包含于参考框 """
        # 1. 校验参数数据
        from .coord import OpsCoord
        box, b_ndim, b_sdim = validity or cls.validate(box)
        ref_box, rb_ndim, rb_sdim = cls.validate(ref_box)
        coord = coord if coord is not None else cls.get_center(box, validity=(box, b_ndim, b_sdim))
        coord, c_ndim, c_sdim = OpsCoord.validate(coord)
        dtype = dtype or ref_box.dtype
        ndim = max(2, b_ndim, c_ndim, rb_ndim)
        sdim = min(ndim, b_sdim, c_sdim, rb_sdim)

        # 2. 强制统一参数的后端框架、数据类型、数据维度
        box, coord, ref_box = cls.unify_inputs(box, coord, ref_box, dtype=dtype, ndim=ndim)

        # 3. 调用运算核心
        ops_core = cls.get_ops_core(box)

        _, contain_scale = ops_core._scales_by_reference(box, ref_box, sdim)  # 计算最小覆盖必须的各轴等比缩放比例 (..., 1) 形状
        scaled_box = ops_core._scale_by_coord(box, contain_scale, coord, sdim)  # 按参照坐标缩放，确保足够覆盖，如无需缩放则保持原状

        covered_box = ops_core._into_box_by_shift(scaled_box, ref_box, sdim)  # 按最小平移实现覆盖，如果没有溢出则保持原状
        # map_ref_box = ops_core._map_to_box(ref_box, covered_box, sdim)  # 将参考框映射到覆盖框的局部坐标系
        return covered_box
    @classmethod
    def into_shape_by_shift(cls, box, shape, coord=None, dtype=None, validity=None):
        """ 按参照坐标对齐，并根据需要缩放位移以包含于形状 """
        # 1. 校验参数数据
        from .shape import OpsShape
        from .coord import OpsCoord
        box, b_ndim, b_sdim = validity or cls.validate(box)
        dtype = dtype or box.dtype
        ref_box = OpsShape.to_box(shape, dtype=dtype)  # 将 shape 转换为 ref_box
        ref_box, rb_ndim, rb_sdim = cls.validate(ref_box)
        coord = coord if coord is not None else cls.get_center(box, validity=(box, b_ndim, b_sdim))
        coord, c_ndim, c_sdim = OpsCoord.validate(coord)
        ndim = max(2, b_ndim, c_ndim, rb_ndim)
        sdim = min(ndim, b_sdim, c_sdim, rb_sdim)

        # 2. 强制统一参数的后端框架、数据类型、数据维度
        box, coord, ref_box = cls.unify_inputs(box, coord, ref_box, dtype=dtype, ndim=ndim)
        logger.debug(f'box: {box}, coord: {coord}, ref_box: {ref_box}')

        # 3. 调用运算核心
        ops_core = cls.get_ops_core(box)

        _, contain_scale = ops_core._scales_by_reference(box, ref_box, sdim)  # 计算最小覆盖必须的各轴等比缩放比例 (..., 1) 形状
        logger.debug(f'contain_scale: {contain_scale}')
        scaled_box = ops_core._scale_by_coord(box, contain_scale, coord, sdim)  # 按参照坐标缩放，确保足够覆盖，如无需缩放则保持原状
        logger.debug(f'scaled_box: {scaled_box}')

        covered_box = ops_core._into_box_by_shift(scaled_box, ref_box, sdim)  # 按最小平移实现覆盖，如果没有溢出则保持原状
        # map_ref_box = ops_core._map_to_box(ref_box, covered_box, sdim)  # 将参考框映射到覆盖框的局部坐标系
        return covered_box

    @classmethod
    def map_to_box(cls, box, ref_box, dtype=None, validity=None):
        """将边界框映射到参考框的局部坐标系"""
        # 1. 校验基础参数
        box, ndim, sdim = validity or cls.validate(box)
        ref_box, ref_ndim, ref_sdim = cls.validate(ref_box)
        dtype = dtype or box.dtype
        ndim= max(ndim, ref_ndim, 2)
        sdim = max(sdim, ref_sdim, 2)

        # 2. 强制统一参数的后端框架、数据类型、数据维度
        box, ref_box = cls.unify_inputs(box, ref_box, dtype=dtype, ndim=ndim)

        # 3. 调用运算核心
        ops_core = cls.get_ops_core(box)
        return ops_core._map_to_box(box, ref_box, sdim)

    @classmethod
    def to_aspect(
        cls,
        box: Union[np.ndarray, torch.Tensor],
        aspect_ratio: Union[float, str] = 1.0,
        dtype: Union[np.dtype, torch.dtype] = None,
        device: Any = None,
        validity: Tuple[Union[np.ndarray, torch.Tensor], int, int] = None,
    ) -> Union[np.ndarray, torch.Tensor]:
        """
        将边界框调整为正方形（固定宽高比）
        
        参数:
            box: 原始边界框，格式 [x1, y1, x2, y2] 或 [x1, y1, z1, x2, y2, z2]
            aspect_ratio: 目标宽高比 (宽度/高度)，默认为1.0（正方形）
            dtype: 返回数据的类型，默认保持原始类型
            device: 目标设备（仅对torch有效）
            validity: 跳过验证的元组（box, ndim, sdim）
        
        返回:
            调整后的正方形边界框，格式与输入相同
        """
        # 1. 输入验证
        box_arr, ndim, sdim = validity or cls.validate(box)
        dtype = dtype or box_arr.dtype
        
        # 获取中心点（用于后续重新定位）
        center = cls.get_center(box_arr, validity=(box_arr, ndim, sdim))
        
        # 2. 获取当前尺寸
        w_axis = 0  # 宽度所在维度（x轴）
        h_axis = 1  # 高度所在维度（y轴）
        w = box_arr[..., sdim + w_axis] - box_arr[..., w_axis]
        h = box_arr[..., sdim + h_axis] - box_arr[..., h_axis]
        
        # 3. 计算新尺寸（取长边 + 应用宽高比）
        target_size = torch.max(w, h) if isinstance(box_arr, torch.Tensor) else \
                    np.maximum(w, h)
        
        # 应用目标宽高比
        target_w = target_size * aspect_ratio**0.5
        target_h = target_size / aspect_ratio**0.5
        
        # 4. 构建新的边界框（保持中心点不变）
        half_w = target_w / 2
        half_h = target_h / 2
        
        # 创建新的边界框（根据空间维度构建）
        new_box = []
        for axis in range(sdim):
            if axis == w_axis:
                # 宽度方向
                start = center[..., axis] - half_w
                end = center[..., axis] + half_w
            elif axis == h_axis:
                # 高度方向
                start = center[..., axis] - half_h
                end = center[..., axis] + half_h
            else:
                # 其他维度（如深度）保持不变
                start = box_arr[..., axis]
                end = box_arr[..., sdim + axis]
            
            new_box.append(start)
            new_box.append(end)
        
        # 5. 按框架合并结果
        result = torch.stack(new_box, dim=-1) if isinstance(box_arr, torch.Tensor) else \
            np.stack(new_box, axis=-1)
        
        # 6. 恢复原始维度
        if ndim == 1:
            result = result[0]
        
        return cls.convert(result, dtype=dtype, device=device)
        
def center_min_rect(box):
    """
    计算所有 box 区域的最小矩形包围框的中心点。

    参数:
    box (torch.Tensor): 形状为 (n, 4) 的 box 张量，格式为 (x1, y1, x2, y2)。

    返回:
    torch.Tensor: 包围框的中心点 (cx, cy)，形状为 (1, 2)。
    """
    min_x = torch.min(box[:, 0])
    min_y = torch.min(box[:, 1])
    max_x = torch.max(box[:, 2])
    max_y = torch.max(box[:, 3])
    center = torch.tensor([(min_x + max_x) / 2.0, (min_y + max_y) / 2.0], dtype=torch.float32).unsqueeze(0)
    return center

def center_mean(box):
    """
    计算多个 box 的共同中心点。

    参数:
    box_tensor (torch.Tensor): 形状为 (n, 4) 的 box 张量，格式为 (x1, y1, x2, y2)。

    返回:
    torch.Tensor: 共同中心点 (cx, cy)，形状为 (1, 2)。
    """
    centers = (box[:, :2] + box[:, 2:]) / 2.0
    mean_center = torch.mean(centers, dim=0).unsqueeze(0)
    return mean_center

def center_weight(box):
    """
    计算多个 box 的加权中心点，其中权重为每个 box 的面积。

    参数:
    box (torch.Tensor): 形状为 (n, 4) 的 box 张量，格式为 (x1, y1, x2, y2)。

    返回:
    torch.Tensor: 加权中心点 (cx, cy)，形状为 (1, 2)。
    """
    # 计算每个 box 的面积
    areas = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])

    # 计算每个 box 的中心点
    centers = (box[:, :2] + box[:, 2:]) / 2.0

    # 计算加权中心点
    weight_center = torch.sum(centers * areas.view(-1, 1), dim=0) / torch.sum(areas)
    return weight_center.unsqueeze(0)

def contain_box_by_center(box, center):
    """
    计算以给定坐标点为中心的边界框，该边界框能够包含所有 box。

    参数:
    box (torch.Tensor): 形状为 (n, 4) 的 box 张量，格式为 (x1, y1, x2, y2)。
    center (torch.Tensor): 形状为 (1, 2) 的中心点坐标。

    返回:
    torch.Tensor: 边界框的四至点 (x1, y1, x2, y2)，形状为 (1, 4)。
    """
    # 计算中心点与所有 box 的四至点的偏移量
    offset_x1 = center[0, 0] - box[:, 0]
    offset_y1 = center[0, 1] - box[:, 1]
    offset_x2 = box[:, 2] - center[0, 0]
    offset_y2 = box[:, 3] - center[0, 1]

    # 找到水平方向和垂直方向上的最大偏移值（绝对值）
    max_offset_x = torch.max(torch.abs(torch.cat((offset_x1, offset_x2))))
    max_offset_y = torch.max(torch.abs(torch.cat((offset_y1, offset_y2))))

    # 计算新的边界框
    x1 = center[0, 0] - max_offset_x
    y1 = center[0, 1] - max_offset_y
    x2 = center[0, 0] + max_offset_x
    y2 = center[0, 1] + max_offset_y

    # 返回调整后的边界框
    contained_box = torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32)
    return contained_box

# ratio 的部分应该分离出去，让业务提前处理好
def contain_box_by_pan_box(dst_box, ref_box, scale_threshold=None, dtype=None):
    """
    计算必要时通过平移 dst_box，以使其完整包含 ref_box。

    参数:
    dst_box: 形状为 (n, 4) 的 torch 张量，每个边界框的内部值为 x1, y1, x2, y2。
    ref_box: 形状为 (n, 4) 的 torch 张量，每个边界框的内部值为 x1, y1, x2, y2。
    scale_threshold: 可为 None，作用是在 dst_box 的宽高不足以包含 ref_box 时，按 scale_threshold 为 ref_box 的中心缩小阈值，缩放 ref_box 并找到合适的缩放比后包含。

    返回:
    new_box: 调整后的 dst_box，形状为 (n, 4) 的 torch 张量。
    """
    # 验证并解包 ref_box 和 dst_box
    dst_box, d_ndim, d_sdim = OpsBox.validate(dst_box)
    ref_box, r_ndim, r_sdim = OpsBox.validate(ref_box)

    if d_sdim != r_sdim:
        raise ValueError("dst_box 和 ref_box 的空间维度必须相同")
    
    if dtype is None:
        dtype = dst_box.dtype

    # 强制统一 dtype
    dst_box = OpsType.convert(dst_box, dtype=dtype)
    ref_box = OpsType.convert(ref_box, dtype=dtype)

    # 强制转为 2D ndim
    dst_box = dst_box[None, ...] if d_ndim == 1 else dst_box
    ref_box = ref_box[None, ...] if r_ndim == 1 else ref_box
    # 提取边界框坐标标量
    dst_x1, dst_y1, dst_x2, dst_y2 = dst_box[:, 0], dst_box[:, 1], dst_box[:, 2], dst_box[:, 3]
    ref_x1, ref_y1, ref_x2, ref_y2 = ref_box[:, 0], ref_box[:, 1], ref_box[:, 2], ref_box[:, 3]
    if d_sdim == 3:
        dst_z1, dst_z2 = dst_box[:, 4], dst_box[:, 5]
        ref_z1, ref_z2 = ref_box[:, 4], ref_box[:, 5]

    # 计算 ref_box 和 dst_box 的宽高
    dst_w = dst_x2 - dst_x1
    dst_h = dst_y2 - dst_y1
    ref_w = ref_x2 - ref_x1
    ref_h = ref_y2 - ref_y1
    if d_sdim == 3:
        dst_z = dst_z2 - dst_z1
        ref_z = ref_z2 - ref_z1

    # 检查 dst_box 是否足够包含 ref_box，如果不足够则计算缩放比例
    if (ref_w > dst_w).any() or (ref_h > dst_h).any():
        if scale_threshold is None:
            raise ValueError("dst_box 的宽高不足以包含 ref_box，且未提供缩小比例阈值。")

        # 计算缩放比例
        scale_width = dst_w / ref_w
        scale_height = dst_h / ref_h
        if isinstance(dst_box, torch.Tensor):
            scale = torch.min(scale_width, scale_height)
        elif isinstance(dst_box, np.ndarray):
            scale = np.minimum(scale_width, scale_height)
        else:
            raise TypeError("contain_box_by_pan_box 仅支持 numpy 或 torch 输入")

        # 检查缩放比例是否高于阈值
        if (scale >= scale_threshold).all():
            logger.warning(f"Box1 需要缩小，缩小比为 {scale}，符合阈值 {scale_threshold}。")
            # 应用缩放
            new_ref_w = ref_w * scale
            new_ref_h = ref_h * scale
            # 计算新的 ref_box 边界
            center_ref_x = (ref_x1 + ref_x2) / 2
            center_ref_y = (ref_y1 + ref_y2) / 2
            new_ref_x1 = center_ref_x - new_ref_w / 2
            new_ref_y1 = center_ref_y - new_ref_h / 2
            new_ref_x2 = center_ref_x + new_ref_w / 2
            new_ref_y2 = center_ref_y + new_ref_h / 2
            # 替换 ref_box 的坐标
            if isinstance(ref_box, torch.Tensor):
                ref_box = torch.stack([new_ref_x1, new_ref_y1, new_ref_x2, new_ref_y2], dim=1)
            elif isinstance(ref_box, np.ndarray):
                ref_box = np.array([new_ref_x1, new_ref_y1, new_ref_x2, new_ref_y2])
            else:
                raise TypeError("contain_box_by_pan_box 仅支持 numpy 或 torch 输入")
            ref_x1, ref_y1, ref_x2, ref_y2 = ref_box[:, 0], ref_box[:, 1], ref_box[:, 2], ref_box[:, 3]
        else:
            raise ValueError(f"Box2 的宽高不足以包含 Box1，需要缩小比为 {scale}，低于阈值 {scale_threshold}。")

    # 检查 ref_box 是否有溢出 dst_box 的情况，并记录溢出值
    logger.debug(f"ref_x1: {ref_x1}, ref_y1: {ref_y1}, ref_x2: {ref_x2}, ref_y2: {ref_y2}")
    logger.debug(f"dst_x1: {dst_x1}, dst_y1: {dst_y1}, dst_x2: {dst_x2}, dst_y2: {dst_y2}")
    if isinstance(dst_box, torch.Tensor):
        dx_left = torch.min(torch.zeros_like(dst_x1), ref_x1 - dst_x1)
    elif isinstance(dst_box, np.ndarray):
        dx_left = np.minimum(0, ref_x1 - dst_x1)
    else:
        raise TypeError("contain_box_by_pan_box 仅支持 numpy 或 torch 输入")
    if isinstance(dst_box, torch.Tensor):
        dy_top = torch.min(torch.zeros_like(dst_y1), ref_y1 - dst_y1)
    elif isinstance(dst_box, np.ndarray):
        dy_top = np.minimum(0, ref_y1 - dst_y1)
    else:
        raise TypeError("contain_box_by_pan_box 仅支持 numpy 或 torch 输入")
    if isinstance(dst_box, torch.Tensor):
        dx_right = torch.max(torch.zeros_like(dst_x2), ref_x2 - dst_x2)
    elif isinstance(dst_box, np.ndarray):
        dx_right = np.maximum(0, ref_x2 - dst_x2)
    else:
        raise TypeError("contain_box_by_pan_box 仅支持 numpy 或 torch 输入")
    if isinstance(dst_box, torch.Tensor):
        dy_bottom = torch.max(torch.zeros_like(dst_y2), ref_y2 - dst_y2)
    elif isinstance(dst_box, np.ndarray):
        dy_bottom = np.maximum(0, ref_y2 - dst_y2)
    else:
        raise TypeError("contain_box_by_pan_box 仅支持 numpy 或 torch 输入")

    # 计算偏移量
    dx = dx_left + dx_right
    dy = dy_top + dy_bottom

    # 偏移 dst_box 的四个顶点
    new_x1 = dst_x1 + dx
    new_y1 = dst_y1 + dy
    new_x2 = dst_x2 + dx
    new_y2 = dst_y2 + dy

    # 组装并返回新的边界框
    if isinstance(dst_box, torch.Tensor):
        new_box = torch.stack([new_x1, new_y1, new_x2, new_y2], dim=1)
    elif isinstance(dst_box, np.ndarray):
        new_box = np.stack([new_x1, new_y1, new_x2, new_y2], axis=1)
    else:
        raise TypeError("contain_box_by_pan_box 仅支持 numpy 或 torch 输入")
    return new_box \
         # if isinstance(dtype, torch.dtype) or dtype is None else OpsType.convert(new_box, dtype)