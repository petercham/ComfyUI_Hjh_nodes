import numpy as np
import torch

from typing import List, Optional, Tuple, Union

from ..utils.common_utils import OpsType

from ..backends.coord_np import CoordNumpy
from ..backends.coord_th import CoordTorch

from ..utils.logger import logger

class OpsCoord(OpsType):
    COORD_PYTHON_NATIVE_TYPES = (list, tuple)

    _torch_core = CoordTorch
    _numpy_core = CoordNumpy

    def __init__(self):
        pass

    # -------------------- 公共接口 --------------------
    @classmethod
    def validate(cls, coord):
        """输入验证（简化版）"""
        if isinstance(coord, cls.COORD_PYTHON_NATIVE_TYPES):
            # 将 list 或 tuple 类型且内部全部都是标量的 coord 转换为 numpy 类型
            if all(isinstance(i, (int, float)) for i in coord):
                coord_arr = np.array(coord)
            else:  # 否则提取第一个元素，判断是否是 BASE_TYPES 类型
                logger.warning("box is not a list or tuple of scalars, try to extract the `first` element.")
                coord_arr = coord[0]
        else:
            coord_arr = coord

        if not isinstance(coord_arr, (np.ndarray, torch.Tensor)):
            raise TypeError("输入必须是ndarray")
        # 维度检查
        sdim = coord_arr.shape[-1]
        if sdim not in (2, 3):
            raise ValueError("The last dimension of the coordinate must be 2 or 3")

        ndim = coord_arr.ndim
        # 返回处理后的坐标和维度
        return coord_arr, ndim, sdim

    @classmethod
    def norm(cls, coord, shape, dtype=None, validity=None):
        """归一化入口 (保持原始API)"""
        # 1. 输入验证
        from .shape import OpsShape
        coord, c_ndim, c_sdim = validity or cls.validate(coord)
        shape, s_sdim = OpsShape.validate(shape)
        dtype = dtype or coord.dtype
        ndim = max(c_ndim, 2)
        sdim = min(c_sdim, s_sdim)

        # 2. 强制统一输入参数的后端框架、数据类型、数据维度
        coord, shape = cls.unify_inputs(coord, shape, dtype=dtype, ndim=ndim)

        # 3. 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(coord)
        return ops_core._norm(coord, shape, sdim=sdim)
    
    @classmethod
    def norm_to_box(cls, coord, box, dtype=None, validity=None):
        """归一化到指定框 (保持原始API)"""
        # 1. 输入验证
        from .box import OpsBox
        coord, c_ndim, c_sdim = validity or cls.validate(coord)
        box, b_ndim, b_sdim = OpsBox.validate(box)
        dtype = dtype or coord.dtype
        ndim = max(c_ndim, b_ndim, 2)
        sdim = min(c_sdim, b_sdim)

        # 2. 强制统一输入参数的后端框架、数据类型、数据维度
        coord, box = cls.unify_inputs(coord, box, dtype=dtype, ndim=ndim)

        # 3. 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(coord)
        return ops_core._norm_to_box(coord, box, sdim=sdim)

    @classmethod
    def denorm(cls, coord, shape, dtype=None, validity=None):
        """反归一化入口"""
        # 1. 输入验证
        from .shape import OpsShape
        coord, c_ndim, c_sdim = validity or cls.validate(coord)
        shape, s_sdim = OpsShape.validate(shape)
        dtype = dtype or coord.dtype
        ndim = max(c_ndim, 2)
        sdim = min(c_sdim, s_sdim)

        # 2. 强制统一输入参数的后端框架、数据类型、数据维度
        coord, shape = cls.unify_inputs(coord, shape, dtype=dtype, ndim=ndim)

        # 3. 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(coord)
        logger.debug(f"denorm_from_box coord: {coord}, shape: {shape}, sdim: {sdim}")
        return ops_core._denorm(coord, shape, sdim=sdim)
    
    @classmethod
    def denorm_from_box(cls, coord, box, dtype=None, validity=None):
        """反归一化到指定框"""
        # 1. 输入验证
        from .box import OpsBox
        coord, c_ndim, c_sdim = validity or cls.validate(coord)
        box, b_ndim, b_sdim = OpsBox.validate(box)
        dtype = dtype or coord.dtype
        ndim = max(c_ndim, b_ndim, 2)
        sdim = min(c_sdim, b_sdim)

        # 2. 强制统一输入参数的后端框架、数据类型、数据维度
        coord, box = cls.unify_inputs(coord, box, dtype=dtype, ndim=ndim)

        # 3. 接口方法统一按框架自动分发
        ops_core = cls.get_ops_core(coord)
        return ops_core._denorm_from_box(coord, box, sdim=sdim)
