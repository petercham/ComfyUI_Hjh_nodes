# Copyright 2025 Chen He, OperationsVision
# MIT License
#
# 来源注释（P2-B 本地化）：本模块按上游 OperationsVision 的 `api/math.py`
# （OpsMath 接口层）+ `backends/{numpy,torch}/math.py`（后端实现）的语义
# 重写，仅保留本仓实测用到的四方法子集：clamp / adaptive_mapping /
# linear_mapping / get_range。不引入 numba / dispatcher / logger-profiling，
# 仅依赖 stdlib + numpy + torch；不支持 tf.Tensor（显式抛 TypeError）。
# 上游快照证据见回流件 .workbuddy/handoff/2026-12-26-p2b-return.md。

import math
from typing import Optional, Tuple

import numpy as np
import torch


# 预定义范围缓存（与上游 api/math.py _RANGE_CACHE 逐条一致，不做修正：
# float32/float64 等浮点 dtype 名不在表中，get_range 返回 (None, None)）。
_RANGE_CACHE = {
    "bool": (0, 1),
    "int8": (-128.0, 127.0),
    "int16": (-32768.0, 32767.0),
    "int24": (-8388608.0, 8388607.0),
    "int32": (-2147483648.0, 2147483647.0),
    "int64": (-9223372036854775808.0, 9223372036854775807.0),
    "uint8": (0.0, 255.0),
    "uint16": (0.0, 65535.0),
    "uint32": (0.0, 4294967295.0),
    "uint64": (0.0, 18446744073709551615.0),
    "byte": (0.0, 255.0),
    "ubyte": (0.0, 255.0),
    "short": (-32768.0, 32767.0),
    "long": (-9223372036854775808.0, 9223372036854775807.0),
    "int": (-9223372036854775808.0, 9223372036854775807.0),
    "uint": (0.0, 18446744073709551615.0),
    "positive_int8": (1.0, 127.0),
    "positive_int16": (1.0, 32767.0),
    "positive_int32": (1.0, 2147483647.0),
    "positive_int64": (1.0, 9223372036854775807.0),
    "unit": (1.0, 1024.0),
    "side": (10.0, 16384.0),
    "resolution": (16384.0, 33177600.0),
    "prob": (0.0, 1.0),
    "pixel": (0.0, 1.0),
    "sample": (-1.0, 1.0),
    "temperature": (-1.0, 4.0),
    "imu": (-math.pi, math.pi),
    "positive_float16": (0.0, 65535.0),
    "positive_float32": (1e-38, 3.4e38),
}

_UNIT = _RANGE_CACHE["unit"]
_PROB = _RANGE_CACHE["prob"]
_RESOLUTION = _RANGE_CACHE["resolution"]


def _get_dtype_core(dtype_name: str) -> str:
    """与上游 OpsMath._get_dtype_core 一致：小写、取 '.' 后段、去 '_'。"""
    dtype_part = dtype_name.split(".", 1)[1] if "." in dtype_name else dtype_name
    return dtype_part.lower().replace("_", "")


def _calc_sym_diff_numpy(min_val: float, max_val: float, overflow: float = 0.05) -> float:
    src_range = max_val - min_val
    return overflow * (abs(min_val) if src_range == 0 else src_range)


def _calc_sym_diff_torch(min_val: float, max_val: float, overflow: float = 0.05) -> float:
    src_range = max_val - min_val
    if abs(src_range) < 1e-9:
        return overflow * abs(min_val) if abs(min_val) > 1e-9 else overflow
    return overflow * src_range


def _check_overflow_numpy(data_min, data_max, valid_min, valid_max, sym_diff):
    min_allowed = valid_min - sym_diff
    max_allowed = valid_max + sym_diff
    if data_max > max_allowed:
        msg = ("Source data Upper limit exceeds the allowed range: Actual maximum value "
               + str(data_max) + " > Allowed maximum value " + str(max_allowed)
               + " (valid_max=" + str(valid_max) + ", Overflow amplitude=" + str(sym_diff) + ")")
        raise ValueError(msg)
    if data_min < min_allowed:
        msg = ("Source data Lower limit exceeds allowed range: Actual minimum value "
               + str(data_min) + " < Allowed minimum value " + str(min_allowed)
               + " (valid_min=" + str(valid_min) + ", Overflow amplitude=" + str(sym_diff) + ")")
        raise ValueError(msg)


def _check_overflow_torch(data_min, data_max, src_min, src_max, sym_diff):
    min_allowed = src_min - sym_diff
    max_allowed = src_max + sym_diff
    if data_max > max_allowed:
        raise ValueError(
            "Source data Upper limit exceeds the allowed range: Actual maximum value {:.4f} > "
            "Allowed maximum value {:.4f}(src_max={:.4f}, Overflow amplitude={:.4f})".format(
                data_max, max_allowed, src_max, sym_diff))
    if data_min < min_allowed:
        raise ValueError(
            "Source data Lower limit exceeds allowed range: Actual minimum value {:.4f} < "
            "Allowed minimum value {:.4f}(src_min={:.4f}, Overflow amplitude={:.4f})".format(
                data_min, min_allowed, src_min, sym_diff))


def _linear_mapping_numpy(data, src_min, src_max, dst_min, dst_max, dst_is_integer, overflow=0.15):
    """复刻 backends/numpy/math.py:linear_mapping + _linear_mapper。"""
    if src_min > src_max:
        raise ValueError("Invalid source range: src_min (" + str(src_min) + ") > src_max (" + str(src_max) + ")")
    if dst_min > dst_max:
        raise ValueError("Invalid destination range: dst_min (" + str(dst_min) + ") > dst_max (" + str(dst_max) + ")")
    sym_diff = _calc_sym_diff_numpy(src_min, src_max, overflow=overflow)
    _check_overflow_numpy(np.min(data.ravel()), np.max(data.ravel()), src_min, src_max, sym_diff)

    data = data.astype(np.float32)
    from_range_val = src_max - src_min
    if np.isclose(from_range_val, 0, atol=1e-9):
        # 常量映射：保持输入 dtype（此处已统一为 float32），填 dst_min。
        return np.full_like(data, dst_min, dtype=data.dtype)
    scale = (dst_max - dst_min) / from_range_val
    offset = dst_min - src_min * scale
    clamped = np.clip(data, src_min, src_max)
    transformed = clamped * scale + offset
    if dst_is_integer:
        rounded = np.round(transformed)
        return np.clip(rounded, dst_min, dst_max).astype(np.float32)
    return np.clip(transformed, dst_min, dst_max).astype(np.float32)


def _linear_mapping_torch(data, src_min, src_max, dst_min, dst_max, dst_is_integer, overflow=0.15):
    """复刻 backends/torch/math.py:linear_mapping + _get_mapper_params + mapper。"""
    if src_min > src_max:
        raise ValueError(f"Invalid source range: src_min ({src_min}) > src_max ({src_max})")
    if dst_min > dst_max:
        raise ValueError(f"Invalid destination range: dst_min ({dst_min}) > dst_max ({dst_max})")
    sym_diff = _calc_sym_diff_torch(src_min, src_max, overflow=overflow)
    _check_overflow_torch(torch.min(data).item(), torch.max(data).item(), src_min, src_max, sym_diff)

    from_range_val = src_max - src_min
    if torch.isclose(torch.tensor(from_range_val, dtype=torch.float32),
                     torch.tensor(0.0, dtype=torch.float32), atol=1e-9):
        if dst_is_integer:
            return torch.full_like(data, dst_min, dtype=torch.int64)
        return torch.full_like(data, dst_min, dtype=torch.float32)

    scale_tensor = torch.tensor((dst_max - dst_min) / from_range_val, dtype=torch.float32)
    offset_tensor = torch.tensor(dst_min - src_min * ((dst_max - dst_min) / from_range_val),
                                 dtype=torch.float32)
    clamped = torch.clamp(data, min=src_min, max=src_max)
    transformed = clamped * scale_tensor + offset_tensor
    if dst_is_integer:
        return torch.clamp(torch.round(transformed), min=dst_min, max=dst_max)
    return torch.clamp(transformed, min=dst_min, max=dst_max)


def _backend_of(data):
    """按数据框架判定后端；tf.Tensor 显式拒绝。"""
    if isinstance(data, torch.Tensor):
        return "torch"
    if isinstance(data, (np.ndarray, np.generic)):
        return "numpy"
    module = type(data).__module__ or ""
    if module.startswith("tensorflow"):
        raise TypeError(f"ops_math 不支持 tf.Tensor 输入: {type(data)!r}")
    raise TypeError(f"ops_math 不支持的数据类型: {type(data)!r}")


class OpsMath:
    """本地 OpsMath 子集：clamp / adaptive_mapping / linear_mapping / get_range。

    方法签名与上游 `custom_nodes.opvision.Math` 一致，调用方无需改动。
    """

    @classmethod
    def get_range(cls, name: str) -> Tuple:
        """根据名称获取范围；未知名返回 (None, None)（与上游一致，不抛错）。"""
        if name == "unit":
            return _UNIT
        if name == "pixel" or name == "prob":
            return _PROB
        if name == "resolution":
            return _RESOLUTION
        core_name = _get_dtype_core(name)
        if core_name in _RANGE_CACHE:
            return _RANGE_CACHE[core_name]
        return None, None

    @classmethod
    def clamp(cls, data, min, max):
        """数值范围钳制：torch 走 torch.clamp，numpy/标量走 np.clip。"""
        if isinstance(data, torch.Tensor):
            return torch.clamp(data, min, max)
        if isinstance(data, (np.ndarray, np.generic, int, float)):
            return np.clip(data, min, max)
        module = type(data).__module__ or ""
        if module.startswith("tensorflow"):
            raise TypeError(f"ops_math 不支持 tf.Tensor 输入: {type(data)!r}")
        raise TypeError(f"ops_math.clamp 不支持的数据类型: {type(data)!r}")

    @classmethod
    def linear_mapping(cls, data, *, src_range_name, dst_range_name,
                       dst_is_integer: Optional[bool] = None):
        """跨范围线性映射（接口层语义与上游 api/math.py 一致）。"""
        if src_range_name == dst_range_name:
            return data
        src_valid_min, src_valid_max = cls.get_range(src_range_name)
        dst_valid_min, dst_valid_max = cls.get_range(dst_range_name)
        if dst_is_integer is None:
            dst_is_integer = dst_range_name.startswith(
                ("uint", "int", "u", "i", "byte", "short", "long"))
        backend = _backend_of(data)
        impl = _linear_mapping_torch if backend == "torch" else _linear_mapping_numpy
        return impl(data, src_valid_min, src_valid_max, dst_valid_min, dst_valid_max,
                    dst_is_integer)

    @classmethod
    def adaptive_mapping(cls, data, ref_data, *, ref_range_name, dst_range_name,
                         dst_is_integer: Optional[bool] = None):
        """两段式自适应映射：ref 先映射到目标理论范围，再把 data 映射到
        mapped_ref 的实际范围。溢出阈值 0.15，超限抛 ValueError。"""
        valid_min, valid_max = cls.get_range(dst_range_name)
        ref_valid_min, ref_valid_max = cls.get_range(ref_range_name)
        if dst_is_integer is None:
            dst_is_integer = dst_range_name.startswith(
                ("uint", "int", "u", "i", "byte", "short", "long"))
        backend = _backend_of(data)
        if backend != _backend_of(ref_data):
            raise TypeError("adaptive_mapping 的 data 与 ref_data 后端不一致")
        if backend == "torch":
            mapped_ref = _linear_mapping_torch(ref_data, ref_valid_min, ref_valid_max,
                                               valid_min, valid_max, dst_is_integer)
            data_min, data_max = torch.min(data).item(), torch.max(data).item()
            mapped_ref_min = torch.min(mapped_ref).item()
            mapped_ref_max = torch.max(mapped_ref).item()
            return _linear_mapping_torch(data, data_min, data_max,
                                         mapped_ref_min, mapped_ref_max, dst_is_integer)
        mapped_ref = _linear_mapping_numpy(ref_data, ref_valid_min, ref_valid_max,
                                           valid_min, valid_max, dst_is_integer)
        data_min, data_max = np.min(data.ravel()), np.max(data.ravel())
        mapped_ref_min, mapped_ref_max = np.min(mapped_ref.ravel()), np.max(mapped_ref.ravel())
        return _linear_mapping_numpy(data, data_min, data_max,
                                     mapped_ref_min, mapped_ref_max, dst_is_integer)
