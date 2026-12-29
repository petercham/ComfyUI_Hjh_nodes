# Copyright 2025 Chen He, OperationsVision
# MIT License
#
# 来源注释（P2-C 本地化）：本模块按上游 OperationsVision 的 `api/type.py`
# （OpsType 接口层）的语义重写，仅保留本仓实测用到的八个方法子集：
# convert / unify_inputs / specify_ndim / get_dtype_name / is_float_dtype /
# is_int_dtype / is_bool_dtype / get_framework_name。不引入 dispatcher /
# numba / logger-profiling，仅依赖 stdlib + numpy + torch；tf.Tensor 输入
# 显式抛 TypeError。上游快照证据见回流件
# .workbuddy/handoff/2026-12-26-p2c-return.md。
#
# normalize 语义表（本票钉死，与上游存在有意分歧处已标注）：
#   - normalize in (None, False)：纯 cast，无缩放（框架换型除外）。
#   - normalize is True：int↔int 按类型理论全范围线性映射（保留上游存活
#     行为，如 uint8→int16：0→-32768、255→32767）；int↔float 按固定范围
#     pixel 模式（无符号 int [0, max] ↔ [0.0, 1.0] 用 /max 与 round(x*max)；
#     有符号 int [-2^(n-1), 2^(n-1)-1] ↔ [-1.0, 1.0]）；float↔float 纯 cast
#     无缩放。这是修复上游涉浮点对崩溃（get_range('float32'/'float64')
#     返回 (None, None) → linear_mapping 抛 TypeError）的有意修复，与 OP-2
#     `_convert_pixel` 地基一致。
#   - normalize == "pixel"：同上固定范围 pixel 映射（int↔int 走全范围拉伸）。
#   - normalize == "force"：任意数值对按类型理论范围全范围线性映射。
#   - normalize == "sample"：纯 cast，无缩放。
#   - 同名 dtype 短路：src/dst dtype 相同且框架相同时置 normalize=False 并
#     可提前返回（复刻上游 api/type.py:497-507 行为）。

from typing import Any, Optional, Tuple

import numpy as np
import torch


class OpsType:
    """跨框架数据类型转换中枢（本地 P2-C 子集：numpy + torch 双框架）"""

    NATIVE_TYPES = (int, float, bool, list, tuple)

    # 框架标识常量（顺序与上游 FRAMEWORK_ORDER 一致）
    FRAMEWORK_ORDER = ('numpy', 'torch', 'tensorflow')
    FRAMEWORK_ALIAS = {
        'np': 'numpy',
        'numpy': 'numpy',
        'th': 'torch',
        'torch': 'torch',
        'tf': 'tensorflow',
        'tensorflow': 'tensorflow'
    }

    # 数据类型映射表（FRAMEWORK_ORDER 顺序；torch 无 uint16/32/64）
    DTYPE_MAPPING = {
        'float16': ('float16', 'float16', 'float16'),
        'float32': ('float32', 'float32', 'float32'),
        'float64': ('float64', 'float64', 'float64'),
        'int8': ('int8', 'int8', 'int8'),
        'int16': ('int16', 'int16', 'int16'),
        'int32': ('int32', 'int32', 'int32'),
        'int64': ('int64', 'int64', 'int64'),
        'uint8': ('uint8', 'uint8', 'uint8'),
        'uint16': ('uint16', None, 'uint16'),
        'uint32': ('uint32', None, 'uint32'),
        'uint64': ('uint64', None, 'uint64'),
        'bool': ('bool_', 'bool', 'bool'),
        'complex64': ('complex64', 'complex64', 'complex64'),
        'complex128': ('complex128', 'complex128', 'complex128'),
        'half': ('float16', 'float16', 'float16'),
        'float': ('float32', 'float32', 'float32'),
        'double': ('float64', 'float64', 'float64'),
        'byte': ('int8', 'int8', 'int8'),
        'short': ('int16', 'int16', 'int16'),
        'long': ('int64', 'int64', 'int64'),
        'int': ('int64', 'int64', 'int32'),
        'ubyte': ('uint8', 'uint8', 'uint8'),
        'cfloat': ('complex64', 'complex64', 'complex64'),
        'cdouble': ('complex128', 'complex128', 'complex128'),
        'complex': ('complex128', 'complex128', 'complex128'),
    }

    # ---------------- 基础检测 ----------------

    @classmethod
    def _is_tf_tensor(cls, data: Any) -> bool:
        """无 import tensorflow 前提下识别 tf.Tensor（模块名前缀判定）。"""
        return type(data).__module__.split('.')[0] == 'tensorflow'

    @classmethod
    def get_framework_name(cls, data: Any) -> str:
        """判定数据所属框架：torch.Tensor→'torch'、np.ndarray/np.generic→
        'numpy'、tf.Tensor→'tensorflow'、其他→'native'。"""
        if isinstance(data, torch.Tensor):
            return 'torch'
        if isinstance(data, (np.ndarray, np.generic)):
            return 'numpy'
        if cls._is_tf_tensor(data):
            return 'tensorflow'
        return 'native'

    @classmethod
    def _get_framework_index(cls, framework: str) -> int:
        framework = str(framework).lower()
        framework = cls.FRAMEWORK_ALIAS.get(framework, framework)
        return cls.FRAMEWORK_ORDER.index(framework)

    @classmethod
    def _parse_dtype(cls, dtype: Any, src_fw: Optional[str] = None) -> Tuple[str, Any]:
        """解析目标类型参数，返回 (dst_fw, dst_dtype)；框架换型时 dst_dtype=None。

        支持形态：np.dtype 对象、np.generic 类（np.uint8 等）、torch.dtype
        对象、框架类 np.ndarray / torch.Tensor、字符串（'numpy'/'torch' 框架
        名、'uint8' 等类型名、'torch.float32' 前缀形）、Python 原生类型。
        """
        src_fw = src_fw or 'numpy'
        # 1. np.generic 类优先（np.uint8 等）
        if isinstance(dtype, type) and issubclass(dtype, np.generic):
            return ('numpy', np.dtype(dtype))
        if isinstance(dtype, np.dtype):
            return ('numpy', dtype)
        # torch.dtype 对象（有专有属性，须在通用 type 分支前判定）
        if isinstance(dtype, torch.dtype):
            return ('torch', dtype)
        # 2. 框架类：只换框架、保 dtype
        if isinstance(dtype, type):
            if issubclass(dtype, (np.ndarray, np.generic)):
                return ('numpy', None)
            if issubclass(dtype, torch.Tensor):
                return ('torch', None)
        # 3. 字符串
        if isinstance(dtype, str):
            dtype_clean = dtype.lower()
            if '.' in dtype_clean:
                fw_part, dtype_part = dtype_clean.split('.', 1)
                fw_name = cls.FRAMEWORK_ALIAS.get(fw_part)
                if fw_name:
                    fw_idx = cls._get_framework_index(fw_name)
                    mapped = cls.DTYPE_MAPPING.get(dtype_part, (None, None, None))[fw_idx]
                    return (fw_name, mapped if mapped else dtype_part)
            resolved_fw = cls.FRAMEWORK_ALIAS.get(dtype_clean)
            if resolved_fw:
                return (resolved_fw, None)
            if dtype_clean in cls.DTYPE_MAPPING:
                fw_idx = cls._get_framework_index(src_fw)
                mapped = cls.DTYPE_MAPPING[dtype_clean][fw_idx]
                return (cls.FRAMEWORK_ORDER[fw_idx], mapped if mapped else dtype_clean)
            return (src_fw, dtype_clean)
        # 4. Python 原生类型
        if dtype is float:
            return (src_fw, 'float32')
        if dtype is int:
            return (src_fw, 'int64')
        if dtype is bool:
            return (src_fw, 'bool')
        if dtype is complex:
            return (src_fw, 'complex128')
        raise TypeError(f"Invalid dtype type: {type(dtype)} for dtype value: {dtype}")

    # ---------------- dtype 名称 / 判定 ----------------

    @classmethod
    def get_dtype_name(cls, dtype: Any) -> str:
        """获取数据类型的标准名称（dtype 对象 / 字符串 → 如 'uint8'）。"""
        if isinstance(dtype, str):
            return dtype.lower()
        if hasattr(dtype, 'name'):  # np.dtype / torch.dtype
            return str(dtype.name).lower()
        if hasattr(dtype, '__name__'):  # Python 内置类型 int/float 等
            return str(dtype.__name__).lower()
        return str(dtype).lower()

    @classmethod
    def _strip_fw_prefix(cls, type_str: str) -> str:
        type_lower = str(type_str).lower()
        if '.' in type_lower:
            type_lower = type_lower.split('.', 1)[1]
        return type_lower

    @classmethod
    def _is_int_type_by_name(cls, type_str: str) -> bool:
        type_lower = cls._strip_fw_prefix(type_str)
        return type_lower.startswith(('int', 'uint')) or (
            type_lower.startswith('u') and 'int' in type_lower)

    @classmethod
    def _is_float_type_by_name(cls, type_str: str) -> bool:
        type_lower = cls._strip_fw_prefix(type_str)
        return type_lower.startswith(('float', 'double', 'half', 'cfloat', 'cdouble', 'complex'))

    @classmethod
    def is_int_dtype(cls, dtype: Any) -> bool:
        return cls._is_int_type_by_name(cls.get_dtype_name(dtype))

    @classmethod
    def is_float_dtype(cls, dtype: Any) -> bool:
        return cls._is_float_type_by_name(cls.get_dtype_name(dtype))

    @classmethod
    def is_bool_dtype(cls, dtype: Any) -> bool:
        return 'bool' in cls.get_dtype_name(dtype)

    # ---------------- 范围 / 归一化 ----------------

    @classmethod
    def _int_range(cls, name: str) -> Tuple[float, float]:
        """整数 dtype 理论范围（按位宽推导，含 uint8/int16 等）。"""
        prefix = 'uint' if name.startswith('uint') else 'int'
        bits = int(name[len(prefix):])
        if prefix == 'uint':
            return (0.0, float(2 ** bits - 1))
        return (float(-(2 ** (bits - 1))), float(2 ** (bits - 1) - 1))

    @classmethod
    def _pixel_float_range(cls, int_name: str) -> Tuple[float, float]:
        """int ↔ float 固定 pixel 范围：无符号 [0, max] ↔ [0.0, 1.0]；
        有符号 [-2^(n-1), 2^(n-1)-1] ↔ [-1.0, 1.0]。"""
        if int_name.startswith('uint'):
            return (0.0, 1.0)
        return (-1.0, 1.0)

    @classmethod
    def _to_float64(cls, data: Any) -> Any:
        if isinstance(data, torch.Tensor):
            return data.to(torch.float64)
        return data.astype(np.float64)

    @classmethod
    def _round_to_int_scale(cls, scaled: Any, lo: float, hi: float) -> Any:
        """float→int 缩放后先钳到目标整数理论范围 [lo, hi] 再取整（半偶舍入，
        与 np.rint / torch.round 一致），随后由 _cast_data 落 dst dtype。"""
        if isinstance(scaled, torch.Tensor):
            return scaled.clamp(lo, hi).round()
        return np.rint(np.clip(scaled, lo, hi))

    @classmethod
    def _normalize_adjustment(cls, data: Any, src_name: str, dst_name: str,
                              normalize_mode: Any) -> Any:
        """按语义表缩放数值范围；返回已缩放的浮点数组/张量（未落 dst dtype，
        由 _cast_data 完成）。normalize_mode 为 True / 'pixel' / 'force'
        时生效；'sample' 与纯 cast 调用方已拦截。"""
        if not hasattr(data, 'dtype') or getattr(data, 'size', 0) == 0:
            return data
        if src_name == dst_name or cls.is_bool_dtype(src_name) or cls.is_bool_dtype(dst_name):
            return data
        src_is_int, dst_is_int = cls._is_int_type_by_name(src_name), cls._is_int_type_by_name(dst_name)
        src_is_float, dst_is_float = cls._is_float_type_by_name(src_name), cls._is_float_type_by_name(dst_name)
        if not (src_is_int or src_is_float) or not (dst_is_int or dst_is_float):
            return data

        if normalize_mode == 'sample':
            return data
        # float↔float：纯 cast 无缩放（True / 'pixel' / 'force' 皆然）
        if src_is_float and dst_is_float:
            return data

        work = cls._to_float64(data)
        if src_is_int and dst_is_int:
            # int↔int：类型理论全范围线性映射（True / 'pixel' / 'force'）
            s_lo, s_hi = cls._int_range(src_name)
            d_lo, d_hi = cls._int_range(dst_name)
            scaled = d_lo + (work - s_lo) * (d_hi - d_lo) / (s_hi - s_lo)
            return cls._round_to_int_scale(scaled, d_lo, d_hi)
        if normalize_mode == 'force':
            # 任意数值对：按类型理论范围全范围映射
            s_lo, s_hi = cls._int_range(src_name) if src_is_int else (-1.0, 1.0)
            d_lo, d_hi = cls._int_range(dst_name) if dst_is_int else (-1.0, 1.0)
            scaled = d_lo + (work - s_lo) * (d_hi - d_lo) / (s_hi - s_lo)
            return cls._round_to_int_scale(scaled, d_lo, d_hi) if dst_is_int else scaled
        # True / 'pixel'：int↔float 固定范围 pixel 模式
        if src_is_int and dst_is_float:
            s_lo, s_hi = cls._int_range(src_name)
            f_lo, f_hi = cls._pixel_float_range(src_name)
            return f_lo + (work - s_lo) * (f_hi - f_lo) / (s_hi - s_lo)
        if src_is_float and dst_is_int:
            d_lo, d_hi = cls._int_range(dst_name)
            f_lo, f_hi = cls._pixel_float_range(dst_name)
            scaled = d_lo + (work - f_lo) * (d_hi - d_lo) / (f_hi - f_lo)
            return cls._round_to_int_scale(scaled, d_lo, d_hi)
        return data

    # ---------------- 转换 ----------------

    @classmethod
    def _detect_src(cls, data: Any) -> Tuple[Any, str, Any]:
        """返回 (prepared, src_fw, src_dtype)；原生 list/tuple/标量先转数组
        （修复上游 unify_inputs 日志崩溃：转换前不得访问原始 list/tuple 的
        .dtype）。tf.Tensor 显式抛 TypeError。"""
        if isinstance(data, torch.Tensor):
            return data, 'torch', data.dtype
        if isinstance(data, (np.ndarray, np.generic)):
            return data, 'numpy', np.asarray(data).dtype
        if cls._is_tf_tensor(data):
            raise TypeError("OpsType local subset does not support tf.Tensor inputs")
        if isinstance(data, cls.NATIVE_TYPES):
            try:
                arr = np.array(data)
            except (ValueError, TypeError) as exc:
                raise TypeError(f"Cannot convert native data to tensor: {type(data)}") from exc
            return arr, 'numpy', arr.dtype
        raise TypeError(f"Unsupported data type: {type(data)}")

    @classmethod
    def _to_numpy(cls, data: Any, src_fw: str) -> np.ndarray:
        if src_fw == 'numpy':
            return np.ascontiguousarray(data)
        if src_fw == 'torch':
            return data.detach().cpu().numpy()
        raise ValueError(f"Unsupported source framework: {src_fw}")

    @classmethod
    def _cast_data(cls, data: Any, fw: str, dtype: Any, device: Any = None) -> Any:
        """执行类型转换（dtype 为 None 表示只换框架、不改 dtype）。"""
        if dtype is None:
            return data
        if fw == 'numpy':
            if dtype == 'bool_':
                return data.astype(np.bool_)
            return data.astype(np.dtype(dtype))
        if fw == 'torch':
            if isinstance(dtype, str):
                if dtype == 'bool_':
                    dtype = 'bool'
                if not hasattr(torch, dtype):
                    raise ValueError(f"Invalid torch dtype string: {dtype}")
                dtype = getattr(torch, dtype)
            if device is None:
                return data.to(dtype=dtype)
            return data.to(dtype=dtype, device=device)
        raise ValueError(f"Unsupported framework: {fw}")

    @classmethod
    def convert(cls, data: Any, dtype: Any = None, device: Any = None,
                normalize: Any = None) -> Any:
        """四参序钉死：(data, dtype=None, device=None, normalize=None)。
        device 位置参数语义为设备（image_nodes.py:4098 以位置参数传 "cpu"）。
        dtype=None 且 device=None 时快速退出原样返回。"""
        if data is None or (dtype is None and device is None):
            return data
        prepared, src_fw, src_dtype = cls._detect_src(data)

        if dtype is None:
            dst_fw, dst_dtype = src_fw, None
        else:
            dst_fw, dst_dtype = cls._parse_dtype(dtype, src_fw)
        if dst_fw == 'tensorflow':
            raise TypeError("OpsType local subset does not support tensorflow targets")

        # 同名 dtype 短路：同框架 + 同 dtype → normalize=False，可提前返回
        if src_fw == dst_fw and dst_dtype is not None:
            if cls.get_dtype_name(src_dtype) == cls.get_dtype_name(dst_dtype):
                normalize = False
                need_device_move = bool(
                    device is not None and src_fw == 'torch'
                    and hasattr(prepared, 'device')
                    and str(prepared.device) != str(torch.device(device)))
                if not need_device_move:
                    return data

        # 同框架优化
        if src_fw == dst_fw:
            converted = prepared
            if dst_dtype is not None:
                if normalize:
                    converted = cls._normalize_adjustment(
                        converted, cls.get_dtype_name(src_dtype),
                        cls.get_dtype_name(dst_dtype), normalize)
                converted = cls._cast_data(converted, dst_fw, dst_dtype, device=device)
            elif device and src_fw == 'torch':
                dst_device = torch.device(device)
                if hasattr(converted, 'device') and converted.device != dst_device:
                    converted = converted.to(dst_device)
            return converted

        # 跨框架：同名 dtype 无需归一化
        if normalize and dst_dtype is not None:
            if cls.get_dtype_name(src_dtype) == cls.get_dtype_name(dst_dtype):
                normalize = False
        else:
            normalize = False

        if dst_fw == 'numpy':
            if normalize:
                prepared = cls._normalize_adjustment(
                    prepared, cls.get_dtype_name(src_dtype),
                    cls.get_dtype_name(dst_dtype), normalize)
            converted = cls._to_numpy(prepared, src_fw)
            return cls._cast_data(converted, dst_fw, dst_dtype, device=device)

        # 目标 torch：先到 numpy，再 from_numpy 到目标设备
        np_data = cls._to_numpy(prepared, src_fw)
        target_device = torch.device(device) if device else torch.device('cpu')
        converted = torch.from_numpy(np_data).to(target_device)
        if normalize:
            converted = cls._normalize_adjustment(
                converted, cls.get_dtype_name(src_dtype),
                cls.get_dtype_name(dst_dtype), normalize)
        return cls._cast_data(converted, dst_fw, dst_dtype, device=device)

    # ---------------- 维度统一 ----------------

    @classmethod
    def specify_ndim(cls, data: Any, ndim: int = 2, axis: int = 0) -> Any:
        """统一维度：diff>0 在 axis 处插入尺寸 1；diff<0 只挤压尺寸为 1 的
        轴，不得强制降维（如 ndim=1 时 kps (5,2) 保持 2D）。"""
        src_fw = cls.get_framework_name(data)
        if isinstance(data, cls.NATIVE_TYPES):
            data = np.array(data)
            src_fw = 'numpy'
        current_ndim = data.ndim
        diff = ndim - current_ndim
        if diff == 0:
            return data
        if diff > 0:
            if src_fw == 'torch':
                for _ in range(diff):
                    data = data.unsqueeze(axis)
                return data
            new_shape = list(data.shape)
            for _ in range(diff):
                new_shape.insert(axis, 1)
            return data.reshape(tuple(new_shape))
        # diff < 0：只挤压尺寸为 1 的轴，从 axis 起按序尝试
        remaining = -diff
        shape = list(data.shape)
        squeeze_axes = []
        idx = axis
        while remaining > 0 and idx < len(shape):
            if shape[idx] == 1:
                squeeze_axes.append(idx)
                remaining -= 1
            idx += 1
        if not squeeze_axes:
            return data
        if src_fw == 'torch':
            return data.squeeze(tuple(squeeze_axes))
        return np.squeeze(data, axis=tuple(squeeze_axes))

    @classmethod
    def unify_inputs(cls, *args, dtype: Any = None, ndim: int = 2,
                     device: Any = None) -> Any:
        """多数派框架/设备投票 + 每参 convert(normalize=False) + 维度统一。
        原生 list/tuple 输入先转数组再参与投票与转换（修复上游日志崩溃）；
        单参返回裸值，多参返回元组。device 可为 torch.device 对象、字符串或 None。"""
        if not args:
            raise ValueError("unify_inputs requires at least one input")
        # 转换前把原生 list/tuple/标量转数组，避免后续访问原始 .dtype
        prepared_args = []
        for arg in args:
            if isinstance(arg, cls.NATIVE_TYPES):
                prepared_args.append(np.array(arg))
            else:
                prepared_args.append(arg)
        args = tuple(prepared_args)

        if dtype is not None:
            dst_fw, _dst_dtype = cls._parse_dtype(dtype)
            effective_dtype = dtype
        else:
            frameworks = [cls.get_framework_name(arg) for arg in args]
            dst_fw = max(set(frameworks), key=frameworks.count, default='numpy')
            effective_dtype = dst_fw  # 只换框架、保 dtype

        if device is not None:
            tgt_device = str(torch.device(device))
        else:
            devices = [str(arg.device) for arg in args
                       if isinstance(arg, torch.Tensor) and hasattr(arg, 'device')]
            tgt_device = max(set(devices), key=devices.count) if devices else 'cpu'

        unified = []
        for arg in args:
            converted = cls.convert(arg, effective_dtype, normalize=False)
            if isinstance(converted, torch.Tensor) and str(converted.device) != tgt_device:
                converted = converted.to(torch.device(tgt_device))
            unified.append(cls.specify_ndim(converted, ndim))
        return unified[0] if len(unified) == 1 else tuple(unified)
