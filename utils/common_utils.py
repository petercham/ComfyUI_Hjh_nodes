import os
import sys
import copy
from functools import reduce
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

print(f"[HJH Check] Python Ver. {sys.version}")
import numpy as np
print(f"[HJH Check] Numpy Ver. {np.__version__}")

try:
    import torch
    print(f"[HJH Check] Torch Ver. {torch.__version__}")
    print(f"[HJH Check] CUDA Ver. {torch.version.cuda}")
    print(f"[HJH Check] cuDNN Ver. {torch.backends.cudnn.version()}")
    cuda_available = torch.cuda.is_available()
    print(f"CUDA is available: {cuda_available}")
    if cuda_available:
        print(f" - Number of CUDA devices: {torch.cuda.device_count()}")
        print(f" - Current device: {torch.cuda.current_device()}")
        print(f" - Device name: {torch.cuda.get_device_name(0)}")
        del cuda_available
except ImportError:
    print("[HJH Check] Torch is not installed.")

try:
    import kornia
    print(f"[HJH Check] Kornia Ver. {kornia.__version__}")
except ImportError:
    print("[HJH Check] Kornia is not installed.")



try:
    import cv2
    print(f"[HJH Check] OpenCV Ver. {cv2.__version__}")
except ImportError:
    print("[HJH Check] OpenCV is not installed.")

try:
    from PIL import Image, ImageOps
    print(f"[HJH Check] PIL Ver. {Image.__version__}")
    print(f" - Surported Image Formats: {Image.registered_extensions()}")
except ImportError:
    print("[HJH Check] PIL is not installed.")

try:
    import onnxruntime as ort
    print(f"[HJH Check] ONNXRuntime Ver. {ort.__version__}")
except ImportError:
    print("[HJH Check] ONNXRuntime is not installed.")


from .ops_type import OpsType  # P2-C：OpsType 切本地 utils.ops_type；P2-D：OpsFormat 切本地 OpsVisionFormat
from .ops_math import OpsMath
from ..utils.logger import logger
from ..utils.profiler import profile_call, trace

FLOAT = ("FLOAT", {"default": 1.0,
                   "min": -sys.float_info.max,
                   "max": sys.float_info.max,
                   "step": 0.01})

BOOLEAN = ("BOOLEAN", {"default": True})
BOOLEAN_FALSE = ("BOOLEAN", {"default": False})

INT = ("INT", {"default": 1,
               "min": -sys.maxsize,
               "max": sys.maxsize,
               "step": 1})

STRING = ("STRING", {"default": ""})

STRING_ML = ("STRING", {"multiline": True, "default": ""})

STRING_WIDGET = ("STRING", {"forceInput": True})

JSON_WIDGET = ("JSON", {"forceInput": True})

METADATA_RAW = ("METADATA_RAW", {"forceInput": True})

class AnyType(str):
    """A special class that is always equal in not equal comparisons. Credit to pythongosssss"""

    def __eq__(self, _) -> bool:
        return True

    def __ne__(self, __value: object) -> bool:
        return False


anytype = AnyType("*")



class OpsVisionFormat:
    """
    整合图像和掩码格式化功能的工具类，支持跨框架数据转换和形状调整。
    支持的数据类型：torch.Tensor, np.ndarray, Image.Image
    """
    valid_types = (torch.Tensor, np.ndarray, Image.Image)
    # 添加格式常量
    valid_formats_image = ('chw', 'hw', 'hwc', 'bhwc', 'bchw', 'pil')
    valid_formats_mask = ('bhw', 'hw', 'hwc', 'bhwc', 'bchw', 'pil')
    # 声明格式 -> 期望维度数：check 与 transpose 声明分支的唯一真源，
    # 两处均引用此常量，不得另立第二份维度表。
    format_ndim = {'hw': 2, 'hwc': 3, 'chw': 3, 'bhw': 3, 'bhwc': 4, 'bchw': 4}

    OType = Union[np.ndarray, torch.Tensor, Image.Image]
    DType = Union[np.dtype, torch.dtype, str]  # PIL 使用 str

    @classmethod
    def image(cls,
            data: Union[torch.Tensor, np.ndarray, Image.Image],
            dst_format: str = 'bhwc',
            dst_dtype: Union[type, str] = None,  #
            copy: bool = False,  # 新增 copy 参数
            *, src_format: str = None
            ) -> Union[torch.Tensor, np.ndarray, List[Image.Image]]:
        """
        格式化图像数据，支持形状和数据类型转换

        参数:
            data: 输入图像数据 (支持四类格式)
            dst_format: 目标形状类型 ('hwc', 'chw', 'bhwc', 'bchw', 'pil')
            dst_dtype: 目标数据类型 (支持所有数值类型，None表示保持原类型)
            copy: 是否在操作前复制源数据 (默认为 False)

        返回:
            格式化后的图像数据（当dst_format='pil'时返回PIL图像列表）
        """
        # PIL 原始输入仅允许未声明或 'pil' 声明（4.2）；其余声明抛错。
        if isinstance(data, Image.Image) and src_format not in (None, 'pil'):
            raise ValueError(
                f"PIL 输入仅允许 src_format=None 或 'pil'，收到: {src_format!r}"
            )
        _was_pil = isinstance(data, Image.Image)

        # 如果需要复制，先复制数据
        if copy:
            data = cls._copy_data(data)
        
        # 特殊处理：转换为PIL格式
        if dst_format == 'pil':
            return cls._to_pil(data)

        # 自动检测并转换输入类型
        data = cls._auto_convert(data, is_mask=False)

        # PIL 经 _auto_convert 转为 numpy 后声明不再适用（'pil' 已消费），按转换后数组启发式判定。
        data = cls.transpose(data, dst_format, is_mask=False,
                             src_format=None if _was_pil else src_format)

        # 转换数据类型：固定范围 pixel 模式（整数↔浮点按类型理论范围映射，禁止数据拉伸）
        if dst_dtype is not None:
            logger.debug(f"Will be pixel convert to {dst_dtype} from {type(data)}")
            data = cls._convert_pixel(data, dst_dtype)

        return data

    @classmethod
    def mask(cls,
            data: Union[torch.Tensor, np.ndarray, Image.Image],
            dst_format: str = 'bhw',
            dst_dtype: type = None,
            copy: bool = False,  # 新增 copy 参数
            *, src_format: str = None
            ) -> Union[torch.Tensor, np.ndarray]:
        """
        格式化掩码数据，支持形状和数据类型转换
        
        参数:
            data: 输入掩码数据 (支持四类格式)
            dst_format: 目标形状类型 ('hw', 'bhw', 'hwc', 'bhwc', 'bchw')
            dst_dtype: 目标数据类型 (支持所有数值类型，None表示保持原类型)
            copy: 是否在操作前复制源数据 (默认为 False)
            
        返回:
            格式化后的掩码数据
        """
        # PIL 原始输入仅允许未声明或 'pil' 声明（4.2）；其余声明抛错。
        if isinstance(data, Image.Image) and src_format not in (None, 'pil'):
            raise ValueError(
                f"PIL 输入仅允许 src_format=None 或 'pil'，收到: {src_format!r}"
            )
        _was_pil = isinstance(data, Image.Image)

        # 如果需要复制，先复制数据
        if copy:
            data = cls._copy_data(data)
        
        # 特殊处理：转换为PIL格式
        if dst_format == 'pil':
            return cls._to_pil(data)

        # 自动检测并转换输入类型
        data = cls._auto_convert(data, is_mask=True)

        # 转换掩码形状（PIL 转换后同 image()，声明已消费，按转换后数组判定）。
        data = cls.transpose(data, dst_format, is_mask=True,
                             src_format=None if _was_pil else src_format)

        # 转换数据类型：固定范围 pixel 模式（同 image()，禁止布尔 normalize 误路由）
        if dst_dtype is not None:
            logger.debug(f"Will be pixel convert to {dst_dtype} from {type(data)}")
            data = cls._convert_pixel(data, dst_dtype)

        return data

    @classmethod
    def check(cls,
            data: Union[torch.Tensor, np.ndarray, Image.Image],
            extra: bool = False,
            is_mask: bool = False,
            *, src_format: str = None,
            ) -> Tuple[str, Tuple[int, int], Tuple[int, ...], Optional[OType], Optional[DType]]:
        """
        检测数据的形状类型和尺寸

        参数:
            data: 输入数据 (张量、数组或PIL图像)
            is_mask: 是否为掩码数据 (影响形状判断逻辑)
            
        返回:
            format: 形状描述符 
                - 'pil': PIL图像格式
                - 'hw': (height, width) 2D
                - 'hwc': (height, width, channels)
                - 'chw': (channels, height, width)
                - 'bhw': (batch, height, width)
                - 'bhwc': (batch, height, width, channels)
                - 'bchw': (batch, channels, height, width)
            size: 规范为高度和宽度的元组 (height, width)
            shape: 原始形状
            otype: 对象类型（可选）
            dtype: 数据类型（可选）
        """
        # 1. 处理 PIL 图像格式、尺寸、形状
        if isinstance(data, Image.Image):
            if src_format not in (None, 'pil'):
                raise ValueError(
                    f"PIL 输入仅允许 src_format=None 或 'pil'，收到: {src_format!r}"
                )
            format = "pil"
            shape = data.size  # PIL图像的尺寸顺序为 (width, height)
            size = (shape[1], shape[0])  # 类规范化的 size 统一为 (height, width)

        else:
            # 2. 确定形状
            if isinstance(data, np.ndarray):
                shape = data.shape
            elif isinstance(data, torch.Tensor):
                shape = data.size()
            else:
                raise TypeError(f"不支持的数据类型: {type(data)}")

            ndim = len(shape)

            if src_format is not None:
                # 显式声明：权威断言，跳过全部启发式分支；不校验通道值是否 ∈ {1,3,4}。
                valid = cls.valid_formats_mask if is_mask else cls.valid_formats_image
                if src_format not in valid or src_format not in cls.format_ndim \
                        or cls.format_ndim[src_format] != ndim:
                    raise ValueError(
                        f"非法 src_format 声明: {src_format!r} "
                        f"(is_mask={is_mask}, 数据 ndim={ndim}, shape={tuple(shape)}, "
                        f"合法集合={valid})"
                    )
                format = src_format
                if format == 'hw':
                    size = tuple(shape)
                elif format == 'hwc':
                    size = shape[0], shape[1]
                elif format in ('chw', 'bhw', 'bhwc'):
                    size = shape[1], shape[2]
                else:  # bchw
                    size = shape[2], shape[3]
            # 3. 获取高度和宽度
            elif ndim == 2:
                format = 'hw'
                size = shape
            elif ndim == 3:
                # 先判末维通道规则；非通道末维时由 is_mask 决定首维语义，
                # 不再用 shape[0]==1 启发式（首维为 1 的图像亦属 chw）。
                if shape[-1] in (1, 3, 4):
                    # (height, width, channels)
                    format = 'hwc'
                    size = shape[0], shape[1]
                elif is_mask:
                    # (batch, height, width)
                    format = 'bhw'
                    size = shape[1], shape[2]
                else:
                    # (channels, height, width)
                    format = 'chw'
                    size = shape[1], shape[2]
            elif ndim == 4:
                # 先判首维通道（bchw），再判末维通道（bhwc）；两端皆非通道则显式拒绝。
                # 不引入 dhw/bdhw 体素分支（出域）。
                if shape[1] in (1, 3, 4) and shape[-1] in (1, 3, 4):
                    logger.debug(
                        f"4D 双端歧义 shape={tuple(shape)}：shape[1] 与 shape[-1] "
                        "同时 ∈ {1, 3, 4}，按首维优先启发式判 bchw（已知限制），"
                        "建议显式声明 src_format"
                    )
                if shape[1] in (1, 3, 4):
                    format = 'bchw'
                    size = shape[2], shape[3]
                elif shape[-1] in (1, 3, 4):
                    format = 'bhwc'
                    size = shape[1], shape[2]
                else:
                    raise ValueError(
                        f"无法判定 4D 数据格式: shape={tuple(shape)} "
                        f"(shape[1] 与 shape[-1] 均不在通道集合 {{1, 3, 4}} 内)"
                    )
            else:
                raise ValueError(f"不支持的数据维度: {ndim}")

        result = (format, size, shape)

        if extra:
            # 详细信息
            otype = type(data)
            dtype = data.dtype if not isinstance(data, Image.Image) else data.mode
            result += (otype, dtype)
        return result

    @classmethod
    def transpose(cls,
            data: Union[np.ndarray, torch.Tensor],
            dst_format: str = 'bhwc',
            is_mask: bool = False,
            *, src_format: str = None
            ) -> Union[np.ndarray, torch.Tensor]:
        """
        调整图像、掩码数据的形状格式。

        参数:
        - data: 输入的图像或掩码数据。
        - dst_format: 目标形状。
        - is_mask: 是否为掩码数据。默认按 False，即 image 处理。

        返回:
        - 调整后的图像数据。
        """
        if dst_format is None:
            dst_format = 'bhwc' if not is_mask else 'bhw'
        if is_mask and dst_format not in cls.valid_formats_mask:
            raise ValueError(f"Invalid shape: {dst_format}. Supported shapes are {cls.valid_formats_mask}.")
        if not is_mask and dst_format not in cls.valid_formats_image:
            raise ValueError(f"Invalid shape: {dst_format}. Supported shapes are {cls.valid_formats_image}.")

        if src_format is not None:
            # 声明直通：跳过内嵌 check，校验声明在合法集合内且与数据
            # ndim 一致后直接用声明值；维度表与 check 同源（类级常量
            # format_ndim），不校验通道值是否 ∈ {1,3,4}（声明即权威）。
            valid = cls.valid_formats_mask if is_mask else cls.valid_formats_image
            if src_format not in valid:
                raise ValueError(
                    f"非法 src_format 声明: {src_format!r} (is_mask={is_mask}, 合法集合={valid})"
                )
            if isinstance(data, Image.Image):
                # PIL 输入沿用 check 规则：仅允许 'pil' 声明。
                if src_format != 'pil':
                    raise ValueError(
                        f"PIL 输入仅允许 src_format=None 或 'pil'，收到: {src_format!r}"
                    )
            elif src_format in cls.format_ndim:
                if isinstance(data, np.ndarray):
                    ndim = data.ndim
                elif isinstance(data, torch.Tensor):
                    ndim = len(data.size())
                else:
                    raise TypeError(f"不支持的数据类型: {type(data)}")
                expected = cls.format_ndim[src_format]
                if ndim != expected:
                    raise ValueError(
                        f"非法 src_format 声明: {src_format!r} "
                        f"(is_mask={is_mask}, 数据 ndim={ndim}, "
                        f"期望 ndim={expected}, 合法集合={valid})"
                    )
        else:
            src_format, _, _ = cls.check(data, is_mask=is_mask)
        if src_format == "bhw" and not is_mask:  # 输入是掩码数据，且形状为 BHW
            src_format = "chw"  # 假定调用者确定输入的一定是image而不是mask，就把第一个维度看做c而不是b

        return cls._transpose(data, src_format, dst_format, is_mask=is_mask)

    # ======== 内部工具方法 ========
    @classmethod
    def _copy_data(cls, data):
        """
        复制输入数据，保持原始类型
        参数:
            data: 输入数据
        返回:
            数据的副本
        """
        if isinstance(data, np.ndarray):
            return data.copy()
        elif isinstance(data, torch.Tensor):
            return data.clone()
        elif isinstance(data, Image.Image):
            return data.copy()
        else:
            # 对于不支持的类型，尝试浅拷贝
            return copy.copy(data)

    @classmethod
    def _auto_convert(cls, data, is_mask=False):
        """自动将输入数据转换为合适的张量类型。

        PIL → numpy 前先 EXIF 转正。mask 路径按 mode 处理（L/LA 等单通道模式
        转为 'L'），不再无条件 .convert('RGB')；image 路径保留原始 mode 通道数。
        list-of-PIL 明确拒绝（TypeError）。
        """
        if isinstance(data, list):
            raise TypeError(
                f"list-of-PIL 不受支持（收到 {len(data)} 个元素）: {type(data)}"
            )
        if isinstance(data, Image.Image):
            data = ImageOps.exif_transpose(data)
            if is_mask and data.mode != 'L':
                data = data.convert('L')
            return np.array(data)
        return data

    @classmethod
    def _to_numpy(cls, data):
        """将数据转换为numpy数组统一处理"""
        if isinstance(data, np.ndarray):
            return data
        if isinstance(data, torch.Tensor):
            return data.cpu().detach().numpy()
        if isinstance(data, Image.Image):
            return np.array(ImageOps.exif_transpose(data))
        raise TypeError(f"不支持的数据类型: {type(data)}")

    @classmethod
    def _to_pil(cls, data):
        """转换数据为 PIL 图像列表（恒返回 list）。

        - 单张 Image.Image 输入返回 [exif 转正后的图像]；
        - channel-first 输入（3D 末维 ∉ {1,3,4}、4D 末维 ∉ {1,3,4}）先转 HWC/BHWC；
        - f32/f64 按固定范围 [0,1] → round(x*255) 后转 uint8；整数域直通（裁剪到 [0,255]）。
        list-of-PIL 明确拒绝（TypeError）。
        """
        if isinstance(data, list):
            raise TypeError(f"list-of-PIL 不受支持: {type(data)}")
        if isinstance(data, Image.Image):
            return [ImageOps.exif_transpose(data)]

        arr = cls._to_numpy(data)
        # channel-first 先转置到 channel-last
        if arr.ndim == 3 and arr.shape[-1] not in (1, 3, 4):
            arr = arr.transpose(1, 2, 0)  # chw -> hwc
        elif arr.ndim == 4 and arr.shape[-1] not in (1, 3, 4):
            arr = arr.transpose(0, 2, 3, 1)  # bchw -> bhwc

        kind = arr.dtype.kind
        if kind == 'f':
            arr = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        elif kind in 'iu':
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)

        images = []
        if arr.ndim == 4:  # 批次数据
            for img in arr:
                if img.ndim == 3 and img.shape[-1] == 1:
                    img = img[..., 0]
                images.append(Image.fromarray(img))
        elif arr.ndim == 3:  # 单张图像
            if arr.shape[-1] == 1:
                arr = arr[..., 0]
            images.append(Image.fromarray(arr))
        else:  # 灰度图
            images.append(Image.fromarray(arr))
        return images

    # ---- 固定范围 pixel 模式 dtype 转换（替代布尔 normalize 在 OpsVisionFormat 内的误路由）----
    _PIXEL_FRAMEWORKS = {
        'np': 'np', 'numpy': 'np',
        'th': 'th', 'torch': 'th', 'tr': 'th',
    }
    _PIXEL_TYPE_ALIASES = {
        'float': 'float32', 'double': 'float64', 'half': 'float16',
        'int': 'int64', 'long': 'int64', 'short': 'int16', 'byte': 'int8',
        'ubyte': 'uint8', 'boolean': 'bool',
    }

    @classmethod
    def _pixel_dtype_info(cls, name):
        """返回 (kind, bits, signed)，kind ∈ {'float','int','bool'}。"""
        name = cls._PIXEL_TYPE_ALIASES.get(name, name)
        if name == 'bool':
            return ('bool', 1, False)
        if name.startswith('float'):
            return ('float', int(name[5:]), False)
        if name.startswith('uint'):
            return ('int', int(name[4:]), False)
        if name.startswith('int'):
            return ('int', int(name[3:]), True)
        raise ValueError(f"未知 pixel dtype 名称: {name}")

    @classmethod
    def _pixel_int_range(cls, bits, signed):
        if signed:
            return (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
        return (0, (1 << bits) - 1)

    @classmethod
    def _pixel_resolve_dst(cls, dst_dtype, src_fw):
        """解析目标 dtype 规格，返回 (dst_fw, canonical_name_or_None)。

        canonical_name 为 None 表示仅框架转换（保持原 dtype）。
        """
        if isinstance(dst_dtype, str):
            spec = dst_dtype.strip().lower()
            if '.' in spec:
                fw_part, name = spec.split('.', 1)
                if fw_part not in cls._PIXEL_FRAMEWORKS:
                    raise ValueError(f"未知框架前缀: {fw_part}")
                cls._pixel_dtype_info(name)  # 校验名称合法
                return (cls._PIXEL_FRAMEWORKS[fw_part], name)
            if spec in cls._PIXEL_FRAMEWORKS:
                return (cls._PIXEL_FRAMEWORKS[spec], None)
            cls._pixel_dtype_info(spec)  # 校验后按源框架解释
            return (src_fw, spec)
        if isinstance(dst_dtype, np.dtype):
            return ('np', str(dst_dtype.name))
        if isinstance(dst_dtype, type) and issubclass(dst_dtype, np.generic):
            return ('np', np.dtype(dst_dtype).name)
        if isinstance(dst_dtype, torch.dtype):
            return ('th', str(dst_dtype).split('.')[-1])
        if dst_dtype is float:
            return (src_fw, 'float32')
        if dst_dtype is int:
            return (src_fw, 'int64')
        if dst_dtype is bool:
            return (src_fw, 'bool')
        # 容器类规格（上游 OpsType.convert 契约）：只换框架、保原 dtype（canonical=None）。
        if dst_dtype is np.ndarray:
            return ('np', None)
        if dst_dtype is torch.Tensor:
            return ('th', None)
        raise TypeError(f"不支持的 dst_dtype 规格: {type(dst_dtype)}")

    @classmethod
    def _pixel_native_dtype(cls, fw, canonical_name):
        if fw == 'np':
            return np.dtype(canonical_name)
        if fw == 'th':
            return getattr(torch, canonical_name)
        raise ValueError(f"未知 pixel 框架: {fw}")

    @classmethod
    def _convert_pixel(cls, data, dst_dtype):
        """固定范围 pixel 模式转换：整数↔浮点按类型理论范围线性映射，
        禁止按数据实际 min/max 拉伸（max=128 的 uint8 数据转 float 得 128/255，
        不得被拉满到 1.0）。framework-only 规格（如 'torch'/'numpy'）只换框架保 dtype。
        """
        if dst_dtype is None:
            return data
        if isinstance(data, torch.Tensor):
            src_fw = 'th'
        elif isinstance(data, np.ndarray):
            src_fw = 'np'
        else:
            raise TypeError(f"pixel 转换不支持的数据类型: {type(data)}")
        dst_fw, canonical = cls._pixel_resolve_dst(dst_dtype, src_fw)
        if dst_fw != src_fw:
            if dst_fw == 'np':
                data = data.detach().cpu().numpy()  # src_fw == 'th'
                src_fw = 'np'
            elif dst_fw == 'th':
                data = torch.from_numpy(np.ascontiguousarray(data))  # src_fw == 'np'
                src_fw = 'th'
            else:
                raise TypeError(f"pixel 转换不支持的框架转换: {src_fw} -> {dst_fw}")
        if canonical is None:
            return data

        # 源 dtype 规范名
        if src_fw == 'np':
            src_name = data.dtype.name
        elif src_fw == 'th':
            src_name = str(data.dtype).split('.')[-1]
        else:
            raise TypeError(f"pixel 转换不支持的源框架: {src_fw}")
        if src_name == canonical or (
            cls._PIXEL_TYPE_ALIASES.get(src_name, src_name) == canonical
            and canonical in ('float32', 'float64', 'float16')
            and src_name in ('float', 'double', 'half')
        ):
            return data
        src_kind, src_bits, src_signed = cls._pixel_dtype_info(src_name)
        tgt_kind, tgt_bits, tgt_signed = cls._pixel_dtype_info(canonical)
        native = cls._pixel_native_dtype(dst_fw, canonical)

        if src_kind == 'float' and tgt_kind == 'float':
            return data.astype(native) if src_fw == 'np' else data.to(native)

        if src_fw == 'th':
            acc = data.to(torch.float64)
            if src_kind == 'bool':
                scaled = acc  # 0/1
                s_range = (0.0, 1.0); f_range = (0.0, 1.0)
            elif src_kind == 'int':
                s_lo, s_hi = cls._pixel_int_range(src_bits, src_signed)
                f_lo, f_hi = (-1.0, 1.0) if src_signed else (0.0, 1.0)
                scaled = (acc - float(s_lo)) / float(s_hi - s_lo) * (f_hi - f_lo) + f_lo
                s_range = (s_lo, s_hi); f_range = (f_lo, f_hi)
            else:  # float -> int / bool
                scaled = acc
                f_range = (-1.0, 1.0) if tgt_signed else (0.0, 1.0)
                s_range = None
            if tgt_kind == 'float':
                return scaled.to(native)
            if tgt_kind == 'bool':
                return (scaled != 0).to(native)
            t_lo, t_hi = cls._pixel_int_range(tgt_bits, tgt_signed)
            f_lo, f_hi = (-1.0, 1.0) if tgt_signed else (0.0, 1.0)
            clipped = torch.clamp(scaled, f_lo, f_hi)
            mapped = torch.round((clipped - f_lo) / (f_hi - f_lo) * (t_hi - t_lo) + t_lo)
            return mapped.to(native)

        # numpy：统一在 numpy 计算
        arr = data
        acc = arr.astype(np.float64)
        if src_kind == 'bool':
            scaled = acc
        elif src_kind == 'int':
            s_lo, s_hi = cls._pixel_int_range(src_bits, src_signed)
            f_lo, f_hi = (-1.0, 1.0) if src_signed else (0.0, 1.0)
            scaled = (acc - float(s_lo)) / float(s_hi - s_lo) * (f_hi - f_lo) + f_lo
        else:
            scaled = acc
        if tgt_kind == 'float':
            out = scaled.astype(native)
        elif tgt_kind == 'bool':
            out = (scaled != 0).astype(native)
        else:
            t_lo, t_hi = cls._pixel_int_range(tgt_bits, tgt_signed)
            f_lo, f_hi = (-1.0, 1.0) if tgt_signed else (0.0, 1.0)
            out = np.rint(np.clip(scaled, f_lo, f_hi) / (f_hi - f_lo) * (t_hi - t_lo) + t_lo).astype(native)
        return out

    @classmethod
    def _auto_transpose(cls, data, axes):
        """通用转置方法支持不同框架"""
        if isinstance(data, np.ndarray):
            return data.transpose(axes)
        if isinstance(data, torch.Tensor):
            return data.permute(*axes)
        return data

    @classmethod
    def _transpose(cls,
            data: Union[np.ndarray, torch.Tensor],
            src_format: str,
            dst_format: str,
            is_mask: bool = False,
            repeat_channels: Optional[bool] = None
            ) -> Union[np.ndarray, torch.Tensor]:
        """单一转置实现（原 _transpose_image/_transpose_mask 合并）。

        以 BHWC 为中转：先把源格式归一到 BHWC，再投影到目标格式。
        无通道源（hw/bhw）→ 有通道目标时补通道轴；mask（repeat_channels=True，
        默认由 is_mask 推导）补出单通道后重复至 3 通道，image 只补单通道不重复。
        有通道源 → 无通道目标取通道 0；有批次源 → 无批次目标取批 0（单图语义）。
        """
        if repeat_channels is None:
            repeat_channels = bool(is_mask)
        allowed = cls.valid_formats_mask if is_mask else cls.valid_formats_image
        if src_format not in allowed or dst_format not in allowed:
            raise ValueError(
                f"Unsupported conversion from {src_format} to {dst_format} "
                f"(is_mask={is_mask}, supported: {allowed})"
            )
        # 格式规格：(是否有批次轴, 通道轴位置 'first'/'last'/None)
        spec = {
            'hw': (False, None), 'hwc': (False, 'last'), 'chw': (False, 'first'),
            'bhw': (True, None), 'bhwc': (True, 'last'), 'bchw': (True, 'first'),
        }
        src_batch, src_chan = spec[src_format]
        dst_batch, dst_chan = spec[dst_format]
        had_channel = src_chan is not None

        # 源 -> BHWC
        if src_chan == 'first':
            data = cls._auto_transpose(data, (0, 2, 3, 1) if src_batch else (1, 2, 0))
        if not src_batch:
            data = data[None, ...]
        if not had_channel:
            data = data[..., None]
            if repeat_channels and dst_chan is not None:
                data = cls.repeat_dims(data, (1, 1, 1, 3))

        # BHWC -> 目标
        if dst_format == 'bhwc':
            pass
        elif dst_format == 'bchw':
            data = cls._auto_transpose(data, (0, 3, 1, 2))
        elif dst_format == 'hwc':
            data = data[0, ...]
        elif dst_format == 'chw':
            data = cls._auto_transpose(data[0, ...], (2, 0, 1))
        elif dst_format == 'bhw':
            data = data[..., 0]
        elif dst_format == 'hw':
            data = data[0, ..., 0]
        else:  # 不可达（已由 allowed 校验）
            raise ValueError(f"Unsupported conversion from {src_format} to {dst_format}")
        return data

    @classmethod
    def repeat_dims(cls, 
            data: Union[np.ndarray, torch.Tensor], 
            repeats: Tuple[int]
            ) -> Union[np.ndarray, torch.Tensor]:
        """
        通过完整重复元组扩展数据维度
        参数:
            data: 输入数据 (支持四类格式)
            repeats: 每个维度的重复次数元组，长度必须与数据维度一致
                    示例：(1,3,1,1) 表示在维度1重复3次
        返回:
            重复后的数据，格式与输入一致
        """
        # 参数校验
        if not isinstance(data, cls.valid_types):
            raise TypeError(f"Input data type [{type(data)}] is not within the limited range ({cls.valid_types}).")
        if not isinstance(repeats, tuple) or len(repeats) == 0:
            raise ValueError("repeats must be a non-empty tuple.For example: (1,3,1,1) means repeat 3 times in dimension 1")
        if any(not isinstance(r, int) or r < 1 for r in repeats):
            raise ValueError("All repeats values must be integers ≥1")
        if all(r == 1 for r in repeats):
            return data

        # 分派处理逻辑
        if isinstance(data, Image.Image):
            return cls._repeat_pil(data, repeats)
        elif isinstance(data, np.ndarray):
            return np.tile(data, repeats)
        elif isinstance(data, torch.Tensor):
            return data.repeat(repeats)
        else:
            raise TypeError(f"Unsupported data type: {type(data)}")

class FormatData:
    """
    一个用于格式化图像或掩码数据的基础类，支持将不同类型的图像或掩码数据转换为指定的数据类型和形状。
    可以通过FormatImage或FormatMask函数快速切换需要的格式化目标类型和形状。pil作为目标时，shape、dtype参数无效
    """
    valid_types = (torch.Tensor, np.ndarray, Image.Image)

    def __init__(self):
        pass

    @classmethod
    def to_np(cls, data, dst_shape_type=None, dtype=None):
        data = cls._format_data(data, 
                                base_lib=np.ndarray, 
                                dst_shape_type=dst_shape_type, dtype=dtype)
        return data

    @classmethod
    def to_torch(cls, data, dst_shape_type=None, dtype=None):
        data = cls._format_data(data, 
                                base_lib=torch.Tensor, 
                                dst_shape_type=dst_shape_type, dtype=dtype)
        return data

    @classmethod
    def _format_data(cls, data, 
                     base_lib, 
                     dst_shape_type=None, dtype=None):
        if not isinstance(data, cls.valid_types):
            raise TypeError(f"data must be either a numpy.ndarray, a torch.Tensor or a PIL.Image.Image. Got {type(data)} instead.")

        instance = cls  # 不转实例

        if base_lib is np.ndarray:
            if isinstance(data, np.ndarray):
                data = instance.convert_dtype(data, dtype)
            elif isinstance(data, torch.Tensor):
                data = data.detach().cpu().numpy()
                data = instance.convert_dtype(data, dtype)
            elif isinstance(data, Image.Image):
                data = ImageOps.exif_transpose(data)
                data = np.array(data)
                data = instance.convert_dtype(data, dtype)
            data = instance._adjust_shape_type(data, dst_shape_type)
        elif base_lib is torch.Tensor:
            if isinstance(data, torch.Tensor):
                data = data.cpu()
                data = instance._adjust_shape_type(data, dst_shape_type)
                data = instance.convert_dtype(data, dtype)
            elif isinstance(data, np.ndarray):
                data = torch.from_numpy(data)
                data = instance._adjust_shape_type(data, dst_shape_type)
                data = instance.convert_dtype(data, dtype)
            elif isinstance(data, Image.Image):
                data = ImageOps.exif_transpose(data)
                data = data.convert("RGB")
                data = np.array(data)
                data = torch.from_numpy(data)[None,]
                data = instance._adjust_shape_type(data, dst_shape_type)
                data = instance.convert_dtype(data, dtype)
        elif dtype is Image.Image:
            images_list = []
            if isinstance(data, Image.Image):
                images_list.append(ImageOps.exif_transpose(data))  # 调整握持方向
            else:
                for img in data if len(data.shape) > 3 or (len(data.shape) == 3 and data.shape[-1] not in [1, 3, 4]) else [data]:
                    if isinstance(img, np.ndarray):
                        img_np = instance.convert_dtype(img, np.uint8)
                    elif isinstance(img, torch.Tensor):
                        img_np = instance.convert_dtype(img.detach().cpu().numpy(), np.uint8)
                    images_list.append(Image.fromarray(img_np))
            # 不需要调用 instance._adjust_shape_type 方法，也不需要处理 dtype
            if dtype is not None or dst_shape_type is not None:
                images_list = [img.convert('RGB') for img in images_list]
            data = images_list
        else:
            raise TypeError(f"Unsupported target type: {dtype}")

        return data


    @staticmethod
    def convert_dtype(data, dtype=None):
        logger.debug(f"Will be Normalize convert to numpy, from {type(data)}")
        return OpsType.convert(data, dtype, normalize=True)  # 图像数据fp -> int、int -> fp、int -> int 等转换，都需要强制归一/规范化。

    @classmethod
    def _adjust_shape_type(cls, data, dst_shape_type=None):
        """
        调整图像或掩码数据的形状。用私有方法命名，避免直接通过基类调用。
        
        参数:
        - data: 输入的图像或掩码数据。
        - dst_shape_type: 目标形状。
        """
        raise NotImplementedError("Subclasses should implement this method.")

    def check_data(data):
        try:
            if isinstance(data, np.ndarray,):
                return np.ndarray, data.dtype
            elif isinstance(data, torch.Tensor):
                return torch.Tensor, data.dtype
            elif isinstance(data, Image.Image):
                return Image.Image, data.mode  # PIL.Image.Image 对象没有 dtype 属性，因此返回其 mode
        except Exception as e:
            logger.error(f"Input data type [{type(data)}] is not within the limited range ({FormatData.valid_types}).Error occurred while checking data: {e}")
            return None, None

    @classmethod
    def _transpose(cls, data, axes):
        """
        根据输入张量的类型选择合适的转置方法。
        
        参数:
        - data: 输入的图像或掩码数据。
        - axes: 转置轴。
        """
        if isinstance(data, np.ndarray):
            return data.transpose(axes)
        elif isinstance(data, torch.Tensor):
            return data.permute(axes)
        else:
            raise TypeError(f"Unsupported tensor type: {type(data)}")

    @classmethod
    def repeat_dims(cls, 
            data: Union[np.ndarray, torch.Tensor], 
            repeats: Tuple[int]
            ) -> Union[np.ndarray, torch.Tensor]:
        """
        通过完整重复元组扩展数据维度
        参数:
            data: 输入数据 (支持四类格式)
            repeats: 每个维度的重复次数元组，长度必须与数据维度一致
                    示例：(1,3,1,1) 表示在维度1重复3次
        返回:
            重复后的数据，格式与输入一致
        """
        # 参数校验
        if not isinstance(data, cls.valid_types):
            raise TypeError(f"Input data type [{type(data)}] is not within the limited range ({cls.valid_types}).")
        if not isinstance(repeats, tuple) or len(repeats) == 0:
            raise ValueError("repeats must be a non-empty tuple.For example: (1,3,1,1) means repeat 3 times in dimension 1")
        if any(not isinstance(r, int) or r < 1 for r in repeats):
            raise ValueError("All repeats values must be integers ≥1")
        if all(r == 1 for r in repeats):
            return data

        # 分派处理逻辑
        if isinstance(data, Image.Image):
            return cls._repeat_pil(data, repeats)
        elif isinstance(data, np.ndarray):
            return np.tile(data, repeats)
        elif isinstance(data, torch.Tensor):
            return data.repeat(repeats)
        else:
            raise TypeError(f"Unsupported data type: {type(data)}")

    @classmethod
    def _repeat_pil(cls, image: Image.Image, repeats: Tuple[int]) -> Image.Image:
        """处理PIL图像的特殊维度顺序"""
        # 转换为NumPy数组 (形状为 [H, W, C] 或 [H, W])
        np_img = np.array(image)
        original_mode = image.mode

        # 检查维度匹配
        if len(repeats) != np_img.ndim:
            raise ValueError(
                f"Repeats length ({len(repeats)}) doesn't match image dimensions ({np_img.ndim})"
                "\n提示：PIL图像的维度顺序为 (H, W) 或 (H, W, C)"
            )

        # 执行重复并转换回PIL
        repeated = np.tile(np_img, repeats)
        return Image.fromarray(repeated, mode=original_mode)


class FormatImage(FormatData):
    """
    一个用于格式化图像数据的类，支持将不同类型的图像数据转换为指定的数据类型和形状。
    """
    valid_shapes = ['hwc', 'chw', 'bhwc', 'bchw']

    @classmethod
    def _adjust_shape_type(cls, image, dst_shape_type='bhwc'):
        return cls.convert_shape_type(image, dst_shape_type)  # 指向子类的显示方法，方便外部调用

    @staticmethod
    def check_shape(image):
        """
        检查图像数据的形状，并返回一个描述形状的字符串和高度、宽度的元组。

        参数:
        - image: 输入的图像数据，可以是 numpy 数组、torch 张量或 PIL 图像。

        返回:
        - str: 描述输入数据形状的字符串。
        - tuple: 包含高度和宽度的元组。
        """

        if not isinstance(image, FormatData.valid_types):
            raise TypeError(f"Unsupported image type: {type(image)}")

        if isinstance(image, Image.Image):
            # PIL 图像转换为 numpy 数组，并获取宽度和高度
            width, height = image.size
            return 'wh', (height, width)

        shape = image.shape
        ndim = len(shape)

        # 假设最后一个维度是颜色通道
        channels = shape[-1] if ndim > 2 else 1

        if ndim == 2:
            return 'hw', (shape[0], shape[1])
        elif ndim == 3:
            if channels in [1, 3, 4]:
                return 'hwc', (shape[0], shape[1])
            else:
                return 'bhw', (shape[1], shape[2])
        elif ndim == 4:
            if channels in [1, 3, 4]:
                return 'bhwc', (shape[1], shape[2])
            else:
                return 'bchw', (shape[2], shape[3])
        else:
            raise ValueError(f"Unsupported number of dimensions: {ndim}")

    @classmethod
    def convert_shape_type(cls, image, dst_shape_type='bhwc'):
        """
        调整图像数据的形状。

        参数:
        - image: 输入的图像数据。
        - dst_shape_type: 目标形状。

        返回:
        - 调整后的图像数据。
        """
        if dst_shape_type is None:
            dst_shape_type = 'bhwc'
        if dst_shape_type not in cls.valid_shapes:
            raise ValueError(f"Invalid shape: {dst_shape_type}. Supported shapes are {cls.valid_shapes}.")

        src_shape, _ = cls.check_shape(image)
        if src_shape == "bhw":
            src_shape = "chw"  # 假定调用者确定输入的一定是image而不是mask，就把第一个维度看做c而不是b

        # 定义从输入形状到目标形状的映射逻辑
        if src_shape == 'hwc' and dst_shape_type == 'hwc':
            pass  # 已经是 hwc 形状
        elif src_shape == 'hwc' and dst_shape_type == 'chw':
            image = cls._transpose(image, (2, 0, 1))  # 转置到 chw 形状
        elif src_shape == 'hwc' and dst_shape_type == 'bhwc':
            image = image[None, ...]  # 增加批次
        elif src_shape == 'hwc' and dst_shape_type == 'bchw':
            image = cls._transpose(image, (2, 0, 1))[None, ...]  # 转置到 chw 形状然后增加批次

        elif src_shape == 'chw' and dst_shape_type == 'hwc':
            image = cls._transpose(image, (1, 2, 0))  # 转置到 hwc 形状
        elif src_shape == 'chw' and dst_shape_type == 'chw':
            pass  # 已经是 chw 形状
        elif src_shape == 'chw' and dst_shape_type == 'bhwc':
            image = cls._transpose(image, (1, 2, 0))[None, ...]  # 转置到 hwc 形状然后增加批次
        elif src_shape == 'chw' and dst_shape_type == 'bchw':
            image = image[None, ...]  # 增加批次

        elif src_shape == 'bhwc' and dst_shape_type == 'hwc':
            image = image[0, ...]  # 去掉批次
        elif src_shape == 'bhwc' and dst_shape_type == 'chw':
            image = cls._transpose(image[0, ...], (2, 0, 1))  # 去掉批次后转置到 chw 
        elif src_shape == 'bhwc' and dst_shape_type == 'bhwc':
            pass  # 已经是 bhwc 形状
        elif src_shape == 'bhwc' and dst_shape_type == 'bchw':
            image = cls._transpose(image, (0, 3, 1, 2))  # 转置到 bchw 形状

        elif src_shape == 'bchw' and dst_shape_type == 'hwc':
            image = cls._transpose(image[0, ...], (1, 2, 0))  # 去掉批次后转置到 hwc 形状
        elif src_shape == 'bchw' and dst_shape_type == 'chw':
            image = image[0, ...]  # 去掉批次
        elif src_shape == 'bchw' and dst_shape_type == 'bhwc':
            image = cls._transpose(image, (0, 2, 3, 1))  # 转置到 bhwc 形状
        elif src_shape == 'bchw' and dst_shape_type == 'bchw':
            pass  # 已经是 bchw 形状

        elif src_shape == 'hw' and dst_shape_type == 'hwc':
            image = image[..., None]  # 增加末位颜色通道
        elif src_shape == 'hw' and dst_shape_type == 'chw':
            image = image[None, ...]  # 增加首位颜色通道
        elif src_shape == 'hw' and dst_shape_type == 'bhwc':
            image = image[None, ..., None]  # 首尾增加批次和颜色通道
        elif src_shape == 'hw' and dst_shape_type == 'bchw':
            image = image[None, None, ...]  # 前两位增加批次和颜色通道

        else:
            raise ValueError(f"Unsupported conversion from {src_shape} to {dst_shape_type}")

        return image


class FormatMask(FormatData):
    """
    一个用于格式化掩码数据的类，支持将不同类型的掩码数据转换为指定的数据类型和形状。
    """
    valid_shapes = ['hw', 'bhw', "hwc", 'chw', 'bhwc', 'bchw']

    @classmethod
    def _adjust_shape_type(cls, mask, dst_shape_type='bhw'):
        return cls.convert_shape_type(mask, dst_shape_type)  # 指向子类的 convert_shape_type 方法，方便外部调用

    @staticmethod
    def check_shape(mask):
        """
        检查掩码数据的形状，并返回一个描述形状的字符串。

        参数:
        - mask: 输入的掩码数据。

        返回:
        - str: 描述输入数据形状的字符串。
        """
        if not isinstance(mask, FormatData.valid_types):
            raise TypeError(f"Unsupported mask type: {type(mask)}")

        if isinstance(mask, Image.Image):
            # PIL 图像转换为 numpy 数组
            mask = np.array(mask)

        shape = mask.shape
        ndim = len(shape)

        # 假设最后一个维度是颜色通道
        channels = mask.shape[-1]
        """ Mask Shape Type 专用检测逻辑 """
        if ndim == 2:
            return 'hw', shape
        elif ndim == 3:
            if channels in [1, 3, 4]:
                return 'hwc', shape
            else:
                return 'bhw', shape  # Mask 默认首位不会是 channels
        elif ndim == 4:
            if channels in [1, 3, 4]:
                return 'bhwc', shape
            else:
                return 'bchw', shape
        else:
            raise ValueError(f"Unsupported number of dimensions: {ndim}")

    @classmethod
    def convert_shape_type(cls, mask, dst_shape_type='bhw'):
        """
        调整掩码数据的形状。

        参数:
        - mask: 输入的掩码数据。
        - dst_shape_type: 目标形状类型。

        返回:
        - 调整后的掩码数据。
        """
        if dst_shape_type is None:
            dst_shape_type = 'bhw'
        if dst_shape_type not in cls.valid_shapes:
            raise ValueError(f"Invalid shape: {dst_shape_type}. Supported Mask shapes are {cls.valid_shapes}.")

        src_shape, _ = cls.check_shape(mask)
        logger.debug(f"Converting mask shape from {src_shape} to {dst_shape_type}")

        # 定义从输入形状到目标形状的映射逻辑，增加和减少维度均使用索引操作兼容 Numpy、Pytorch 库
        if src_shape == 'hw' and dst_shape_type == 'hw':
            pass  # 已经是 hw 形状
        elif src_shape == 'hw' and dst_shape_type == 'bhw':
            mask = mask[None, ...]  # 增加批次
        elif src_shape == 'hw' and dst_shape_type == 'hwc':
            mask = mask[..., None]  # 增加通道
            mask = cls.repeat_dims(mask, (1, 1, 3))  # 重复颜色通道
        elif src_shape == 'hw' and dst_shape_type == 'bhwc':
            mask = mask[None, ..., None]  # 首尾增加批次和颜色通道
            mask = cls.repeat_dims(mask, (1, 1, 1, 3))  # 重复颜色通道
        elif src_shape == 'hw' and dst_shape_type == 'bchw':
            mask = mask[None, None, ...]  # 增加前两位批次和颜色通道
            mask = cls.repeat_dims(mask, (1, 3, 1, 1))  # 重复颜色通道

        elif src_shape == 'bhw' and dst_shape_type == 'hw':
            mask = mask[0, ...]  # 去掉首位批次
        elif src_shape == 'bhw' and dst_shape_type == 'bhw':
            pass  # 已经是 bhw 形状
        elif src_shape == 'bhw' and dst_shape_type == 'hwc':
            mask = mask[0, ..., None]  # 去掉首位批次同时末位增加颜色通道
            mask = cls.repeat_dims(mask, (1, 1, 3))  # 重复颜色通道
        elif src_shape == 'bhw' and dst_shape_type == 'bhwc':
            mask = mask[..., None]  # 增加颜色通道
            mask = cls.repeat_dims(mask, (1, 1, 1, 3))  # 重复颜色通道
        elif src_shape == 'bhw' and dst_shape_type == 'bchw':
            mask = mask[:, None, ...]  # 在第2位增加颜色通道
            mask = cls.repeat_dims(mask, (1, 3, 1, 1))  # 重复颜色通道

        elif src_shape == 'hwc' and dst_shape_type == 'hw':
            mask = mask[..., 0]  # 去掉末位颜色通道
        elif src_shape == 'hwc' and dst_shape_type == 'bhw':
            mask = mask[None, ..., 0]  # 去掉末位颜色通道并增加批次通道
        elif src_shape == 'hwc' and dst_shape_type == 'hwc':
            pass # 已经是 hwc 形状
        elif src_shape == 'hwc' and dst_shape_type == 'bhwc':
            mask = mask[None, ...]  # 增加批次
        elif src_shape == 'hwc' and dst_shape_type == 'bchw':
            mask = cls._transpose(mask, (2, 0, 1))[None, ...]  # 转置并增加批次

        elif src_shape == 'bhwc' and dst_shape_type == 'hw':
            mask = mask[..., 0][None, ...]  # 去掉末位颜色通道并增加批次通道和首位批次
        elif src_shape == 'bhwc' and dst_shape_type == 'bhw':
            mask = mask[..., 0]  # 去掉末位颜色通道
        elif src_shape == 'bhwc' and dst_shape_type == 'hwc':
            mask = mask[0, ...]  # 去掉首位批次
        elif src_shape == 'bhwc' and dst_shape_type == 'bhwc':
            pass  # 已经是 bhwc 形状
        elif src_shape == 'bhwc' and dst_shape_type == 'bchw':
            mask = cls._transpose(mask, (0, 3, 1, 2))  # 转置成 bchw 形状

        elif src_shape == 'bchw' and dst_shape_type == 'hw':
            mask = mask[0, 0, ...]  # 去掉前两位批次和颜色通道
        elif src_shape == 'bchw' and dst_shape_type == 'bhw':
            mask = mask[:, 0, ...]  # 去掉第二位颜色通道
        elif src_shape == 'bchw' and dst_shape_type == 'hwc':
            mask = mask[0, ...]  # 去掉首位批次
            mask = cls._transpose(mask, (1, 2, 0))  # 转置成 hwc 形状
        elif src_shape == 'bchw' and dst_shape_type == 'bhwc':
            mask = cls._transpose(mask, (0, 2, 3, 1))  # 转置成 bhwc 形状
        elif src_shape == 'bchw' and dst_shape_type == 'bchw':
            pass  # 已经是 bchw 形状

        else:
            raise ValueError(f"Unsupported conversion from {src_shape} to {dst_shape_type}")

        return mask


try:
    import cv2
    _has_cv2 = True
except ImportError:
    _has_cv2 = False

try:
    import torch
    import torch.nn.functional as F
    _has_torch = True
except ImportError:
    _has_torch = False

from .ops_math import OpsMath

# 定义一个元类来处理类级别的 __getattr__
class ResizeMeta(type):
    def __new__(cls, name, bases, attrs):
        # 创建新类
        new_class = super().__new__(cls, name, bases, attrs)
        
        # 在类创建时静态化所有方法
        for method_name in new_class.METHODS:
            # 使用闭包捕获当前 method_name
            def create_method(current_method_name):
                if current_method_name.startswith("align"):
                    return lambda source, width, height, resampler=None, is_mask=False, mapping=False, *, src_format=None: new_class._process(
                        source, width, height, current_method_name, resampler, is_mask, mapping,
                        src_format=src_format
                    )
                else:
                    return lambda source, width, height, resampler="bicubic", is_mask=False, mapping=False, *, src_format=None: new_class._process(
                        source, width, height, current_method_name, resampler, is_mask, mapping,
                        src_format=src_format
                    )
            
            # 创建方法并设置属性
            method = create_method(method_name)
            setattr(new_class, method_name, method)
        
        return new_class

class OpsResize(metaclass=ResizeMeta): # 使用元类
    # 明确定义可选的方法
    METHODS: List[str] = ["just_resize", 
                # crop 模式：按目标区域 cover 缩放，溢出部分先裁剪，再按位置填充
                "crop_center",  # 完全中心对齐
                "crop_left", "crop_top", "crop_right", "crop_bottom",  # 单边+中心对齐
                "crop_topleft", "crop_topright", "crop_bottomleft", "crop_bottomright",  # 双邻边对齐
                # fill 模式：按目标区域 contain 缩放，按位置填充
                "fill_center",  # 完全中心对齐
                "fill_left", "fill_top", "fill_right", "fill_bottom",  # 单边+中心对齐
                "fill_topleft", "fill_topright", "fill_bottomleft", "fill_bottomright",  # 双邻边对齐
                # align 模式：不缩放原像素，按位置对齐目标区域，溢出部分裁剪，再按位置填充
                "align_center",  # 完全中心对齐
                "align_left", "align_top", "align_right", "align_bottom",  # 单边+中心对齐
                "align_topleft", "align_topright", "align_bottomleft", "align_bottomright"  # 双邻边对齐
                ]
    # 使用字典精确映射插值模式。键为 torch 插值模式，值为 cv2 插值模式
    RESAMPLER_MAP: Dict[str, int] = { # 明确指定值类型为 int，因为 cv2 常量是整数
        'nearest': cv2.INTER_NEAREST,  # 最邻近插值。最快，无加权计算
        'nearest-exact': cv2.INTER_NEAREST_EXACT,  # 精确最近邻插值。与nearest速度接近，精确像素索引映射（PyTorch 1.10 + 和 OpenCV 4.5 + 支持）
        'bilinear': cv2.INTER_LINEAR,  # 双线性插值。 4邻域加权，速度快于area/bicubic
        'area': cv2.INTER_AREA,  # 区域插值（基于像素面积重采样）。区域像素平均，适用于缩小，速度慢于bilinear
        'bicubic': cv2.INTER_CUBIC,  # 双三次插值。16邻域加权，细节保留更好，速度较慢
        'lanczos': cv2.INTER_LANCZOS4  # Lanczos 插值。64邻域加权，画质最优但速度最慢（torch 不支持 lanczos，实际执行中自动切换为 bicubic，可考虑手动实现）
    }
    ORIENTATION: List[str] = ["auto", "vertical", "horizontal"]
    RATIOS: List[str] = ["1:1", "4:3", "3:2", "8:5", "16:9", "2:1"]
    name = "Operations Resize"

    # 移除原来的 @classmethod __getattr__，因为逻辑已移到元类中

    @classmethod
    def _prepare(cls, source, format_fn, is_mask=False, *, src_format=None):
        # 获取所有必要信息
        src_format, size, _, src_otype, src_dtype = OpsVisionFormat.check(
            source, is_mask=is_mask, extra=True, src_format=src_format
        )  # _ 省略掉的是 src_shape 即源数据的 shape 属性。PIL 图像该属性是 (w, h) 格式的 size，而张量图像该属性还包含了 batch, channels 等信息
        src_height, src_width = size  # size 是 OpsVisionFormat 格式化的 (h, w) 元组
        # 确定后端
        backend = "torch" if "torch" in str(src_otype).lower() else "numpy"
        dst_format = "bchw" if backend == "torch" else "bhwc"  # 调整到 torch.nn.functional 或 cv2 的输入格式
        # 执行格式转换，保持数据类型不变，避免影响精度（创建副本）
        data = format_fn(source, dst_format=dst_format, dst_dtype=backend, copy=True,
                         src_format=src_format)
        # torch 后端几何内核只接受浮点：整数输入先按固定范围 pixel 模式升 float32，
        # 恢复时由 _process 尾部按 src_dtype 严格回转（ndim 家族不变）。
        if backend == "torch" and isinstance(data, torch.Tensor) and data.dtype in (
            torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.bool,
        ):
            data = OpsVisionFormat._convert_pixel(data, torch.float32)
        # 后续需要的元数据
        meta = (src_format, src_width, src_height, src_dtype)
        return data, backend, meta

    @classmethod
    def _resize_core(cls, data, dst_width, dst_height, resampler, backend, is_mask):
        # 掩码强制使用最近邻插值
        if is_mask:
            resampler = "nearest-exact"

        mode = resampler if resampler in cls.RESAMPLER_MAP.keys() else "bilinear"

        # 路由到具体后端
        if backend == "torch":
            if _has_torch:
                return cls._resize_torch(data, dst_width, dst_height, mode)
            else:
                logger.debug(f"Will be Normalize convert to numpy, from {type(data)}")
                data = OpsType.convert(data, dtype="numpy", normalize=True)
        else:
            data = cls._resize_cv2(data, dst_width, dst_height, mode)
        return data


    @classmethod
    def _resize_torch(cls, data, width, height, resampler):
        # 这行代码决定了传递给 F.interpolate 的 mode 参数
        # 注意：'lanczos' 会被映射为 'bicubic'，'area' 不会走 F.interpolate
        mode = resampler if resampler in cls.RESAMPLER_MAP.keys() and resampler != "lanczos" else "bicubic"
        # 特殊插值处理
        if resampler == 'area':
            return F.adaptive_avg_pool2d(data, (height, width))

        # 定义支持 align_corners 的 PyTorch 插值模式
        align_corners_modes = {'linear', 'bilinear', 'bicubic', 'trilinear'}

        # 准备传递给 F.interpolate 的关键字参数
        interpolate_kwargs = {
            'size': (height, width),
            'mode': mode
        }

        # 只有在模式支持时才添加 align_corners 参数
        # False 是一个常见的默认值，用于这些模式
        if mode in align_corners_modes:
            interpolate_kwargs['align_corners'] = False

        # 执行插值
        return F.interpolate(data, **interpolate_kwargs)

    @classmethod
    def _resize_cv2(cls, data, width, height, resampler):
        # 插值模式映射
        interp = cls.RESAMPLER_MAP.get(resampler, cv2.INTER_CUBIC)
        # 高效的批量处理 (注意：cv2.resize 通常不直接处理批量，需要循环)
        # 假设 data 是 BHWC 格式
        resized_batch = []
        for img in data: # data shape like (B, H, W, C)
            resized_img = cv2.resize(img, (width, height), interpolation=interp)
            resized_batch.append(resized_img)
        # 堆叠回批量维度
        return np.stack(resized_batch, axis=0) # Result shape (B, H_new, W_new, C)

    # 核心方法进一步优化
    @classmethod
    def _core_crop(cls, data, dst_width, dst_height, resampler, backend, src_width, src_height, position, is_mask):
        # 安全计算宽高比
        src_ratio = src_width / src_height
        dst_ratio = dst_width / dst_height
        # 计算裁剪尺寸（限制在原始尺寸内）
        if src_ratio > dst_ratio:
            crop_h = min(src_height, src_height)
            crop_w = min(src_width, int(crop_h * dst_ratio))
        else:
            crop_w = min(src_width, src_width)
            crop_h = min(src_height, int(crop_w / dst_ratio))
        # 安全位置计算 (裁剪起始点)
        def calc_crop_position(axis_max_val, crop_val, axis_name):
            """计算裁剪起始点
            axis_max_val: 原始图像该轴的尺寸 (src_width 或 src_height)
            crop_val: 要裁剪的尺寸 (crop_w 或 crop_h)
            axis_name: 'x' 或 'y'
            position: 整体的位置字符串 (如 'topright')
            """
            # X轴逻辑 (左右)
            if axis_name == 'x':
                if "left" in position:
                    return 0
                if "right" in position:
                    return max(0, axis_max_val - crop_val)
                # 默认居中
                return max(0, (axis_max_val - crop_val) // 2)
            # Y轴逻辑 (上下)
            elif axis_name == 'y':
                if "top" in position:
                    return 0
                if "bottom" in position:
                    return max(0, axis_max_val - crop_val)
                # 默认居中
                return max(0, (axis_max_val - crop_val) // 2)
            else:
                # 默认居中 (健壮性)
                return max(0, (axis_max_val - crop_val) // 2)

        x = calc_crop_position(src_width, crop_w, 'x')
        y = calc_crop_position(src_height, crop_h, 'y')
        # 安全裁剪 (注意索引顺序与后端格式匹配 BHWC or BCHW)
        if backend == "torch":
            # 假设 _prepare 转换为 BCHW
            cropped = data[:, :, y:y+crop_h, x:x+crop_w] 
        else:
            # 假设 _prepare 转换为 BHWC
            cropped = data[:, y:y+crop_h, x:x+crop_w, :] 
        # 精确调整大小
        return cls._resize_core(
            cropped, dst_width, dst_height, resampler, backend, is_mask
        )

    @classmethod
    def _core_fill(cls, data, dst_width, dst_height, resampler, backend, src_width, src_height, position, is_mask):
        # 计算缩放比例
        scale = min(dst_width / max(src_width, 1), 
                   dst_height / max(src_height, 1)) # 防止除以零
        new_w = int(src_width * scale)
        new_h = int(src_height * scale)
        # 缩放
        scaled = cls._resize_core(data, new_w, new_h, resampler, backend, is_mask)
        # 安全位置计算 (填充后图像在目标画布上的放置点)
        def calc_fill_position(axis_max_val, size_val, axis_name):
            """计算填充后图像在目标画布上的放置起始点
            axis_max_val: 目标画布该轴的尺寸 (dst_width 或 dst_height)
            size_val: 填充后图像的尺寸 (new_w 或 new_h)
            axis_name: 'x' 或 'y'
            position: 整体的位置字符串 (如 'topright')
            """
            # X轴逻辑 (左右)
            if axis_name == 'x':
                if "left" in position:
                    return 0
                if "right" in position:
                    return max(0, axis_max_val - size_val)
                # 默认居中
                return max(0, (axis_max_val - size_val) // 2)
            # Y轴逻辑 (上下)
            elif axis_name == 'y':
                if "top" in position:
                    return 0
                if "bottom" in position:
                    return max(0, axis_max_val - size_val)
                # 默认居中
                return max(0, (axis_max_val - size_val) // 2)
            else:
                # 默认居中 (健壮性)
                return max(0, (axis_max_val - size_val) // 2)

        x = calc_fill_position(dst_width, new_w, 'x')
        y = calc_fill_position(dst_height, new_h, 'y')
        # 创建目标容器 (注意形状和索引顺序与后端格式匹配)
        if backend == "torch":
            try:
                import torch
                # 假设输入/输出是 BCHW
                target = torch.zeros(
                    data.shape[0], data.shape[1], dst_height, dst_width, 
                    dtype=scaled.dtype, device=scaled.device if hasattr(scaled, 'device') else None # 安全获取设备
                )
                target[:, :, y:y+new_h, x:x+new_w] = scaled
            except ImportError:
                raise ImportError("Torch backend requires torch to be installed.")
        else:
            # 假设输入/输出是 BHWC
            target = np.zeros(
                (data.shape[0], dst_height, dst_width, data.shape[-1] if data.ndim > 2 else 1), # 安全获取通道数
                dtype=scaled.dtype
            )
            target[:, y:y+new_h, x:x+new_w, :] = scaled
        return target

    @classmethod
    def _core_align(cls, data, dst_width, dst_height, backend, src_width, src_height, position):
        # 安全计算裁剪尺寸 (裁剪尺寸不能超过源图和目标图)
        crop_w = min(src_width, dst_width)
        crop_h = min(src_height, dst_height)
        # 如果只有 "center" 或没有指定 top/bottom，则 Y 轴也居中 (由水平方向的默认值或 center 决定)
        # 如果同时指定了如 "topright"，则 x 取 right 逻辑，y 取 top 逻辑，符合预期

        # 注意：如果 position 是 "topright"，上面的逻辑是：
        # 1. 执行 if "left": ... elif "right": ... 分支，确定 x 坐标 (start 变量被赋值)
        # 2. 执行 if "top": ... 分支，覆盖 start 的值，确定 y 坐标
        # 这对于 x 和 y 坐标是独立计算的，但对于单个 start 变量，后一个会覆盖前一个。
        # 因此，我们需要分别为 x 和 y 计算。

        # 让我们重新设计这个函数，使其返回 x, y 坐标
        # 或者，更简单地，在调用时分别计算 x 和 y

        # 回到原始设计，calc_align_position 和 calc_place_position 应该分别计算 x 和 y
        # 但原始代码只传入了 max_val, crop_val，没有区分是 x 还是 y
        # 最简单的修复是让函数内部根据 max_val 是 src/dst width/height 来判断，
        # 但这不够清晰。更好的方法是像之前建议的那样，传入 axis_name。

        # 为了最小化改动并修复 bug，我们采用一个折衷方案：
        # 在 _core_align 内部直接实现正确的逻辑，而不是依赖这个可能混淆的函数。

        # 但是，为了兼容你之前的修改尝试，我们还是提供一个更清晰的内部函数定义
        # 并在下面直接使用正确的逻辑。

        # --- 结论：直接在下面实现清晰的逻辑 ---
        # --- 正确的 X 坐标计算逻辑 ---
        def calc_x_position(max_width, crop_width):
            if "left" in position:
                return 0
            elif "right" in position:
                return max(0, max_width - crop_width)
            else: # center or unspecified
                return max(0, (max_width - crop_width) // 2)

        # --- 正确的 Y 坐标计算逻辑 ---
        def calc_y_position(max_height, crop_height):
            if "top" in position:
                return 0
            elif "bottom" in position:
                return max(0, max_height - crop_height)
            else: # center or unspecified
                return max(0, (max_height - crop_height) // 2)
        # --- 修复结束 ---

        # 计算在源图上的裁剪起始点 (x0, y0)
        x0 = calc_x_position(src_width, crop_w)
        y0 = calc_y_position(src_height, crop_h)

        # 安全裁剪 (注意索引顺序与后端格式匹配 BHWC or BCHW)
        if backend == "torch":
             # 假设 _prepare 转换为 BCHW (Batch, Channel, Height, Width)
            cropped = data[:, :, y0:y0+crop_h, x0:x0+crop_w]
        else:
             # 假设 _prepare 转换为 BHWC (Batch, Height, Width, Channel)
            cropped = data[:, y0:y0+crop_h, x0:x0+crop_w, :]
        
        # 计算在目标画布上的放置起始点 (x_start, y_start)
        # 注意：裁剪下来的图像尺寸是 (crop_h, crop_w)
        x_start = calc_x_position(dst_width, crop_w) # 使用裁剪后的宽度
        y_start = calc_y_position(dst_height, crop_h) # 使用裁剪后的高度

        # 创建目标容器 (注意形状和索引顺序与后端格式匹配)
        if backend == "torch":
            try:
                import torch
                # 假设输入/输出是 BCHW
                target = torch.zeros(
                    data.shape[0], data.shape[1], dst_height, dst_width,
                    dtype=cropped.dtype, device=cropped.device if hasattr(cropped, 'device') else None # 安全获取设备
                )
                # 将裁剪后的图像粘贴到目标画布的计算位置
                target[:, :, y_start:y_start+crop_h, x_start:x_start+crop_w] = cropped
            except ImportError:
                raise ImportError("Torch is not installed.")
        else:
             # 假设输入/输出是 BHWC
            target = np.zeros(
                (data.shape[0], dst_height, dst_width, data.shape[-1] if data.ndim > 2 else 1), # 安全获取通道数
                dtype=cropped.dtype
            )
            # 将裁剪后的图像粘贴到目标画布的计算位置
            target[:, y_start:y_start+crop_h, x_start:x_start+crop_w, :] = cropped
            
        return target

    @classmethod
    def _process(cls, source, dst_width, dst_height, operation, resampler="bicubic", is_mask=False, mapping=False, *, src_format=None):
        # 选择格式转换函数
        format_fn = OpsVisionFormat.mask if is_mask else OpsVisionFormat.image
        # 准备数据和元数据
        prepared_source, backend, meta = cls._prepare(source, format_fn, is_mask, src_format=src_format)
        src_format, src_width, src_height, src_dtype = meta  # 一次性解包需要的元数据
        # 防御式取值：PIL 输入无 .shape（只有 .size 属性），无条件求值会崩。
        _src_shape = getattr(source, 'shape', None) or getattr(source, 'size', None)
        _prep_shape = getattr(prepared_source, 'shape', None)
        logger.debug(f"Source shape: {_src_shape}, Prepared shape: {_prep_shape}, Backend: {backend}, format: {src_format}, width: {src_width}, height: {src_height}, dtype: {src_dtype}")
        logger.debug(f"Operation: {operation}, Resampler: {resampler}, is_mask: {is_mask}, Mapping: {mapping}")
        # numpy 单通道 (...,1) 经 cv2 会丢末维（含 _core_fill/_core_align 嵌套调用）：
        # 胶水段预扩为 3 通道、回程收回单通道，几何内核不改。
        _c1_expanded = (
            backend == "numpy" and isinstance(prepared_source, np.ndarray)
            and prepared_source.ndim == 4 and prepared_source.shape[-1] == 1
        )
        if _c1_expanded:
            prepared_source = np.repeat(prepared_source, 3, axis=-1)
        # 路由到对应操作
        if operation == "just_resize":
            result = cls._resize_core(
                prepared_source, dst_width, dst_height, resampler, backend, is_mask
            )
        elif operation.startswith("crop"):
            # position = operation.split("_")[1] or "center" # 更健壮的分割方式
            parts = operation.split("_", 1) # Split only on the first underscore
            position = parts[1] if len(parts) > 1 else "center"
            result = cls._core_crop(
                prepared_source, dst_width, dst_height, resampler, backend, src_width, src_height, position, is_mask
            )
        elif operation.startswith("fill"):
            # position = operation.split("_")[1] or "center"
            parts = operation.split("_", 1)
            position = parts[1] if len(parts) > 1 else "center"
            result = cls._core_fill(
                prepared_source, dst_width, dst_height, resampler, backend, src_width, src_height, position, is_mask
            )
        elif operation.startswith("align"):
            # position = operation.split("_")[1] or "center"
            parts = operation.split("_", 1)
            position = parts[1] if len(parts) > 1 else "center"
            result = cls._core_align(
                prepared_source, dst_width, dst_height, backend, src_width, src_height, position
            )  # align 模式不需要像素缩放，因此不需要 resampler，也不需要 is_mask
        else:
            raise ValueError(f"未知操作: {operation}")
        # 回收预扩的 3 通道为单通道；兜底补回 cv2 丢末维的 3D 结果。
        if _c1_expanded and isinstance(result, np.ndarray) and result.ndim == 4 and result.shape[-1] == 3:
            result = result[..., :1]
        elif backend == "numpy" and isinstance(result, np.ndarray) and result.ndim == 3 and prepared_source.ndim == 4:
            result = result[..., None]
        # 恢复原始格式和数据类型，与格式化不触碰数据类型不同，这里需要严格的恢复原始格式和数据类型
        
        dst_range_name = OpsType.get_dtype_name(result.dtype)
        if mapping: # 将插值后的数据按实际范围映射回数据类型范围
            # 将插值后的数据按实际范围映射回数据类型范围
            result = OpsMath.adaptive_mapping(result, source, ref_range_name=dst_range_name, dst_range_name=dst_range_name)
        elif OpsType.is_float_dtype(dst_range_name):
            # float 结果按 pixel [0, 1] 钳制（原 "pixel" 语义保留）
            result = OpsMath.clamp(result, 0.0, 1.0)
        else:
            # 整数结果必须用整数界 clamp 并强制回原 dtype：
            # float 界会把 uint8 提升为 float64，随后恢复时落入 float64 的
            # (None, None) 区间而崩；整数界 + 回投原 dtype 消除该链。
            _kind, _bits, _signed = OpsVisionFormat._pixel_dtype_info(dst_range_name)
            if _kind != 'int':
                raise ValueError(f"不支持的结果 dtype 做整数钳制: {dst_range_name}")
            _lo, _hi = OpsVisionFormat._pixel_int_range(_bits, _signed)
            _orig_dtype = result.dtype
            result = OpsMath.clamp(result, int(_lo), int(_hi))
            if isinstance(result, np.ndarray):
                result = result.astype(_orig_dtype, copy=False)
            elif isinstance(result, torch.Tensor):
                result = result.to(dtype=_orig_dtype)
        # 恢复严格按 src_format/src_dtype（pixel 模式固定范围），保持输入 ndim 家族。
        # 回程声明：result 源布局由后端构造确定（torch 恒 bchw / numpy 恒 bhwc），显式声明防再次启发式误读。
        return format_fn(result, dst_format=src_format, dst_dtype=src_dtype,
                         src_format='bchw' if backend == 'torch' else 'bhwc')

'''
class OpsResize:
    METHODS = ["just_resize", "crop_center", "crop_topleft", "crop_topright", "crop_bottomleft", "crop_bottomright", "fill_center", "fill_topleft", "fill_topright", "fill_bottomleft", "fill_bottomright", "align_center", "align_topleft", "align_topright", "align_bottomleft", "align_bottomright"]
    RESAMPLES = ['nearest-exact', 'bilinear', 'area', 'bicubic', 'lanczos']
    ORIENTATION = ["auto", "vertical", "horizontal"]
    RATIOS = ["1:1", "4:3", "3:2", "8:5", "16:9", "2:1"]  # 常见长短边比，用于快速选择调整形状的方法

    name = "Operations Resize"
    def __init__(self):
        self.name = self.__class__.name

    @classmethod
    def _prepare(cls, data):
        """格式化图像或掩码为bchw形状的torch张量"""
        original_class, original_dtype = FormatData.check_data(data)
        is_mask = False
        original_shape_type = None
        original_shape = None

        if isinstance(data, Image.Image):
            is_mask = False
            original_shape_type = "wh"
            original_shape = data.size
            # data = FormatData._prepare(data, original_class, dst_shape_type="bchw")
            return data, is_mask, original_shape_type, original_shape, original_dtype

        original_shape = data.shape
        original_dtype = data.dtype
        ndim = len(data.shape)
        
        # 检查是否为mask类型
        if ndim == 2 or (ndim == 3 and data.shape[-1] not in [1, 3, 4]) or data.dtype == torch.bool:
            # 格式化掩码
            is_mask = True
            original_shape_type, _ = FormatMask.check_shape(data)
            data = FormatMask.to_torch(data, dst_shape_type="bchw")
            # 将布尔类型转为uint8
            if original_dtype == np.bool_:
                data = data.astype(np.uint8)
            if original_dtype == torch.bool:
                data = data.to(torch.uint8)
        else:
            original_shape_type, _ = FormatImage.check_shape(data)
            if not isinstance(original_class, torch.Tensor) or ndim != 4 or data.shape[1] not in [1, 3, 4]:
                # 格式化图像
                data = FormatImage.to_torch(data, dst_shape_type="bchw")
        logger.debug(f"{cls.name}._prepare data shape: {data.shape}, dtype: {data.dtype}, data: {data}")
        logger.debug(f"{cls.name}._prepare data min_value: {torch.min(data).item()}, max_value: {torch.max(data).item()}")
        logger.debug(f"{cls.name}._prepare data is_mask: {is_mask}, original_shape_type: {original_shape_type}, original_shape: {original_shape}, original_dtype: {original_dtype}")
        return data, is_mask, original_shape_type, original_shape, original_dtype

    @classmethod
    def _check_resample_method(cls, resample_method):
        """检查插值方法是否有效"""
        cls.METHOD = ['nearest-exact', 'bilinear', 'area', 'bicubic', 'lanczos', 'bislerp']  # 添加 bislerp 方法
        if resample_method.lower() not in cls.METHOD:
            raise ValueError(f"无效的插值方法: {resample_method}. 有效的插值方法包括: {cls.METHOD}.")

    @classmethod
    def _resize(cls, data, width, height, resample_method="bicubic"):
        """使用torch和torchvision库调整图像大小"""
        logger.debug(f"{cls.name}._resize data shape: {data.shape}, width: {width}, height: {height}, resample_method: {resample_method}")
        cls._check_resample_method(resample_method)

        # 选择插值方法
        if resample_method.lower() == "lanczos":
            resized_data = lanczos(data, width, height)
        elif resample_method.lower() == "bislerp":
            resized_data = bislerp(data, width, height)
        else:
            # 对于其他方法，使用 torch 的 interpolate 函数
            resized_data = torch.nn.functional.interpolate(data, size=(height, width), mode=resample_method)

        return resized_data

    @classmethod
    def _restore_shape_and_dtype(cls, data, is_mask, original_shape_type, original_shape, original_dtype):
        """
        恢复图像或掩码的原始形状和数据类型。

        :param data: 调整大小并填充后的图像或掩码数据。
        :param is_mask: 是否是掩码。
        :param original_shape_type: 原始形状的字符串标识，如 'hw', 'bhw', 'hwc', 'bchw', 'bhwc'。
        :param original_shape: 原始数据的维度数。
        :param original_dtype: 原始数据类型。
        :return: 恢复形状和数据类型的图像或掩码数据。
        """
        # 根据 original_dtype 校正像素值
        if isinstance(original_dtype, torch.dtype):
            data = FormatImage.to_torch(data, original_shape_type, original_dtype) if not is_mask else FormatMask.to_torch(data, original_shape_type, original_dtype)
            if original_dtype == torch.bool:
                pass
            elif original_dtype == torch.uint8:
                data = torch.clamp(data, 0, 255)
            else:
                data = torch.clamp(data, 0, 1)
        elif isinstance(original_dtype, np.dtype):
            data = FormatImage.to_np(data, original_shape_type, original_dtype) if not is_mask else FormatMask.to_np(data, original_shape_type, original_dtype)
            if original_dtype == np.bool8:
                pass
            elif original_dtype == np.uint8:
                data = np.clip(data, 0, 255)
            else:
                data = np.clip(data, 0, 1)
        """
        # 根据原始形状恢复数据
        if original_shape_type == 'hw':
            # 单通道掩码，形状为 (h, w)
            data = data.squeeze(0).squeeze(0)
        elif original_shape_type == 'bhw':
            # 批量单通道掩码，形状为 (b, h, w)
            data = data.squeeze(1)
        elif original_shape_type == 'hwc':
            # 单张图像，形状为 (h, w, c)
            data = data.squeeze(0).permute(1, 2, 0)
        elif original_shape_type == 'bchw':
            # 批量图像，形状为 (b, c, h, w)
            data = data
        elif original_shape_type == 'bhwc':
            # 批量图像，形状为 (b, h, w, c)
            data = data.permute(0, 2, 3, 1)
        
        # 恢复数据类型
        if isinstance(original_dtype, torch.dtype):
            data = data.type(original_dtype)
        elif isinstance(original_dtype, np.dtype):
            data = data.astype(original_dtype)
        """
        return data

    @staticmethod
    def just_resize(data, width, height, resample_method="bicubic"):
        """直接调整图像大小"""
        data, is_mask, original_shape_type, original_shape, original_dtype = OpsResize._prepare(data)
        OpsResize._check_resample_method(resample_method)
        
        # 调整图像大小
        resized_data = OpsResize._resize(data, width, height, resample_method)
        
        # 恢复原始形状和数据类型
        resized_data = OpsResize._restore_shape_and_dtype(resized_data, is_mask, original_shape_type, original_shape, original_dtype)
        
        return resized_data

    @staticmethod
    def crop_topleft(data, width, height, resample_method="bicubic"):
        """
        从图像的左上角开始裁剪，并调整大小到指定的宽度和高度。

        :param data: 输入的图像数据，形状为 (b, c, h, w) 的 Tensor。
        :param width: 目标宽度。
        :param height: 目标高度。
        :param resample_method: 重采样方法，默认为 "bicubic"。
        :return: 裁剪并调整大小后的图像数据，形状为 (b, c, height, width) 的 Tensor。
        """
        data, is_mask, original_shape_type, original_shape, original_dtype = OpsResize._prepare(data)
        OpsResize._check_resample_method(resample_method)

        # 获取原始图像的尺寸
        old_width = data.shape[3]
        old_height = data.shape[2]
        old_aspect = old_width / old_height
        new_aspect = width / height

        # 计算裁剪的宽度和高度
        if old_aspect > new_aspect:
            # 宽度大于目标宽高比，需要裁剪宽度
            crop_width = int(old_height * new_aspect)
            cropped_data = data[:, :, :, :crop_width]
        elif old_aspect < new_aspect:
            # 高度大于目标宽高比，需要裁剪高度
            crop_height = int(old_width / new_aspect)
            cropped_data = data[:, :, :crop_height, :]
        else:
            # 宽高比相同，不需要裁剪
            cropped_data = data

        # 调整图像大小
        resized_data = OpsResize._resize(cropped_data, width, height, resample_method)

        # 恢复原始形状和数据类型
        logger.info(f"OpsResize crop_topleft restore args. resized_data.shape: {resized_data.shape}, is_mask: {is_mask}, original_shape_type: {original_shape_type}, original_shape: {original_shape}, original_dtype: {original_dtype}")
        resized_data = OpsResize._restore_shape_and_dtype(resized_data, is_mask, original_shape_type, original_shape, original_dtype)

        return resized_data

    @staticmethod
    def crop_topright(data, width, height, resample_method="bicubic"):
        """
        从图像的右上角开始裁剪，并调整大小到指定的宽度和高度。

        :param data: 输入的图像数据，形状为 (b, c, h, w) 的 Tensor。
        :param width: 目标宽度。
        :param height: 目标高度。
        :param resample_method: 重采样方法，默认为 "bicubic"。
        :return: 裁剪并调整大小后的图像数据，形状为 (b, c, height, width) 的 Tensor。
        """
        data, is_mask, original_shape_type, original_shape, original_dtype = OpsResize._prepare(data)
        OpsResize._check_resample_method(resample_method)

        old_width = data.shape[3]
        old_height = data.shape[2]
        old_aspect = old_width / old_height
        new_aspect = width / height

        if old_aspect > new_aspect:
            # 宽度大于目标宽高比，需要裁剪宽度
            crop_width = int(old_height * new_aspect)
            cropped_data = data[:, :, :, -crop_width:]  # 从右边开始裁剪
        elif old_aspect < new_aspect:
            # 高度大于目标宽高比，需要裁剪高度
            crop_height = int(old_width / new_aspect)
            cropped_data = data[:, :, :crop_height, :]  # 保持顶部不变，不需要更改
        else:
            # 宽高比相同，不需要裁剪
            cropped_data = data

        resized_data = OpsResize._resize(cropped_data, width, height, resample_method)

        resized_data = OpsResize._restore_shape_and_dtype(resized_data, is_mask, original_shape_type, original_shape, original_dtype)

        return resized_data

    @staticmethod
    def crop_bottomleft(data, width, height, resample_method="bicubic"):
        """
        从图像的左下角开始裁剪，并调整大小到指定的宽度和高度。

        :param data: 输入的图像数据，形状为 (b, c, h, w) 的 Tensor。
        :param width: 目标宽度。
        :param height: 目标高度。
        :param resample_method: 重采样方法，默认为 "bicubic"。
        :return: 裁剪并调整大小后的图像数据，形状为 (b, c, height, width) 的 Tensor。
        """
        data, is_mask, original_shape_type, original_shape, original_dtype = OpsResize._prepare(data)
        OpsResize._check_resample_method(resample_method)

        old_width = data.shape[3]
        old_height = data.shape[2]
        old_aspect = old_width / old_height
        new_aspect = width / height

        # 计算裁剪的尺寸以匹配新的宽高比
        if old_aspect > new_aspect:
            # 宽度大于目标宽高比，需要裁剪宽度
            crop_height = old_height
            crop_width = int(crop_height * new_aspect)
            start_x = 0  # 从左边开始
            start_y = old_height - crop_height  # 从底部开始
        elif old_aspect < new_aspect:
            # 高度大于目标宽高比，需要裁剪高度
            crop_width = old_width
            crop_height = int(crop_width / new_aspect)
            start_x = 0  # 从左边开始
            start_y = old_height - crop_height  # 从底部开始
        else:
            # 宽高比相同，不需要裁剪
            crop_width = old_width
            crop_height = old_height
            start_x = 0
            start_y = 0

        cropped_data = data[:, :, start_y:start_y + crop_height, start_x:start_x + crop_width]

        # 确保裁剪后的图像按照正确的比例进行调整大小
        resized_data = OpsResize._resize(cropped_data, width, height, resample_method)

        resized_data = OpsResize._restore_shape_and_dtype(resized_data, is_mask, original_shape_type, original_shape, original_dtype)

        return resized_data

    @staticmethod
    def crop_bottomright(data, width, height, resample_method="bicubic"):
        """
        从图像的右下角开始裁剪，并调整大小到指定的宽度和高度。

        :param data: 输入的图像数据，形状为 (b, c, h, w) 的 Tensor。
        :param width: 目标宽度。
        :param height: 目标高度。
        :param resample_method: 重采样方法，默认为 "bicubic"。
        :return: 裁剪并调整大小后的图像数据，形状为 (b, c, height, width) 的 Tensor。
        """
        data, is_mask, original_shape_type, original_shape, original_dtype = OpsResize._prepare(data)
        OpsResize._check_resample_method(resample_method)

        old_width = data.shape[3]
        old_height = data.shape[2]
        old_aspect = old_width / old_height
        new_aspect = width / height

        if old_aspect > new_aspect:
            # 宽度大于目标宽高比，需要裁剪宽度
            crop_width = int(old_height * new_aspect)
            cropped_data = data[:, :, :, -crop_width:]  # 从右边开始裁剪
        elif old_aspect < new_aspect:
            # 高度大于目标宽高比，需要裁剪高度
            crop_height = int(old_width / new_aspect)
            cropped_data = data[:, :, -crop_height:, :]  # 从底部边界往上裁剪
        else:
            # 宽高比相同，不需要裁剪
            cropped_data = data

        resized_data = OpsResize._resize(cropped_data, width, height, resample_method)

        resized_data = OpsResize._restore_shape_and_dtype(resized_data, is_mask, original_shape_type, original_shape, original_dtype)

        return resized_data

    @staticmethod
    def crop_center(data, width, height, resample_method="bicubic"):
        """先根据目标宽高比裁剪中心部分，再调整大小"""
        data, is_mask, original_shape_type, original_shape, original_dtype = OpsResize._prepare(data)
        OpsResize._check_resample_method(resample_method)
        
        # 获取原始图像的尺寸
        old_width = data.shape[3]
        old_height = data.shape[2]
        old_aspect = old_width / old_height
        new_aspect = width / height

        # 计算裁剪的起始位置
        x = 0
        y = 0
        if old_aspect > new_aspect:
            # 宽度大于目标宽高比，需要裁剪两侧
            x = round((old_width - old_width * (new_aspect / old_aspect)) / 2)
        elif old_aspect < new_aspect:
            # 高度大于目标宽高比，需要裁剪上下
            y = round((old_height - old_height * (old_aspect / new_aspect)) / 2)

        # 裁剪中心部分
        cropped_data = data[:, :, y:old_height - y, x:old_width - x]

        # 调整图像大小
        resized_data = OpsResize._resize(cropped_data, width, height, resample_method)

        # 恢复原始形状和数据类型
        resized_data = OpsResize._restore_shape_and_dtype(resized_data, is_mask, original_shape_type, original_shape, original_dtype)
        
        return resized_data

    @staticmethod
    def fill_topleft(data, width, height, resample_method="bicubic"):
        """
        调整大小并将图像填充到与目标左上角对齐的位置。
        """
        data, is_mask, original_shape_type, original_shape, original_dtype = OpsResize._prepare(data)
        logger.debug(f"fill_topleft is_mask: {is_mask}, original_shape_type: {original_shape_type}, original_shape: {original_shape}, original_dtype: {original_dtype}")
        OpsResize._check_resample_method(resample_method)

        # 计算缩放因子
        scale_factor_w = width / data.shape[3]
        scale_factor_h = height / data.shape[2]
        scale_factor = min(scale_factor_w, scale_factor_h)

        # 计算调整后的尺寸
        resized_width = int(data.shape[3] * scale_factor)
        resized_height = int(data.shape[2] * scale_factor)

        # 调整图像大小
        resized_data = OpsResize._resize(data, resized_width, resized_height, resample_method)

        # 创建填充后的图像
        filled_data = resized_data.clone()

        # 计算需要填充的尺寸
        pad_left = 0
        pad_top = 0
        pad_right = max(width - resized_data.shape[3], 0)
        pad_bottom = max(height - resized_data.shape[2], 0)

        # 使用 F.pad 进行填充
        padding_params = [pad_left, pad_right, pad_top, pad_bottom]  # [left, right, top, bottom]
        filled_data = F.pad(filled_data, padding_params, mode='constant', value=0)

        # 恢复原始形状和数据类型
        filled_data = OpsResize._restore_shape_and_dtype(filled_data, is_mask, original_shape_type, original_shape, original_dtype)

        return filled_data

    @staticmethod
    def fill_topright(data, width, height, resample_method="bicubic"):
        data, is_mask, original_shape_type, original_shape, original_dtype = OpsResize._prepare(data)
        logger.debug(f"fill_topright is_mask: {is_mask}, original_shape_type: {original_shape_type}, original_shape: {original_shape}, original_dtype: {original_dtype}")
        OpsResize._check_resample_method(resample_method)

        scale_factor_w = width / data.shape[3]
        scale_factor_h = height / data.shape[2]
        scale_factor = min(scale_factor_w, scale_factor_h)

        resized_width = int(data.shape[3] * scale_factor)
        resized_height = int(data.shape[2] * scale_factor)

        resized_data = OpsResize._resize(data, resized_width, resized_height, resample_method)

        filled_data = resized_data.clone()

        pad_left = max(width - resized_data.shape[3], 0)
        pad_top = 0
        pad_right = 0
        pad_bottom = max(height - resized_data.shape[2], 0)

        padding_params = [pad_left, pad_right, pad_top, pad_bottom]
        filled_data = F.pad(filled_data, padding_params, mode='constant', value=0)

        filled_data = OpsResize._restore_shape_and_dtype(filled_data, is_mask, original_shape_type, original_shape, original_dtype)

        return filled_data

    @staticmethod
    def fill_bottomleft(data, width, height, resample_method="bicubic"):
        data, is_mask, original_shape_type, original_shape, original_dtype = OpsResize._prepare(data)
        logger.debug(f"fill_bottomleft is_mask: {is_mask}, original_shape_type: {original_shape_type}, original_shape: {original_shape}, original_dtype: {original_dtype}")
        OpsResize._check_resample_method(resample_method)

        scale_factor_w = width / data.shape[3]
        scale_factor_h = height / data.shape[2]
        scale_factor = min(scale_factor_w, scale_factor_h)

        resized_width = int(data.shape[3] * scale_factor)
        resized_height = int(data.shape[2] * scale_factor)

        resized_data = OpsResize._resize(data, resized_width, resized_height, resample_method)

        filled_data = resized_data.clone()

        pad_left = 0
        pad_top = max(height - resized_data.shape[2], 0)
        pad_right = max(width - resized_data.shape[3], 0)
        pad_bottom = 0

        padding_params = [pad_left, pad_right, pad_top, pad_bottom]
        filled_data = F.pad(filled_data, padding_params, mode='constant', value=0)

        filled_data = OpsResize._restore_shape_and_dtype(filled_data, is_mask, original_shape_type, original_shape, original_dtype)

        return filled_data

    @staticmethod
    def fill_bottomright(data, width, height, resample_method="bicubic"):
        data, is_mask, original_shape_type, original_shape, original_dtype = OpsResize._prepare(data)
        OpsResize._check_resample_method(resample_method)

        scale_factor_w = width / data.shape[3]
        scale_factor_h = height / data.shape[2]
        scale_factor = min(scale_factor_w, scale_factor_h)

        resized_width = int(data.shape[3] * scale_factor)
        resized_height = int(data.shape[2] * scale_factor)

        resized_data = OpsResize._resize(data, resized_width, resized_height, resample_method)

        filled_data = resized_data.clone()

        pad_left = max(width - resized_data.shape[3], 0)  # 填充左侧和顶部以使图像右下角对齐
        pad_top = max(height - resized_data.shape[2], 0)
        pad_right = 0
        pad_bottom = 0

        padding_params = [pad_left, pad_right, pad_top, pad_bottom]
        filled_data = F.pad(filled_data, padding_params, mode='constant', value=0)

        filled_data = OpsResize._restore_shape_and_dtype(filled_data, is_mask, original_shape_type, original_shape, original_dtype)

        return filled_data

    @staticmethod
    def fill_center(data, width, height, resample_method="bicubic"):
        """调整大小并填充至目标中心"""
        data, is_mask, original_shape_type, original_shape, original_dtype = OpsResize._prepare(data)
        logger.debug(f"fill_center is_mask: {is_mask}, original_shape_type: {original_shape_type}, original_shape: {original_shape}, original_dtype: {original_dtype}")
        OpsResize._check_resample_method(resample_method)

        # 计算缩放因子
        scale_factor_w = width / data.shape[3]
        scale_factor_h = height / data.shape[2]
        scale_factor = min(scale_factor_w, scale_factor_h)

        # 计算调整后的尺寸
        resized_width = int(data.shape[3] * scale_factor)
        resized_height = int(data.shape[2] * scale_factor)

        # 调整图像大小
        resized_data = OpsResize._resize(data, resized_width, resized_height, resample_method)
        logger.debug(f"resized_data min_value: {torch.min(resized_data).item()}")
        logger.debug(f"resized_data max_value: {torch.max(resized_data).item()}")

        # 创建填充后的图像
        filled_data = resized_data.clone()

        # 计算需要填充的尺寸
        pad_left = (width - resized_data.shape[3]) // 2
        pad_top = (height - resized_data.shape[2]) // 2

        # 如果宽度不够，则在左右两侧添加零填充
        if width > resized_data.shape[3]:
            left_pad = torch.zeros((data.shape[0], data.shape[1], resized_data.shape[2], pad_left), dtype=data.dtype)
            right_pad = torch.zeros((data.shape[0], data.shape[1], resized_data.shape[2], width - resized_data.shape[3] - pad_left), dtype=data.dtype)
            filled_data = torch.cat((left_pad, filled_data, right_pad), dim=3)

        # 如果高度不够，则在上下两侧添加零填充
        if height > resized_data.shape[2]:
            top_pad = torch.zeros((data.shape[0], data.shape[1], pad_top, filled_data.shape[3]), dtype=data.dtype)
            bottom_pad = torch.zeros((data.shape[0], data.shape[1], height - resized_data.shape[2] - pad_top, filled_data.shape[3]), dtype=data.dtype)
            filled_data = torch.cat((top_pad, filled_data, bottom_pad), dim=2)

        # 恢复原始形状和数据类型
        filled_data = OpsResize._restore_shape_and_dtype(filled_data, is_mask, original_shape_type, original_shape, original_dtype)

        return filled_data

    @staticmethod
    def align_topleft(data, width, height, resample_method=None):
        """
        在原图右侧和下方进行填充以达到目标宽高，如果原图宽或高大于目标宽高，则执行裁剪。

        :param data: 输入的图像数据，形状为 (b, c, h, w) 的 Tensor。
        :param resample_method: 可选参数，目前未使用。
        """
        data, is_mask, original_shape_type, original_shape, original_dtype = OpsResize._prepare(data)

        current_height, current_width = data.shape[2], data.shape[3]

        # 如果原图宽或高大于目标宽高，则执行裁剪
        if current_width > width:
            data = data[:, :, :, :max(width, 1)]
        if current_height > height:
            data = data[:, :, :max(height, 1), :]

        current_height, current_width = data.shape[2], data.shape[3]

        pad_right = max(width - current_width, 0)
        pad_bottom = max(height - current_height, 0)

        # 计算填充参数
        padding_params = [0, pad_right, 0, pad_bottom]  # [left, right, top, bottom]

        # 使用 F.pad 进行填充
        data = F.pad(data, padding_params, mode='constant', value=0)

        aligned_data = OpsResize._restore_shape_and_dtype(data, is_mask, original_shape_type, original_shape, original_dtype)

        return aligned_data

    @staticmethod
    def align_topright(data, width, height, resample_method=None):
        """
        在原图左侧和下方进行填充以达到目标宽高，如果原图宽或高大于目标宽高，则执行裁剪。

        :param data: 输入的图像数据，形状为 (b, c, h, w) 的 Tensor。
        :param resample_method: 可选参数，目前未使用。
        """
        data, is_mask, original_shape_type, original_shape, original_dtype = OpsResize._prepare(data)

        current_height, current_width = data.shape[2], data.shape[3]

        # 如果原图宽或高大于目标宽高，则执行裁剪
        if current_width > width:
            data = data[:, :, :, -max(width, 1):]  # 从右边开始裁剪
        if current_height > height:
            data = data[:, :, :max(height, 1), :]  # 保持顶部不变，不需要更改

        current_height, current_width = data.shape[2], data.shape[3]

        pad_left = max(width - current_width, 0)
        pad_bottom = max(height - current_height, 0)

        # 计算填充参数
        padding_params = [pad_left, 0, 0, pad_bottom]  # [left, right, top, bottom]

        # 使用 F.pad 进行填充
        data = F.pad(data, padding_params, mode='constant', value=0)

        aligned_data = OpsResize._restore_shape_and_dtype(data, is_mask, original_shape_type, original_shape, original_dtype)

        return aligned_data

    @staticmethod
    def align_bottomleft(data, width, height, resample_method=None):
        """
        在原图右侧和上方进行填充以达到目标宽高，如果原图宽或高大于目标宽高，则执行裁剪。

        :param data: 输入的图像数据，形状为 (b, c, h, w) 的 Tensor。
        :param resample_method: 可选参数，目前未使用。
        """
        data, is_mask, original_shape_type, original_shape, original_dtype = OpsResize._prepare(data)

        current_height, current_width = data.shape[2], data.shape[3]

        # 如果原图宽或高大于目标宽高，则执行裁剪
        if current_width > width:
            data = data[:, :, :, :max(width, 1)]  # 从左边开始裁剪
        if current_height > height:
            data = data[:, :, -max(height, 1):, :]  # 从底部开始裁剪

        current_height, current_width = data.shape[2], data.shape[3]

        pad_right = max(width - current_width, 0)
        pad_top = max(height - current_height, 0)

        # 计算填充参数
        padding_params = [0, pad_right, pad_top, 0]  # [left, right, top, bottom]

        # 使用 F.pad 进行填充
        data = F.pad(data, padding_params, mode='constant', value=0)

        aligned_data = OpsResize._restore_shape_and_dtype(data, is_mask, original_shape_type, original_shape, original_dtype)

        return aligned_data

    @staticmethod
    def align_bottomright(data, width, height, resample_method=None):
        """
        在原图左侧和上方进行填充以达到目标宽高，如果原图宽或高大于目标宽高，则执行裁剪。

        :param data: 输入的图像数据，形状为 (b, c, h, w) 的 Tensor。
        :param resample_method: 可选参数，目前未使用。
        """
        data, is_mask, original_shape_type, original_shape, original_dtype = OpsResize._prepare(data)

        current_height, current_width = data.shape[2], data.shape[3]

        # 如果原图宽或高大于目标宽高，则执行裁剪
        if current_width > width:
            data = data[:, :, :, -max(width, 1):]  # 从右边开始裁剪
        if current_height > height:
            data = data[:, :, -max(height, 1):, :]  # 从底部开始裁剪

        current_height, current_width = data.shape[2], data.shape[3]

        pad_left = max(width - current_width, 0)
        pad_top = max(height - current_height, 0)

        # 计算填充参数
        padding_params = [pad_left, 0, pad_top, 0]  # [left, right, top, bottom]

        # 使用 F.pad 进行填充
        data = F.pad(data, padding_params, mode='constant', value=0)

        aligned_data = OpsResize._restore_shape_and_dtype(data, is_mask, original_shape_type, original_shape, original_dtype)

        return aligned_data

    @staticmethod
    def align_center(cls, data, width, height, resample_method=None):
        """
        在原图像四周进行填充以达到目标宽高，如果原图宽或高大于目标宽高，则执行裁剪。

        :param data: 输入的图像数据，形状为 (b, c, h, w) 的 Tensor。
        :param width: 目标宽度。
        :param height: 目标高度。
        :param resample_method: 可选参数，目前未使用。
        :return: 填充后的图像数据，形状为 (b, c, height, width) 的 Tensor。
        """
        data, is_mask, original_shape_type, original_shape, original_dtype = OpsResize._prepare(data)

        current_height, current_width = data.shape[2], data.shape[3]

        # 如果原图宽或高大于目标宽高，则执行裁剪
        if current_width > width:
            # 计算从两侧均匀裁剪的起始位置
            start_col = (current_width - width) // 2
            end_col = start_col + width
            data = data[:, :, :, start_col:end_col]
        if current_height > height:
            # 计算从两侧均匀裁剪的起始位置
            start_row = (current_height - height) // 2
            end_row = start_row + height
            data = data[:, :, start_row:end_row, :]

        current_height, current_width = data.shape[2], data.shape[3]

        # 计算需要填充的尺寸
        pad_left = max((width - current_width) // 2, 0)
        pad_right = max(width - current_width - pad_left, 0)
        pad_top = max((height - current_height) // 2, 0)
        pad_bottom = max(height - current_height - pad_top, 0)

        # 计算填充参数
        padding_params = [pad_left, pad_right, pad_top, pad_bottom]

        # 使用 F.pad 进行填充
        data = F.pad(data, padding_params, mode='constant', value=0)

        aligned_data = OpsResize._restore_shape_and_dtype(data, is_mask, original_shape_type, original_shape, original_dtype)

        return aligned_data
'''


# 简写映射访问器（通过简化属性名或键名，实现一致性）import logging
import hashlib
import json

class AbbrMapAccessor:
    # 全局缓存：配置哈希 -> 访问器函数
    _accessor_cache = {}

    @classmethod
    def create_accessor(cls, data_structure={}, is_dict=None, custom_map={}, data_example=None):
        """创建或获取访问器函数（全局单例）"""
        config_hash = cls._generate_config_hash(data_structure, is_dict, custom_map)
        
        if config_hash in cls._accessor_cache:
            logger.debug(f"Reusing cached accessor for config: {config_hash}")
            return cls._accessor_cache[config_hash]
        
        logger.debug(f"Creating new accessor for config: {config_hash}")
        accessor_fn = cls._create_accessor_function(data_structure, is_dict, custom_map, data_example)
        cls._accessor_cache[config_hash] = accessor_fn
        return accessor_fn

    @staticmethod
    def _generate_config_hash(data_structure, is_dict, custom_map):
        """生成配置的哈希值"""
        config_data = {
            "data_structure": data_structure,
            "is_dict": is_dict,
            "custom_map": custom_map
        }
        config_str = json.dumps(config_data, sort_keys=True, default=str)
        return hashlib.sha256(config_str.encode()).hexdigest()[:16]

    @classmethod
    def _create_accessor_function(cls, data_structure, is_dict, custom_map, data_example):
        """创建访问器函数"""
        # 确定数据结构类型（逻辑不变）
        if data_structure:
            is_dict = is_dict if is_dict is not None else data_structure.get('is_dict', False)
        elif data_example is not None:
            is_dict = isinstance(data_example, dict) or (
                isinstance(data_example, list) and all(isinstance(e, dict) for e in data_example)
            )
        else:
            is_dict = False

        logger.info(f"Accessor.is_dict: {is_dict}")
        custom_map = custom_map or data_structure.get('custom_map', {})
        mapping = cls._prepare_mapping(data_structure, custom_map)
        
        # 创建访问器函数（根据类型选择）
        if is_dict:
            return cls._create_dict_accessor(mapping)
        else:
            return cls._create_attr_accessor(mapping)

    @classmethod
    def _prepare_mapping(cls, data_structure, custom_map):
        """创建属性访问映射（逻辑不变）"""
        abbr_get = []
        orig_get = []

        if custom_map:
            for custom_key, orig_key in custom_map.items():
                abbr_get.append(custom_key)
                orig_get.append(orig_key)

        cls._build_map(data_structure, orig_get, "", abbr_get, "")
        return dict(zip(abbr_get, orig_get))

    @classmethod
    def _build_map(cls, data, orig_get, prefix_orig, abbr_get, prefix_simp):
        """递归构建映射关系（逻辑不变）"""
        if not data:
            return

        for key, value in data.items():
            if isinstance(value, dict):
                new_abbr = f"{prefix_simp}{cls._simplify_key_name(abbr_get, key)}"
                new_orig = f"{prefix_orig},{key}" if prefix_orig else f"{key}"
                cls._build_map(value, orig_get, new_orig, abbr_get, new_abbr)
            else:
                abbr_key = cls._simplify_attr_name(key)
                abbr_get.append(f"{prefix_simp}{abbr_key}")
                orig_get.append(f"{prefix_orig},{key}" if prefix_orig else f"{key}")
    
    @staticmethod
    def _simplify_key_name(simp_key, key):
        """为键生成唯一简写（逻辑不变）"""
        simplified = ""
        index = 0
        while True:
            if index < len(key):
                char = key[index]
                temp_simplified = simplified + char
                if temp_simplified not in simp_key:
                    simplified = temp_simplified
                    break
                index += 1
            else:
                raise ValueError(f"Could not find unique simplified name for key {key}.")
        return f'{simplified}_'
    
    @staticmethod
    def _simplify_attr_name(key):
        """简化属性名（逻辑不变）"""
        if '_' in key and key.rfind('_') != len(key) - 1:
            return key.rsplit('_', 1)[-1]
        else:
            return key

    @classmethod
    def _create_dict_accessor(cls, mapping):
        """创建字典访问器函数（data 为关键字参数）"""
        def accessor_fn(abbr, *, data=None):  # 通过 * 强制 data 为关键字参数
            logger.debug(f"Dict accessor_fn called with abbr={abbr}, data type={type(data) if data is not None else None}")
            # 1. 未传入 attr_name（abbr）时（理论上不会触发，因 abbr 是位置参数）
            if abbr is None:
                return f"用法：accessor(attr_name, data=...)，支持的 attr_name：{list(mapping.keys())}"

            # 2. 传入的 attr_name 不存在时
            if abbr not in mapping:
                logger.warning(f"不存在的简写：{abbr}，支持的简写：{list(mapping.keys())}")
                return None

            # 3. 未传入 data 时（提示需通过关键字传递）
            orig_path = mapping[abbr]
            if data is None:
                # --- 修复开始 ---
                # 先定义 access_str
                path_parts = orig_path.split(',')
                access_str = "data" + "".join([f'["{part}"]' for part in path_parts])
                # 后使用 access_str
                error_msg = f"缺少 data 参数（需通过 data= 传递），访问方式：{access_str}"
                # --- 修复结束 ---
                logger.debug(f"  accessor_fn returning error msg: {error_msg}")
                return error_msg

            # 4. 正常调用（传入 abbr 和 data=...）
            return cls._dict_accessor(data, orig_path)
        
        accessor_fn.mapping = mapping
        accessor_fn.is_dict = True
        return accessor_fn

    @classmethod
    def _create_attr_accessor(cls, mapping):
        """创建对象属性访问器函数（data 为关键字参数）"""# 在 accessor_fn 开头
        # import traceback
        def accessor_fn(abbr, *, data=None):  # 通过 * 强制 data 为关键字参数
            # logger.debug(f"Call stack:\n{''.join(traceback.format_stack()[:-1])}") # 打印调用栈，排除当前帧
            logger.debug(f"accessor_fn called with abbr={abbr}, data type={type(data) if data is not None else None}")
            # 1. 未传入 attr_name（abbr）时（理论上不会触发）
            if abbr is None:
                logger.warning(f"用法：accessor(attr_name, data=...)，支持的 attr_name：{list(mapping.keys())}")
                return None
            
            # 2. 传入的 attr_name 不存在时
            if abbr not in mapping:
                logger.warning(f"不存在的简写：{abbr}，支持的简写：{list(mapping.keys())}")
                return None

            # 3. 未传入 data 时（提示需通过关键字传递）
            orig_path = mapping[abbr]
            if data is None:
                # --- 修复开始 ---
                # 先定义 access_str
                path_parts = orig_path.split(',')
                access_str = "data" + "".join([f'.{part}' for part in path_parts])
                # 后使用 access_str
                error_msg = f"缺少 data 参数（需通过 data= 传递），访问方式：{access_str}"
                # --- 修复结束 ---
                logger.debug(f"  accessor_fn returning error msg: {error_msg}")
                return error_msg

            # 4. 正常调用（传入 abbr 和 data=...）
            return cls._attr_accessor(data, orig_path)

        accessor_fn.mapping = mapping
        accessor_fn.is_dict = False
        return accessor_fn
    
    @classmethod
    def _dict_accessor(cls, data, path):
        """字典访问器核心实现（逻辑不变）"""
        try:
            path_list = [p.strip() for p in path.split(',') if p.strip()] if isinstance(path, str) else list(path)
            
            if isinstance(data, list):
                return [cls._dict_accessor(item, path) for item in data]
            if isinstance(data, tuple):
                return tuple(cls._dict_accessor(item, path) for item in data)
            
            current = data
            for part in path_list:
                if isinstance(current, (list, tuple)):
                    return [cls._dict_accessor(item, path) for item in current]
                if not isinstance(current, dict):
                    logger.error(f"Expected dict at path part '{part}', got {type(current).__name__}")
                    return None
                if part not in current:
                    logger.error(f"Key '{part}' not found in dictionary")
                    logger.debug(f"Available keys: {list(current.keys())}")
                    return None
                current = current[part]
            
            return current
        except Exception as e:
            logger.error(f"Exception in dict accessor: {str(e)}")
            return None
    
    @classmethod
    def _attr_accessor(cls, data, path):
        """对象属性访问器核心实现（逻辑不变）"""
        try:
            # logger.debug(f"attr_accessor called with data type={type(data)}")
            path_list = [p.strip() for p in path.split(',') if p.strip()] if isinstance(path, str) else list(path)
            
            if isinstance(data, list):
                # logger.debug(f"List length: {len(data)}")
                return [cls._attr_accessor(item, path) for item in data]
            if isinstance(data, tuple):
                # logger.debug(f"Tuple length: {len(data)}")
                return tuple(cls._attr_accessor(item, path) for item in data)
            
            current = data
            for part in path_list:
                # logger.debug(f"Accessing attribute '{part}'")
                if isinstance(current, (list, tuple)):
                    # logger.debug(f"List or tuple found, length: {len(current)}")
                    return [cls._attr_accessor(item, path) for item in current]
                if not hasattr(current, part):
                    # logger.error(f"Attribute '{part}' not found in object")
                    return None
                current = getattr(current, part)
                # logger.debug(f"Attribute '{part}' found, as {type(current)}")
            
            return current
        except Exception as e:
            logger.error(f"Exception in attribute accessor: {str(e)}")
            return None


'''优化到每次提取直接使用 Accessor 函数，而不每次执行创建访问器的版本。
class AbbrMapAccessor:
    def __init__(self, data_structure={}, is_dict=None, custom_map={}, data_example=None):
        self.name = "Abbreviated Mapping Accessor"
        logger.debug(f"{self.name} Initializing Simplified Mapping Accessor")
        
        # 确定数据结构类型 (保持原有逻辑)
        if data_structure:
            self.is_dict = is_dict if is_dict is not None else data_structure.pop('is_dict', False)
        elif data_example is not None:
            self.is_dict = isinstance(data_example, dict) or (
                isinstance(data_example, list) and all(isinstance(e, dict) for e in data_example)
            )
        else:
            self.is_dict = False  # 默认为对象类型
        
        logger.info(f"{self.name}.is_dict: {self.is_dict}")
        
        # 加载自定义映射 (保持原有逻辑)
        self.custom_map = custom_map or data_structure.pop('custom_map', {})
        
        # 准备映射关系和访问器 (保持原有属性名和逻辑)
        self._mapping = self._prepare_mapping(data_structure)
        self._accessor = self._create_accessor()  # 保持原有属性名
        
        logger.debug(f"{self.name}._mapping: {self._mapping}")
        logger.info(f"{self.name} initialized with {len(self._mapping)} mappings")

    def _prepare_mapping(self, data_structure):
        """创建属性访问映射（支持自定义映射）- 恢复原有逻辑"""
        abbr_get = []
        orig_get = []

        # 添加自定义映射中的键 (保持原有逻辑)
        if self.custom_map:
            for custom_key, orig_key in self.custom_map.items():
                # 因为有嵌套结构，所以没必要检查 orig_key 是否存在于 data_structure 中
                abbr_get.append(custom_key)
                orig_get.append(orig_key)

        # 添加所有其他原始键 - 恢复原有逻辑
        self._build_map(data_structure, orig_get, "", abbr_get, "")

        return dict(zip(abbr_get, orig_get))

    def _build_map(self, data, orig_get, prefix_orig, abbr_get, prefix_simp):
        """递归构建映射关系 - 恢复原有逻辑"""
        if not data:
            return
            
        for key, value in data.items():
            if isinstance(value, dict):
                # 处理嵌套字典 - 使用原有简化逻辑
                new_abbr = f"{prefix_simp}{self._simplify_key_name(abbr_get, key)}"
                new_orig = f"{prefix_orig},{key}" if prefix_orig else f"{key}"
                self._build_map(value, orig_get, new_orig, abbr_get, new_abbr)
            else:
                # 处理叶子节点 - 使用原有简化逻辑
                abbr_key = self._simplify_attr_name(key)
                abbr_get.append(f"{prefix_simp}{abbr_key}")
                orig_get.append(f"{prefix_orig},{key}" if prefix_orig else f"{key}")

    def _simplify_key_name(self, simp_key, key):
        """为键生成唯一简写 - 恢复原有逻辑"""
        # 恢复原有的逻辑：生成一个唯一的简写形式
        simplified = ""
        index = 0
        while True:
            if index < len(key):
                char = key[index]
                temp_simplified = simplified + char
                if temp_simplified not in simp_key:
                    simplified = temp_simplified
                    break
                index += 1
            else:
                raise ValueError(f"Could not find unique simplified name for key {key}.")
        return f'{simplified}_'  # 保留原有的下划线后缀

    def _simplify_attr_name(self, key):
        """简化属性名 - 恢复原有逻辑"""
        # 恢复原有的逻辑：提取最后一部分
        if '_' in key and key.rfind('_') != len(key) - 1:
            return key.rsplit('_', 1)[-1]
        else:
            return key  # 保持原样

    def _create_accessor(self):
        """创建访问器 - 保持原有接口"""
        if self.is_dict:
            return self._create_dict_accessor
        else:
            return self._create_attr_accessor

    def _create_attr_accessor(self, parts):
        """创建一个属性访问器函数 - 恢复原有逻辑"""
        def object_accessor(r):
            try:
                logger.debug(f"Accessing attribute path: {parts} on object of type: {type(r)}")
                
                # 处理列表类型结果（多个目标）
                if isinstance(r, list):
                    logger.debug(f"Processing list of {len(r)} objects")
                    return [object_accessor(item) for item in r]
                
                # 分割路径
                path_list = parts.split(',')
                current = r
                
                for i, part in enumerate(path_list):
                    logger.info(f"Step {i+1}: Accessing part '{part}'")
                    
                    # 处理字典类型
                    if isinstance(current, dict):
                        if part in current:
                            current = current[part]
                        else:
                            logger.error(f"Key '{part}' not found in dictionary")
                            return None
                    # 处理对象类型
                    elif hasattr(current, part):
                        current = getattr(current, part)
                    else:
                        logger.error(f"Attribute '{part}' not found in object")
                        return None
                    
                    logger.info(f"Step {i+1}: Got value of type: {type(current)}")
                
                return current
            except Exception as e:
                # 如果访问属性失败，记录错误日志
                logger.error(f"Failed to access attribute path: {parts}. Error: {str(e)}")
                logger.debug(f"Object attributes: {dir(r) if hasattr(r, '__dir__') else 'N/A'}")
                return None
        return object_accessor

    def _create_dict_accessor(self, parts):
        """创建字典访问器函数 - 恢复原有逻辑"""
        def dict_accessor(r):
            try:
                # 详细记录输入结果的信息
                logger.debug("---- Dict accessor called ----")
                logger.debug(f"Path to extract: '{parts}', Result type: {type(r)}")
                
                # 处理列表类型结果（多个目标）
                if isinstance(r, list):
                    logger.debug(f"Processing list of {len(r)} objects")
                    return [dict_accessor(item) for item in r]
                
                # 处理字典类型
                if isinstance(r, dict):
                    logger.debug(f"Dictionary keys: {list(r.keys())}")
                    logger.debug(f"Dictionary content: {str(r)[:100]}")
                else:
                    logger.debug(f"Result content: {str(r)[:100]}")
                
                # 准备路径列表
                path_list = parts.split(',')
                logger.info(f"Splitting path: {path_list}")

                current = r
                for i, part in enumerate(path_list):
                    part = part.strip()  # 移除空格
                    logger.info(f"Step {i+1}: Processing part '{part}'")

                    # 检查当前对象是否为字典
                    if not isinstance(current, dict):
                        logger.error(f"Step {i+1}: Expected dict but got {type(current)}")
                        return None

                    # 检查键是否存在
                    if part not in current:
                        logger.error(f"Step {i+1}: Key '{part}' not found in dictionary")
                        logger.error(f"Available keys: {list(current.keys())}")
                        return None

                    # 提取值
                    current = current[part]
                    logger.info(f"Extracted value: {type(current)}")

                    # 如果当前值是嵌套字典或列表，记录其内容
                    if isinstance(current, dict):
                        logger.debug(f"Extracted dictionary: {list(current.keys())}")
                    elif isinstance(current, (list, tuple)):
                        logger.debug(f"Extracted list: length={len(current)}")
                        if len(current) > 0:
                            logger.debug(f"First item type: {type(current[0])}")

                logger.info(f"Final value type: {type(current)}")
                return current
            except Exception as e:
                logger.error(f"Exception in dict accessor: {str(e)}")
                return None
        return dict_accessor

    def get_value(self, abbr, data):
        """
        使用访问器获取数据 (保持原有接口)
        
        参数:
            abbr (str): 简写属性名
            data (object/dict): 要访问的数据对象或字典
            
        返回:
            访问到的值或None
        """
        # 获取原始路径
        if abbr not in self._mapping:
            logger.warning(f"No mapping defined for abbreviation: {abbr}")
            logger.debug(f"Available abbreviations: {list(self._mapping.keys())}")
            return None
            
        orig_path = self._mapping[abbr]
        logger.debug(f"Getting value for '{abbr} -> {orig_path}'")
        
        # 获取访问器函数
        accessor_fn = self._accessor(orig_path)
        
        # 执行访问
        return accessor_fn(data)
        
    def __call__(self, abbr, data):
        """支持直接调用实例访问数据"""
        return self.get_value(abbr, data)
        
    def __contains__(self, abbr):
        """检查简写是否存在"""
        return abbr in self._mapping
        
    @property
    def mappings(self):
        """返回完整的映射字典"""
        return self._mapping
        
    @property
    def abbreviations(self):
        """返回所有可用简写属性列表"""
        return list(self._mapping.keys())
        
    def get_original_path(self, abbr):
        """返回指定简写对应的原始路径"""
        return self._mapping.get(abbr, None)
        
    def to_dict(self):
        """导出配置信息"""
        return {
            'is_dict': self.is_dict,
            'custom_map': self.custom_map,
            'mapping': dict(self._mapping)
        }
        
    @classmethod
    def from_dict(cls, config):
        """从配置字典创建实例"""
        return cls(
            is_dict=config.get('is_dict', False),
            custom_map=config.get('custom_map', {}),
            data_structure=config.get('mapping', {})
        )
'''


# 张量类型转换
def to_torch(tensor, dtype=None):
    if isinstance(tensor, np.ndarray):
        data = torch.from_numpy(tensor)
    else:
        logger.error(f"Unsupported tensor type: {type(tensor)}")
        return None
    return data.to(dtype) if dtype is not None else data

def to_np(tensor, dtype=None):
    if isinstance(tensor, torch.Tensor):
        data = tensor.cpu().numpy()
    else:
        logger.error(f"Unsupported tensor type: {type(tensor)}")
        return None
    return data.astype(dtype) if dtype is not None else data


def get_max_scalar(value):
    """
    获取任意嵌套结构中的最大标量值，优化版
    """
    # 处理常见情况：单个张量或数值
    if isinstance(value, (int, float)):
        return float(value)
    
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        # 处理多个张量的情况
        return value.max().item()
    
    # 处理列表/元组
    if isinstance(value, (list, tuple)):
        # 检查列表元素类型
        if all(isinstance(x, torch.Tensor) for x in value):
            # 如果全是张量，直接取最大值
            max_val = float('-inf')
            for tensor in value:
                if tensor.numel() > 0:
                    tensor_max = tensor.max().item()
                    if tensor_max > max_val:
                        max_val = tensor_max
            return max_val if max_val > float('-inf') else 0.0
        
        # 如果列表元素是标量
        if all(isinstance(x, (int, float)) for x in value):
            return max(value)
    
    # 处理其他情况
    try:
        # 尝试转换为浮点数
        return float(value)
    except (TypeError, ValueError):
        pass
    
    # 最后尝试递归处理
    stack = [value]
    max_val = float('-inf')
    
    while stack:
        current = stack.pop()
        
        if isinstance(current, (int, float)):
            if current > max_val:
                max_val = current
        elif isinstance(current, torch.Tensor):
            if current.numel() > 0:
                tensor_max = current.max().item()
                if tensor_max > max_val:
                    max_val = tensor_max
        elif isinstance(current, (list, tuple)):
            stack.extend(current)
        elif isinstance(current, np.ndarray):
            if current.size > 0:
                stack.append(current.max())
        else:
            try:
                num = float(current)
                if num > max_val:
                    max_val = num
            except (TypeError, ValueError):
                pass
    
    return max_val if max_val > float('-inf') else 0.0


def align_properties(target_tensor, reference_tensor):
    """
    验证并转换输入对象的张量类型、设备和数据类型。

    参数:
    target_tensor: 第一个张量对象，用于确定目标类型、设备和数据类型。
    reference_tensor: 第二个张量对象，将被转换为与目标一致。

    返回:
    Tuple[Any, Any]: 验证并转换后的两个对象。
    
    """
    # 判断 target_tensor 的类型并进行相应处理
    if isinstance(target_tensor, torch.Tensor):
        dst_device = target_tensor.device
        dst_dtype = target_tensor.dtype
        convert_func = to_torch
    elif isinstance(target_tensor, np.ndarray):
        dst_device = None
        dst_dtype = target_tensor.dtype
        convert_func = to_np
    else:
        raise TypeError("target_tensor must be either a numpy.ndarray or a torch.Tensor.")

    # 判断 reference_tensor 的类型并进行相应处理
    if not isinstance(reference_tensor, (torch.Tensor, np.ndarray)):
        raise TypeError("reference_tensor must be either a numpy.ndarray or a torch.Tensor.")

    # 根据 target_tensor 的类型调整 reference_tensor
    reference_tensor = convert_func(reference_tensor, dst_dtype)
    # 对于 PyTorch 张量，还需要对设备进行对齐
    if isinstance(target_tensor, torch.Tensor) and isinstance(reference_tensor, torch.Tensor):
        reference_tensor = reference_tensor.to(device=dst_device)

    return target_tensor, reference_tensor

def get_shape(tensor):
    """
    获取张量的形状。
    
    参数:
        tensor: 输入张量，可以是 numpy.ndarray、torch.Tensor 或 PIL.Image.Image。
    
    返回:
        tuple: 张量的形状。
    """
    if isinstance(tensor, Image.Image):
        return tensor.size[::-1]
    elif isinstance(tensor, np.ndarray):
        return tensor.shape
    elif isinstance(tensor, torch.Tensor):
        return tensor.shape

def pad_tensor_shape(tensor, dst_shape):
    """
    对张量进行填充以匹配目标形状。
    
    参数:
        tensor: 输入张量，可以是 numpy.ndarray、torch.Tensor 或 PIL.Image.Image。
        dst_shape (tuple): 目标形状。
    
    返回:
        同类型张量: 对齐后的张量。
    """
    if isinstance(tensor, Image.Image):
        # PIL 图像的填充
        current_shape = get_shape(tensor)
        if current_shape == dst_shape:
            return tensor
        padded_image = Image.new('RGB', (dst_shape[0], dst_shape[1]))
        padded_image.paste(tensor, (0, 0))
        return padded_image
    elif isinstance(tensor, np.ndarray):
        # Numpy 数组的填充
        current_shape = get_shape(tensor)
        if current_shape == dst_shape:
            return tensor
        pad_width = [(0, dst_shape[i] - current_shape[i]) for i in range(len(current_shape))]
        return np.pad(tensor, pad_width, mode='constant')
    elif isinstance(tensor, torch.Tensor):
        # PyTorch 张量的填充
        current_shape = get_shape(tensor)
        if current_shape == dst_shape:
            return tensor
        pad_width = [0 for _ in range(len(current_shape) * 2)]
        for i in range(len(current_shape)):
            if current_shape[i] < dst_shape[i]:
                pad_width[i * 2 + 1] = dst_shape[i] - current_shape[i]  # padding right/bottom
        return F.pad(tensor, pad_width)

def align_shapes(tensor1, tensor2):
    """
    对齐两个张量的形状，使得它们在所有维度上具有相同的大小。
    如果一个张量在某个维度上的大小小于另一个张量，则该函数会在必要的维度上扩展该张量以匹配另一个张量的大小。
    
    参数:
        tensor1: 第一个张量，可以是 numpy.ndarray、torch.Tensor 或 PIL.Image.Image。
        tensor2: 第二个张量，可以是 numpy.ndarray、torch.Tensor 或 PIL.Image.Image。
    
    返回:
        tuple: 包含对齐后的两个张量 (aligned_tensor1, aligned_tensor2)。
    """

    # 确保输入张量的类型为 numpy.ndarray、torch.Tensor 或 PIL.Image.Image
    if not (isinstance(tensor1, (np.ndarray, torch.Tensor, Image.Image))):
        raise ValueError("Unsupported type for tensor1.")
    if not (isinstance(tensor2, (np.ndarray, torch.Tensor, Image.Image))):
        raise ValueError("Unsupported type for tensor2.")

    # 获取两个张量的形状
    shape1 = get_shape(tensor1)
    shape2 = get_shape(tensor2)

    # 检查维度数量是否相同
    if len(shape1) != len(shape2):
        raise ValueError("The number of dimensions must be the same for both tensors.")

    # 计算两个张量的最大形状
    max_shape = tuple(max(s1, s2) for s1, s2 in zip(shape1, shape2))

    # 对齐张量1
    aligned_tensor1 = pad_tensor_shape(tensor1, max_shape)

    # 对齐张量2
    aligned_tensor2 = pad_tensor_shape(tensor2, max_shape)

    return aligned_tensor1, aligned_tensor2

def align_batch(tensor1, tensor2, mode='pad'):
    """
    对齐两个带有 batch 维度的张量，使得它们的 batch 数量相同。
    如果一个张量的 batch 数量小于另一个张量，则该函数会在必要的维度上扩展该张量以匹配另一个张量的 batch 数量（pad模式），
    或者截断较长的张量以匹配较短的张量的 batch 数量（truncate模式）。

    参数:
        tensor1 (torch.Tensor): 第一个张量，形状为 (batch_size1, ...)
        tensor2 (torch.Tensor): 第二个张量，形状为 (batch_size2, ...)
        mode (str): 对齐模式，支持 'pad' 和 'truncate'，默认为 'pad'。

    返回:
        tuple: 包含对齐后的两个张量 (aligned_tensor1, aligned_tensor2)。
    """

    # 获取两个张量的 batch 维度大小
    batch_size1 = tensor1.shape[0]
    batch_size2 = tensor2.shape[0]

    # 计算最大/最小 batch 维度大小
    max_batch_size = max(batch_size1, batch_size2)
    min_batch_size = min(batch_size1, batch_size2)

    # 根据模式选择对齐方式
    if mode == 'pad':
        # 对齐张量1
        if batch_size1 < max_batch_size:
            aligned_tensor1 = pad_tensor_shape(tensor1, (max_batch_size,) + tensor1.shape[1:])
        else:
            aligned_tensor1 = tensor1

        # 对齐张量2
        if batch_size2 < max_batch_size:
            aligned_tensor2 = pad_tensor_shape(tensor2, (max_batch_size,) + tensor2.shape[1:])
        else:
            aligned_tensor2 = tensor2

    elif mode == 'truncate':
        # 截断张量1
        if batch_size1 > min_batch_size:
            aligned_tensor1 = tensor1[:min_batch_size]
        else:
            aligned_tensor1 = tensor1

        # 截断张量2
        if batch_size2 > min_batch_size:
            aligned_tensor2 = tensor2[:min_batch_size]
        else:
            aligned_tensor2 = tensor2

    else:
        raise ValueError(f"Unsupported alignment mode '{mode}'. Supported modes are 'pad' and 'truncate'.")

    return aligned_tensor1, aligned_tensor2

def batch_dimension_to_list(batch_item, keep_shape=True):
    if keep_shape:
        logger.debug(f"Keep shape. Input batch_item.shape: {batch_item.shape}")
        item_list = [torch.unsqueeze(i, dim=0) for i in batch_item.clone()]  # list中的元素从(b,)转为(1,)，形状不变
        logger.debug(f"Keep shape. Output item_list[0].shape: {item_list[0].shape}")
    else:
        logger.debug(f"No Keep shape. Input batch_item.shape: {batch_item.shape}")
        item_list = [i.squeeze() for i in batch_item.clone()]  # list中的元素从(b,)转为(1,)，形状改变，失去batch维度
        logger.debug(f"No Keep shape. Output item_list[0].shape: {item_list[0].shape}")
    
    return item_list

def list_to_batch_dimension(item_list, mode="concat"):
    logger.debug(f"list_to_batch_dimension Received mode: {mode}")
    if not isinstance(item_list, list):
        logger.error("Input should be a list of tensors or non-tensor elements.")
        return item_list

    all_tensors = all(isinstance(item, torch.Tensor) for item in item_list)
    new_list = []

    if all_tensors:
        if mode == "concat":
            # 对于 concat 模式，直接连接张量，不需要填充
            return torch.cat(item_list, dim=0)
        elif mode == "stack":
            # 对于 stack 模式，需要确保所有张量的形状完全相同
            max_shape = tuple(max(dim) for dim in zip(*[tensor.shape for tensor in item_list]))
            for tensor in item_list:
                padding = []
                for dim, max_dim in zip(tensor.shape, max_shape):
                    padding.append((0, max_dim - dim))
                padding = sum(padding[::-1], ())
                new_tensor = torch.nn.functional.pad(tensor, padding)
                new_list.append(new_tensor)
            return torch.stack(new_list, dim=0)
        else:
            raise ValueError(f"Invalid mode. Must be either 'concat' or 'stack'.")
    else:
        logger.debug(f"Checking non-tensor list: {item_list}")
        element_types = set(type(item) for item in item_list)
        logger.debug(f"Detected element types: {element_types}")
        if len(element_types) > 1:
            raise ValueError("When not all elements are tensors, the non-tensor elements should be of the same type.")
        elif element_types == {int} or element_types == {float}:
            return torch.tensor(item_list)
        elif element_types == {np.ndarray}:
            max_length = 0
            for arr in item_list:
                max_length = max(max_length, len(arr))
            for arr in item_list:
                padding_length = max_length - len(arr)
                if padding_length > 0:
                    padding_array = np.zeros(padding_length, dtype=arr.dtype)
                    new_arr = np.concatenate((arr, padding_array))
                    new_list.append(new_arr)
                else:
                    new_list.append(arr)
            return np.stack(new_list)
        else:
            raise ValueError("Unsupported non-tensor element types.")


''' 颜色（Color）方法集 - 开始 '''
def normalize_color(color):
    """
    将颜色转换为标准的整数格式。
    参数:
    - color: 颜色，可以是 (R, G, B) 或 (R, G, B, A) 的浮点数形式，
             十六进制字符串（例如 '#RRGGBB' 或 '#AARRGGBB'），或者 (R, G, B) 的整数形式。
    返回:
    - color: 转换后的颜色，格式为 (R, G, B) 或 (R, G, B, A) 的整数形式。
    """
    if isinstance(color, tuple):  # 处理 (R, G, B) 或 (R, G, B, A) 形式的颜色
        if all(isinstance(c, int) and 0 <= c <= 255 for c in color):  # 整数格式
            return color
        elif all(isinstance(c, (int, float)) and 0 <= c <= 1 for c in color):  # 浮点数格式
            color = tuple(int(round(float(c) * 255)) for c in color)  # 确保所有值都是浮点数
            return color
        else:
            raise ValueError("Invalid color value range.")

    elif isinstance(color, str):  # 处理十六进制颜色字符串
        if color.startswith('#'):
            color = color[1:]  # 移除开头的 '#'

        if len(color) == 6:  # RGB
            color = tuple(int(color[i:i+2], 16) for i in (0, 2, 4))
        elif len(color) == 8:  # RGBA
            color = tuple(int(color[i:i+2], 16) for i in (0, 2, 4, 6))
        else:
            raise ValueError("Invalid hexadecimal color format.")

    else:
        raise TypeError("Unsupported color type.")

    return color

def format_float_color(color):
    color = normalize_color(color)
    return tuple(c / 255.0 for c in color)

def format_int_color(color):
    return normalize_color(color)
''' 颜色（Color）方法集 - 结束 '''


''' 哈希（Hash）方法集 - 开始 '''
import imagehash
from urllib.parse import urlparse
import random

IMAGE_HASH_AHASH = "ahash"
IMAGE_HASH_PHASH = "phash"
IMAGE_HASH_DHASH = "dhash"


def get_hash_list():
    hashes = [
        IMAGE_HASH_AHASH,
        IMAGE_HASH_PHASH,
        IMAGE_HASH_DHASH,
    ]
    return hashes

import math
# --- TorchScript 友好的 DCT-II 实现 ---
# 参考: https://dsp.stackexchange.com/questions/60169/implementation-of-dct-type-2-using-fft
# DCT-II: X_k = sum_{n=0}^{N-1} x_n * cos(pi * k * (n + 0.5) / N)
# 可以通过构造一个对称的扩展序列，然后对其做 FFT，再取实部来实现。

@torch.jit.script
def _dct_1d(
    x: torch.Tensor,
    dim: int = -1,
    normalize: bool = True
) -> torch.Tensor:
    if dim < 0:
        dim = x.dim() + dim

    N: int = x.size(dim)
    if N <= 1:
        return x

    # --- 关键修复：将目标 dim 移到最后一维 ---
    # 例如：x.shape = (B, H, W), dim=-2 → move dim H to end → (B, W, H)
    x_moved = torch.movedim(x, dim, -1)  # [..., N]
    original_shape = x_moved.shape
    B: int = x_moved.numel() // N
    x_flat = x_moved.reshape(B, N)  # [B, N]

    # 构建 DCT 矩阵
    k = torch.arange(N, dtype=torch.float32, device=x.device)
    n = torch.arange(N, dtype=torch.float32, device=x.device)
    cos_matrix = torch.cos(torch.pi * k[:, None] * (n[None, :] + 0.5) / N)  # [N, N]

    # Apply DCT
    result_flat = torch.matmul(x_flat, cos_matrix.t().to(x_flat.dtype))  # [B, N]

    # Normalize
    if normalize:
        norm = torch.full((N,), math.sqrt(2.0 / N), dtype=torch.float32, device=x.device)
        norm[0] = math.sqrt(1.0 / N)
        result_flat = result_flat * norm

    # Reshape back and move dim back
    result_moved = result_flat.reshape(original_shape)  # [..., N]
    result = torch.movedim(result_moved, -1, dim)  # restore original dim position
    return result

@torch.jit.script
def _dct_2d(
    x: torch.Tensor, # [..., H, W]
    normalize: bool = True,
    norm_1d: bool = False
) -> torch.Tensor: # [..., H, W]
    """2D DCT-II (TorchScript 友好版，支持正确归一化)"""
    H: int = x.size(-2)
    W: int = x.size(-1)

    # 对最后一个维度 (W) 进行 1D DCT (按 norm_1d 参数指定是否归一化)
    x_dct_w = _dct_1d(x, dim=-1, normalize=norm_1d) # [..., H, W]
    # 对倒数第二个维度 (H) 进行 1D DCT (按 norm_1d 参数指定是否归一化)
    x_dct_hw = _dct_1d(x_dct_w, dim=-2, normalize=norm_1d) # [..., H, W]

    result = x_dct_hw

    # --- 修正：应用 2D 归一化 (受控且 TorchScript 友好) ---
    if normalize:
        # 计算 2D DCT-II 的归一化因子
        # X_0,0: sqrt(1/H) * sqrt(1/W) = sqrt(1/(H*W))
        # X_k1,0 (k1>0): sqrt(2/H) * sqrt(1/W) = sqrt(2/(H*W))
        # X_0,k2 (k2>0): sqrt(1/H) * sqrt(2/W) = sqrt(2/(H*W))
        # X_k1,k2 (k1>0, k2>0): sqrt(2/H) * sqrt(2/W) = 2 * sqrt(1/(H*W))

        # 创建归一化因子张量 (H, W) - TorchScript 友好
        norm_factor_hw = torch.ones((H, W), dtype=torch.float32, device=x.device)
        # 为 k1 > 0 的行 (除了第0行) 乘以 sqrt(2)
        if H > 1:
            norm_factor_hw[1:, :] *= math.sqrt(2.0)
        # 为 k2 > 0 的列 (除了第0列) 乘以 sqrt(2)
        if W > 1:
            norm_factor_hw[:, 1:] *= math.sqrt(2.0)
        # 为基础因子 sqrt(1/(H*W)) 缩放
        norm_factor_hw *= math.sqrt(1.0 / (H * W))

        # --- 关键修正：避免使用 * 解包动态尺寸 ---
        # 获取 result 的 batch dimensions
        # batch_dims = result.shape[:-2] # 这是 torch.Size

        # 构造 expand 的目标尺寸 (使用 torch.Size 操作，TorchScript 友爱)
        # 方法1: 使用 torch.Size 的 cat 操作 (如果支持)
        # 方法2: 手动构建新的 torch.Size (最安全)
        # 方法3: 使用列表操作然后转 torch.Size (可能不 TorchScript 友好)
        
        # 推荐方法：手动构建新的尺寸元组/列表，然后转为 torch.Size
        # 1. 获取 batch 维度的数量
        batch_ndim: int = result.dim() - 2 # result.dim() = batch_ndim + 2

        # 2. 构建目标尺寸列表 (TorchScript 友好)
        #    需要一个固定大小的列表来满足 TorchScript 要求
        #    假设最大支持 5D (N, C, D, H, W)，则 batch_ndim 最大为 3
        #    所以目标列表最大长度为 5
        target_shape_list: List[int] = [0] * (batch_ndim + 2) # 预分配

        # 3. 填充 batch dimensions (使用循环，TorchScript 友好)
        i: int = 0
        while i < batch_ndim:
            target_shape_list[i] = result.shape[i]
            i += 1
        # 4. 填充空间 dimensions
        target_shape_list[batch_ndim] = H
        target_shape_list[batch_ndim + 1] = W

        # 5. 转换为 torch.Size (如果需要的话，expand 通常也接受 List[int])
        # target_shape = torch.Size(target_shape_list[:batch_ndim + 2])

        # 6. 应用归一化 (使用 expand)
        # norm_factor_expanded = norm_factor_hw.expand(target_shape) # 如果使用 torch.Size
        norm_factor_expanded = norm_factor_hw.expand(target_shape_list[:batch_ndim + 2]) # 使用 List[int]

        result = result * norm_factor_expanded
        # --- 修正结束 ---

    return result

# --- 主要的 Torch pHash 函数 ---
@torch.jit.script
def _torch_phash(
    image: torch.Tensor,  # (N, C, H, W) - NCHW 格式, torch.float32
) -> torch.Tensor: # (N,) - 返回 uint64 类型的哈希值
    """
    为一批图像并行计算标准的感知哈希（TorchScript 友好版）。

    参数:
        image: 输入图像批次张量 (N, C, H, W) - NCHW 布局，torch.float32。
            - 值范围应在 [0.0, 1.0] 或 [0, 255] (内部会归一化处理)
            - 色彩模式为 RGB (权重 [0.299, 0.587, 0.114])

    返回:
        torch.Tensor: 一个形状为 (N,) 的 1D 张量，包含每张图像的 64位 pHash 整数值 (dtype=torch.int64)。
    """
    # --- 1. 灰度转换 (ITU-R BT.601 标准) ---
    # image: (N, C, H, W)
    # weights: (C,)
    weights = torch.tensor([0.299, 0.587, 0.114], dtype=image.dtype, device=image.device) # RGB 权重
    # 将 weights 扩展为 (1, C, 1, 1) 以便广播
    weights_expanded = weights.view(1, -1, 1, 1) # (1, 3, 1, 1)
    # 执行加权求和
    gray_batch = torch.sum(image * weights_expanded, dim=1, keepdim=True) # (N, 1, H, W)
    #logger.debug(f"[DEBUG] {gray_batch[0, 0, 0, :10]=} and {gray_batch.shape=} by _torch_phash")

    # --- 2. 调整大小到 32x32 ---
    # gray_batch: (N, 1, H, W)
    resized_batch = F.interpolate(
        gray_batch, 
        size=(32, 32), 
        mode='bilinear', 
        align_corners=False
    ) # (N, 1, 32, 32)
    #logger.debug(f"[DEBUG] {resized_batch[0, 0, 0, :10]=} and {resized_batch.shape=} by _torch_phash")

    # --- 3. 计算 2D DCT ---
    # resized_batch: (N, 1, 32, 32)
    # 需要对最后两个空间维度 (32, 32) 进行 DCT
    # _dct_2d 期望输入是 [..., H, W]
    # 所以我们需要 reshape: (N, 1, 32, 32) -> (N*1, 32, 32)
    N, C, H, W = resized_batch.shape
    resized_flat = resized_batch.view(N * C, H, W) # (N*1, 32, 32)
    
    dct_batch_flat = torch.zeros_like(resized_flat) # (N*1, 32, 32)
    # 对每个 (32, 32) 图像块应用 DCT
    # 使用循环，TorchScript 通常能处理这种简单的固定范围循环
    i: int = 0
    while i < N * C:
        dct_batch_flat[i] = _dct_2d(resized_flat[i].unsqueeze(0), normalize=True, norm_1d=False).squeeze(0) # _dct_2d 作用于 (1, 32, 32) -> (1, 32, 32)
        i += 1

    # reshape 回去
    dct_batch = dct_batch_flat.view(N, C, H, W) # (N, 1, 32, 32)
    #logger.debug(f"[DEBUG] {dct_batch[0, 0, 0, :10]=} and {dct_batch.shape=} by _torch_phash")

    # --- 4. 提取低频分量 (8x8) ---
    # dct_batch: (N, 1, 32, 32)
    low_freq_batch = dct_batch[:, :, :8, :8] # (N, 1, 8, 8)

    # --- 5. 计算哈希 ---
    # 展平低频分量
    # --- 5. 计算哈希 ---
    low_freq_flat = low_freq_batch.reshape(N, -1)  # (N, 64) 无法在视图模式下展平，所以必须使用 reshape
    #logger.debug(f"[DEBUG] {low_freq_flat[0, :10]=} and {low_freq_flat.shape=} by _torch_phash")

    # 计算 AC 均值（排除 DC）
    mean_val = torch.mean(low_freq_flat[:, 1:], dim=1)  # (N,)
    #logger.debug(f"[DEBUG] {mean_val=} and {mean_val.shape=} by _torch_phash")

    # 生成 64 位哈希：全部 64 个系数与 AC 均值比较
    hash_bits_batch = low_freq_flat >= mean_val.unsqueeze(-1)  # (N, 64)

    # --- 6. 转换为整数 (LSB-first: bit i corresponds to 2^i) ---
    # --- 6. 转换为 64 位无符号整数（模拟 uint64）---
    # 注意：PyTorch 没有 uint64，所以我们用 int64 存储，但确保其位模式与 uint64 一致
    # 方法：逐位累加，避免直接计算 2^63（会溢出为负）

    # 初始化为 0
    hash_int_batch = torch.zeros(N, dtype=torch.int64, device=hash_bits_batch.device)

    # 逐位设置（从 bit0 到 bit63）
    for i in range(64):
        # 如果第 i 位为 1，则加上 2^i
        # 使用位移避免大数溢出问题（虽然 2^63 仍会是负数，但位模式正确）
        if hash_bits_batch[:, i].any():
            # 2^i 作为 int64，即使 i=63，其位模式也是正确的
            hash_int_batch += (hash_bits_batch[:, i].to(torch.int64) << i)

    # 现在 hash_int_batch 的二进制位与 uint64 一致
    # 虽然打印可能是负数，但位模式正确，可用于比较
    powers_of_two = 2 ** torch.arange(0, 64, dtype=torch.int64, device=hash_bits_batch.device)  # (64,)
    #logger.debug(f"[DEBUG] {powers_of_two[:10]=} and {powers_of_two.shape=} by _torch_phash")
    hash_int_batch = torch.sum(hash_bits_batch.to(torch.int64) * powers_of_two, dim=1)  # (N,)
    
    #if not torch.jit.is_scripting():
    #    logger.info(f"got hash_int_batch[0] hex: {(hash_int_batch[0].item() & 0xFFFFFFFFFFFFFFFF):016X} by _torch_phash")
    return hash_int_batch # (N,) dtype=torch.int64


try:
    import cv2.img_hash
    cv2_phash_available = True
except ImportError:
    cv2_phash_available = False

def _cv2_phash(image):
    """
    为一批图像并行计算标准的感知哈希（使用 OpenCV 的 pHash 实现）。
    
    Args:
        image (np.ndarray): 输入图像批次数组。
            - 形状必须为 (B, H, W, C) 即 BHWC 布局
            - 数据类型应为 np.uint8
            - 值范围应在 [0, 255]
    
    Returns:
        np.ndarray: 一个形状为 (B,) 的 1D 数组，包含每张图像的 64位 pHash 整数值。
    """
    # 创建 pHash 实例
    pHash = cv2.img_hash.PHash_create()

    # 计算每张图像的哈希值
    result = np.array([0] * image.shape[0], dtype=np.uint64)
    pHash = cv2.img_hash.PHash_create()

    
    # 计算每张图像的哈希值
    result = np.array([0] * image.shape[0], dtype=np.uint64)
    for i in range(image.shape[0]):
        # 计算单张图像的哈希
        hash_value = pHash.compute(image[i])
        # logger.debug(f"[DEBUG] cv2.img_hash.PHash 第{i}个值: {hash_value}")
        # 将字节数组转换为整数
        hash_int = int.from_bytes(hash_value.tobytes(), byteorder='little')
        # logger.debug(f"[DEBUG] cv2.img_hash.PHash 小端序整数值结果: {hash_int}")
        result[i] = hash_int
    logger.info(f"got phash[0] hex: {result[0]:016x} by cv2.img_hash.PHash")
    return result

def _numpy_phash(image: np.ndarray,
    color_mode: str = "RGB",
    # bt=601, linear=True, mean=True, exclude_dc=True, lbs=True, eps=1e-8
) -> np.ndarray:
    """
    为一批图像并行计算标准的感知哈希（基于 OpenCV 的实现）。

    Args:
        image (np.ndarray): 输入图像批次数组。
            - 形状必须为 (B, H, W, C) 即 BHWC 布局
            - 数据类型应为 np.float32 或 np.uint8
            - 值范围应在 [0.0, 1.0] 或 [0, 255]
            - 色彩模式为 RGB 或 BGR

    Returns:
        np.ndarray: 一个形状为 (B,) 的 1D 数组，包含每张图像的 64位 pHash 整数值。
    """
    # --- 0，尝试cv2.img_hash.PHash ---
    # 检查 img_hash 模块是否存在
    if cv2_phash_available and image.dtype == np.uint8:
        image = image[..., ::-1] if color_mode == "RGB" else image
        return _cv2_phash(image)
    else:
        print(f"cv2.img_hash module is NOT available, try manual phash instead.")
    return _manual_phash(image, color_mode)

# 因为内部使用了 cv2 所以不被 numba.njit 支持
def _manual_phash(image: np.ndarray, color_mode: str = "RGB") -> np.ndarray:
    # 保留测试时的代码注释
    # --- 1. 灰度转换 ---
    # 使用向量化操作计算灰度值
    #if bt == 601:
    with trace("gray_batch"):
        gray_batch = np.dot(image, [0.299, 0.587, 0.114]) if color_mode == "RGB" else np.dot(image, [0.114, 0.587, 0.299])  # ITU-R BT.601 标准
    #print(f"[DEBUG] {gray_batch[0, 0, :10]=} and {gray_batch.shape=} by _manual_phash")
    #else:
    #    gray_batch = np.dot(image, [0.2126, 0.7152, 0.0722]) if image.dtype == np.float32 else np.dot(image, [0.0722, 0.7152, 0.2126])  # ITU-R BT.709 标准

    # --- 2. 调整大小 ---
    # 使用 OpenCV 的批量处理能力
    with trace("resize_batch"):
        resized_batch = np.zeros((image.shape[0], 32, 32), dtype=np.float32)
        for i in range(image.shape[0]):
            mode = cv2.INTER_LINEAR #if linear else cv2.INTER_AREA
            resized_batch[i] = cv2.resize(gray_batch[i], (32, 32), interpolation=mode)
    #print(f"[DEBUG] {resized_batch[0, 0, :10]=} and {resized_batch.shape=} by _manual_phash")

    # --- 3. 计算 DCT ---
    # 使用 OpenCV 的 DCT 实现
    with trace("dct_batch"):
        dct_batch = np.zeros((image.shape[0], 32, 32), dtype=np.float32)
        for i in range(image.shape[0]):
            dct_batch[i] = cv2.dct(resized_batch[i])
    #print(f"[DEBUG] {dct_batch[0, 0, :10]=} and {dct_batch.shape=} by _manual_phash")

    with trace("remaining portion"):
        # --- 4. 提取低频分量 ---
        low_freq_batch = dct_batch[:, :8, :8]  # (B, 8, 8)

        # --- 5. 计算哈希 ---
        # 计算展平的低频分量
        low_freq_flat = low_freq_batch.reshape(image.shape[0], -1)
        #print(f"[DEBUG] {low_freq_flat[0, :10]=} and {low_freq_flat.shape=} by _manual_phash")

        # --- 关键修改点：计算均值时包含 DC 分量 ---
        #if mean:
        #    if exclude_dc:
        mean_val = np.mean(low_freq_flat[:, 1:], axis=1)  # (B,) # 旧版：排除 DC
        #print(f"[DEBUG] {mean_val=} and {mean_val.shape=} by _manual_phash")
        #    else:
        #        mean_val = np.mean(low_freq_flat, axis=1)  # (B,) # 新版：包含 DC
        #else:
        #    if exclude_dc:
        #        mean_val = np.median(low_freq_flat[:, 1:], axis=1)  # (B,) # 旧版：排除 DC
        #    else:
        #        mean_val = np.median(low_freq_flat, axis=1)  # (B,) # 新版：包含 DC

        # print(f"[DEBUG] low_freq_flat: {low_freq_flat}, mean_val: {mean_val}")
        # 生成哈希位
        hash_bits_batch = low_freq_flat >= mean_val[:, None] #+ eps

        # --- 6. 转换为整数 ---
        #if lbs:
        powers_of_two = 2 ** np.arange(0, 64, dtype=np.uint64)  # LBS-first 小端序
        #print(f"[DEBUG] {powers_of_two[:10]=} and {powers_of_two.shape=} by _manual_phash")
        #else:
        #    powers_of_two = 2 ** np.arange(63, -1, -1, dtype=np.uint64)  # MBS-first 大端序
        hash_int_batch = np.sum(hash_bits_batch.astype(np.uint64) * powers_of_two, axis=1)

        # logger.info(f"manual got hash_int_batch: {hash_int_batch} by {bt=}, {mode=}, {mean=}, {exclude_dc=}, {lbs=}, {eps=}")
        #logger.info(f"got hash_int_batch[0] hex: {hash_int_batch[0]:016X} by manual.")
        return hash_int_batch

@profile_call
def get_phash(image, format: Optional[str] = None, fw: str = None):
    """
    计算图像的感知哈希值，支持各种形状的输入和批量处理

    :param image: 输入图像，支持各种形状和类型的图像数据
    :return: 单张图像返回phash字符串，批量图像返回phash列表

    # --- 测试代码 ---
    test_2d = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32) # (1, 4)
    test_2d_np = test_2d.numpy().astype(np.float32) # (1, 4)
    test_3d = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=torch.float32) # (1, 1, 4)
    test_3d_np = test_3d.numpy().astype(np.float32) # (1, 1, 4)
    # 先测试 手动实现的 _dct_1d 是否正确
    print("[DEBUG] DCT 2d test is STARTING...")
    try:
        torch_2dct_result = _dct_1d(test_2d, dim=-1, normalize=True) # (1, 4)
        logger.info(f"Torch DCT 2d result: {torch_2dct_result} by normalize=True")
        torch_2dct_result = _dct_1d(test_2d, dim=-1, normalize=False)
        logger.info(f"Torch DCT 2d result: {torch_2dct_result} by normalize=False")
    except Exception as e:
        print(f"Error in _dct_1d: {e}")

    # --- 使用 OpenCV DCT 对称实现 1d DCT ---
    try:
        # OpenCV DCT 需要 2D 输入
        opencv_2dct_result = cv2.dct(test_2d_np) # (1, 4)
        logger.info(f"OpenCV DCT 2d result: {opencv_2dct_result}")
    except Exception as e:
        print(f"Error in cv2.dct: {e}")

    # 再测试 手动实现的 _dct_2d 是否正确
    print(f"[DEBUG] DCT 3d test is STARTING...")
    try:
        torch_3dct_result = _dct_2d(test_3d, normalize=True, norm_1d=True)
        logger.info(f"Torch DCT 3d result: {torch_3dct_result} by normalize=True, norm_1d=True")
        torch_3dct_result = _dct_2d(test_3d, normalize=True, norm_1d=False)
        logger.info(f"Torch DCT 3d result: {torch_3dct_result} by normalize=True, norm_1d=False")
        torch_3dct_result = _dct_2d(test_3d, normalize=False, norm_1d=True)
        logger.info(f"Torch DCT 3d result: {torch_3dct_result} by normalize=False, norm_1d=True")
        torch_3dct_result = _dct_2d(test_3d, normalize=False, norm_1d=False)
        logger.info(f"Torch DCT 3d result: {torch_3dct_result} by normalize=False, norm_1d=False")
    except Exception as e:
        print(f"Error in _dct_2d: {e}")

    # --- 使用 OpenCV DCT 对称实现 2d DCT ---
    try:
        # OpenCV DCT 需要 2D 输入，所以需要循环处理 3D 输入
        opencv_3dct_result = np.zeros_like(test_3d_np) # (1, 1, 4)
        for i in range(test_3d_np.shape[0]):
            opencv_3dct_result[i] = cv2.dct(test_3d_np[i])
        logger.info(f"OpenCV DCT 3d result: {opencv_3dct_result}")
    except Exception as e:
        print(f"Error in cv2.dct: {e}")
    print("[DEBUG] DCT test is DONE.")
    # --- 测试结束 ---
    """

    # 1. 检查输入格式和形状
    with trace("Check Input"):
        if format is None:
            format, size, shape = OpsVisionFormat.check(image, is_mask=False)
        else:
            shape = image.shape

        if fw is None:
            fw = OpsType.get_framework_name(format)

    # 2. 根据格式维度决定处理方式
    with trace("Prepare ndims"):
        if len(format) == 2:
            image = image[None, None, ...]
        if len(format) == 3:  # 单张图像
            image = image[None, ...] if format == "hwc" or format == "chw" else image[:, None, ...]
        if len(format) > 4:  # 批量格式 (bhwc, bchw)
            raise ValueError("Batch format is not supported.")

    if isinstance(image, torch.Tensor):
        with trace("Phash by Torch"):
            logger.info(f"Torch Input with {format=} and {shape=} and {image.dtype=}")
            if format == "bhwc" or format == "hwc":
                image = image.permute(0, 3, 1, 2)
                logger.info(f"Torch Transpose to {image.shape=}")
            logger.info(f"get phash by _torch_phash with {image.dtype=}")
            phash = _torch_phash(image)
            logger.info(f"got {phash=} by _torch_phash")
        image = image.permute(0, 2, 3, 1).clone().cpu().detach().numpy()  # 无需转换 dtype，因为 cv2 手动实现兼容 float32 输入
        shape = image.shape
    if isinstance(image, np.ndarray):
        if format == "bchw" or format == "hw" or format == "chw":
            image = image.transpose(0, 2, 3, 1)
        logger.info(f"Numpy Input with {format=} and {shape=} and {image.dtype=}")
        if image.dtype != np.float32:  # 确保输入图像的数据类型为 uint8
            image = OpsVisionFormat.image(image, dst_format="bhwc", dst_dtype=np.float32, copy=True)
        logger.info(f"get phash by _numpy_phash with {image.dtype=}, {image.shape=}")
        with trace("Phash by Manual"):
            phash = _numpy_phash(image, "RGB")
        logger.info(f"got {phash=} by manual")
        if image.dtype != np.uint8:
            image = OpsVisionFormat.image(image, dst_format="bhwc", dst_dtype=np.uint8, copy=True)
        logger.info(f"get phash by _numpy_phash with {image.dtype=}, {image.shape=}")
        with trace("Phash by CV2"):
            phash = _numpy_phash(image)
        logger.info(f"got {phash=} by cv2.img_hash.PHash")
    return phash

def get_random_by_hash(image_urls, num = 4):
    hashes = list()
    dicts = {}
    while(True):
        image_url = random.choice(image_urls)
        if image_url in dicts:
            continue
        url = urlparse(image_url)
        file_name = os.path.basename(url.path)
        file_hash_str, file_suffix = os.path.splitext(file_name)
        if(len(hashes) == 0):
            hashes.append(file_hash_str)
            dicts[image_url] = 1
        else:
            for (batch_number, hash_str) in enumerate(hashes):
                # imagehash.ImageHash
                file_hash = imagehash.hex_to_hash(file_hash_str)
                hash = imagehash.hex_to_hash(hash_str)
                distance = file_hash - hash
                logger.info("file_hash_str:" + file_hash_str + ",hash_str:" + hash_str + ",distance:" + str(distance))
                if(distance > 3):
                    hashes.append(file_hash_str)
                    dicts[image_url] = 1
        if(len(dicts) >= num):
            break
    return list(dicts.keys())
''' 哈希（Hash）方法集 - 结束 '''

''' 数学（Math）方法集 - 开始 '''
def gcd(a, b):
    """计算最大公约数"""
    while b:
        a, b = b, a % b
    return a

def simplest_ratio(a, b):
    """计算a、b的的最简比。即通过计算a、b的最大公约数，使其互质"""
    divisor = gcd(a, b)
    return a // divisor, b // divisor

def calc_int_multiple(value: float, unit: float) -> tuple:
    """
    三合一对齐计算（DEP-LIST：3 行标量算术，去 numba 装饰，函数体不变）
    返回：(floor对齐值, ceil对齐值, near对齐值)
    """
    floor = (value // unit) * unit
    ceiling = ((value + unit - 1/unit) // unit) * unit
    nearest = round(value / unit) * unit
    return (
        max(unit, floor),
        max(unit, ceiling),
        max(unit, nearest)
    )

def best_step(min_value, max_value, unit_step=64, max_iter=6):
    """
    根据给定的目标值、基数、步长单位和最大迭代次数，计算最接近目标值的步数及其对应的步长值。

    参数:
        min_value (float): 基数值，默认为640。
        max_value (float): 目标值。
        unit_step (float): 最小单位步长，默认为64。
        max_iter (int): 最大迭代步数，默认为6。

    返回:
        tuple: 包含三个元素的元组：
            best_iter (int): 最佳步数。
            best_step_value (float): 对应的最佳步长值。
            min_offset (int): 实际值与目标值之间的最小偏移量。
    """
    # 计算目标值和基数之间的差值
    diff = max_value - min_value

    # 计算差值除以步长单位的商（可以是小数）
    total_steps = diff / unit_step

    # 在最大步数到 2（最小步数）之间，找到使实际值与目标值之间距离最小的步数和步长值
    best_result = None
    min_distance = float('inf')
    best_iter = None
    for steps in range(2, max_iter + 1):
        # 计算候选步长值
        candidate_value = round(total_steps / steps) * unit_step

        # 计算候选步长值与目标值之间的距离
        distance = max_value - (min_value + candidate_value * steps)

        # 如果当前距离更小，则更新最佳结果
        if abs(distance) < abs(min_distance):
            min_distance = distance
            best_result = (steps, candidate_value)
            best_iter = steps
        elif abs(distance) == abs(min_distance):
            # 如果距离相同，则取较大的步数
            if steps > best_iter:
                best_result = (steps, candidate_value)
                best_iter = steps

    # 解析最佳结果
    best_iter, best_step_value = best_result

    # 计算实际值与目标值之间的偏移量
    min_offset = min_value + best_step_value * best_iter - max_value

    return best_iter, best_step_value, min_offset

''' 数学（Math）方法集 - 结束 '''

# 此方法应属于 OpsShape 类
def short_side_to(width, height, target_short_side=640, unit=32):
    """
    根据给定的宽度和高度，按比例缩放以使短边等于目标短边长度，并确保最终的长边长度是特定整数倍数。

    参数:
        width (int): 图像的宽度。
        height (int): 图像的高度。
        target_short_side (int): 目标短边长度，默认为 640。
        unit (int): 长边长度需要是此数的整数倍，默认为 32。

    返回:
        tuple: 包含目标宽度和高度的元组 (target_width, target_height)。
    """
    # 确定短边和长边
    short_side = min(width, height)
    long_side = max(width, height)

    # 计算缩放因子
    scale_factor = target_short_side / short_side

    # 缩放长边
    scaled_long_side = int(long_side * scale_factor)

    # 确保长边是 unit 的倍数
    target_long_side = int(np.floor(scaled_long_side / unit) * unit)

    # 根据长边确定目标宽度和高度
    if width == short_side:
        target_width = target_short_side
        target_height = target_long_side
    else:
        target_width = target_long_side
        target_height = target_short_side

    return target_width, target_height


def parse_aspect_ratio(aspect_ratio):
    """
    解析宽高比。注意，这不是长边与短边的比值。

    参数:
        aspect_ratio (str or float): 宽高比，可以是以下形式：
            - 字符串：格式为 "side_a:side_b"（如 "16:9"），必须为两个非零数用冒号分隔。
            - 浮点数：直接表示宽 / 高的比值，如果为负数，则使用其绝对值并记录警告。

    返回:
        ratio_value (float): 解析后的宽高比数值。
    """
    if isinstance(aspect_ratio, str):
        if ':' not in aspect_ratio:
            raise ValueError("Aspect ratio string must contain a colon (e.g., '16:9').")
        parts = aspect_ratio.split(':')
        if len(parts) != 2 or not all(part.replace('.', '', 1).isdigit() for part in parts):
            raise ValueError("Aspect ratio string must be in the format 'side_a:side_b'.")
        side_a = float(parts[0])
        side_b = float(parts[1])

        # 检查 side_a 和 side_b 是否为 0
        if side_a == 0 or side_b == 0:
            raise ValueError("side_a and side_b in aspect ratio must be non-zero.")

        # 处理负值
        if side_a < 0 or side_b < 0:
            logger.warning(f"Aspect ratio contains negative values (side_a={side_a}, side_b={side_b}). Using their absolute values.")
            side_a, side_b = abs(side_a), abs(side_b)

        return side_a / side_b
    elif isinstance(aspect_ratio, (int, float)):
        # 如果是整数或浮点数，直接使用
        if aspect_ratio == 0:
            raise ValueError("Aspect ratio must be a non-zero number.")
        if aspect_ratio < 0:
            logger.warning(f"Aspect ratio is negative ({aspect_ratio}). Using its absolute value.")
            return abs(aspect_ratio)
        return aspect_ratio
    else:
        raise ValueError("Aspect ratio must be a string or float.")

def calc_long_short_by_res_ratio(target_resolution, aspect_ratio, unit=1):
    """
    目标：
        根据目标分辨率（最接近但不超过）、长短边比和最小整数倍计算目标宽高。

    参数：
        target_resolution (int): 目标分辨率（像素数量），必须为正整数。
        aspect_ratio (str or float): 宽高比，可以是以下形式：
            - 字符串：格式为 "long_side:short_side"（如 "16:9"），必须为两个非零数用冒号分隔。
            - 浮点数：直接表示长边与短边的比值，如果为负数，则使用其绝对值并记录警告。
        unit (int, optional): 目标尺寸的宽度和高度应该是该值的整数倍，默认为 1，必须为 1 到 1024 之间的整数。

    返回：
        size (tuple): 长边长度和短边长度，格式为 (long_side, short_side) ，其中每个元素均为正整数。
    """

    if not isinstance(target_resolution, int):
        target_resolution = int(round(target_resolution))
    if target_resolution <= 0:
        raise ValueError(f"Target resolution {target_resolution} must be a positive integer.")

    if not isinstance(unit, int) or not (1 <= unit <= 1024):
        raise ValueError("unit length must be an integer between 1 and 1024.")

    # 验证并解析长短边比
    ratio_value = parse_aspect_ratio(aspect_ratio)
    ratio_value = max(ratio_value, 1 / ratio_value)  # 确保比值为 长边/短边

    # 计算缩放因子
    adjusted_resolution = int(target_resolution / (unit ** 2))
    scale_factor = (adjusted_resolution / ratio_value) ** 0.5

    # 计算长边和短边
    long_side = int(ratio_value * scale_factor) * unit
    short_side = int(scale_factor) * unit

    # 确保长边和短边至少为 unit
    long_side = max(long_side, unit)
    short_side = max(short_side, unit)

    return (long_side, short_side)

def get_box_by_coord_align(shape, coord, ref_coord):
    """
    计算当目标形状与参考形状按两者的指定坐标对齐时，目标形状在参考形状坐标系中对应的边界框。

    参数:
    - shape: tuple(int, int)，目标形状的尺寸 (height, width)
    - coord: torch.Tensor of shape (b, 2)，目标形状内的对齐点坐标
    - ref_coord: torch.Tensor of shape (1, 2)，参考形状内的对齐点坐标
    备注：因为本方法不关注边界框是否溢出，所以不需要提供 ref_shape 参数

    返回:
    - torch.Tensor of shape (b, 4)，目标形状的新边界框 (x1, y1, x2, y2)
    """
    # 确保ref_coord是(1, 2)形状
    if ref_coord.shape[0] > 1:
        ref_coord = ref_coord[:1, :]  # 只取第一个batch的数据

    # 目标形状内部点到中心点的偏移量计算
    target_offset = torch.tensor([shape[1] / 2, shape[0] / 2], dtype=torch.float32, device=coord.device) - coord

    # 对参考点应用偏移量确定新边界框中心点
    new_target_center = ref_coord + target_offset

    # 计算新边界框
    aligned_ref_box = torch.stack([
        new_target_center[:, 0] - shape[1] / 2,
        new_target_center[:, 1] - shape[0] / 2,
        new_target_center[:, 0] + shape[1] / 2,
        new_target_center[:, 1] + shape[0] / 2
    ], dim=1)

    return aligned_ref_box

# 校验box的数据类型，并在必要时进行格式转换
def validate_box(data, name="Bounding Box"):
    """
    验证输入数据的类型和形状，并返回原始数据类型和拆包后的数据。

    参数:
    data: 输入数据，可以是 torch.Tensor、numpy 数组、列表或元组。
    name: 输入数据的名称，用于错误信息。

    返回:
    dim0, dim1, dim2, dim3: 拆包后的数据，保持原始数据类型。
    original_type: 原始数据类型。因为box的所有后续操作都基于张量或数组，所以list和tuple会被转为numpy。
    original_ndim: 原始数据的维度。
    """
    original_type = None
    original_ndim = None

    # 检查数据类型
    if isinstance(data, (list, tuple)):
        data_converted = []
        for item in data:
            if isinstance(item, (int, float)):
                # 单个标量，转换为 (4,) 形状的 numpy 数组
                item = np.array([item] * 4)
            elif isinstance(item, (np.ndarray, torch.Tensor)):
                if item.shape == (4,):
                    item = item
                else:
                    raise ValueError(f"Elements of {name} must have shape (4,) when they are numpy arrays or torch tensors.")
            else:
                raise ValueError(f"Elements of {name} must be int, float, numpy arrays, or torch tensors.")
            data_converted.append(item)
        data = np.array(data_converted)
        original_type = type(data)
    elif isinstance(data, np.ndarray):
        original_type = np.ndarray
    elif isinstance(data, torch.Tensor):
        original_type = torch.Tensor
    else:
        raise ValueError(f"{name} must be a torch tensor, numpy array, list or tuple.")

    # 检查数据形状
    if data.ndim == 1 and data.shape[0] == 4:
        # 单个边界框，扩展维度
        if isinstance(data, np.ndarray):
            data = data[np.newaxis, :]
        elif isinstance(data, torch.Tensor):
            data = data.unsqueeze(0)
        original_ndim = 1
    elif data.ndim != 2 or data.shape[1] != 4:
        raise ValueError(f"{name} must be a tensor, numpy array, list or tuple with shape (n, 4) or (4,).")
    else:
        original_ndim = 2

    return data[..., 0], data[..., 1], data[..., 2], data[..., 3], original_type, original_ndim


def format_box(data, format_class=None, ndim=None):
    """
    根据指定的格式化类型参数对边界框数据进行格式化。

    参数:
    data: 待格式化的边界框数据，可以是 torch.Tensor、numpy 数组、列表或元组。
    format_class: 格式化类型参数，默认为 None 时按 'torch' 执行。可以是 None、'torch'、'numpy'、'list'、'tuple'，
                  也可以是 torch.Tensor、numpy.ndarray 类型。
    ndim: 数据的维度，默认为 None 时按 2 执行。如果提供，则使用此维度值。

    返回:
    格式化后的数据。

    可能抛出的异常:
    ValueError: 如果输入的格式化类型不支持。
    """

    # 默认设置
    if format_class is None:
        format_class = 'torch'
    
    # 如果 format_class 是类型对象，则转换为相应的字符串类型
    if isinstance(format_class, type):
        if format_class == torch.Tensor:
            format_class = 'torch'
        elif format_class == np.ndarray:
            format_class = 'numpy'
        else:
            raise ValueError(f"Unsupported format class: {format_class}. Supported types include: 'torch', 'numpy', 'list', 'tuple'")
    
    # 处理 ndim
    if ndim is None:
        ndim = 2  # 默认为 (n, 4) 形状

    # 根据 format_class 进行格式化
    if format_class == 'torch':
        # 如果已经是 torch.Tensor，则直接使用
        if isinstance(data, torch.Tensor):
            tensor_data = data
        # 如果是 numpy 数组，则转换为 torch.Tensor
        elif isinstance(data, np.ndarray):
            tensor_data = torch.tensor(data)
        # 如果是列表或元组，则转换为 torch.Tensor
        elif isinstance(data, (list, tuple)):
            tensor_data = torch.tensor(data)
        else:
            raise ValueError(f"Unrecognized type of data: {data}. Please specify the format_class parameter.")
        
        # 根据 ndim 调整维度
        if ndim == 1:
            tensor_data = tensor_data.squeeze()
        else:
            tensor_data = tensor_data.unsqueeze(0) if tensor_data.ndim == 1 else tensor_data
        return tensor_data
    
    elif format_class == 'numpy':
        # 如果已经是 numpy 数组，则直接使用
        if isinstance(data, np.ndarray):
            numpy_data = data
        # 如果是 torch.Tensor，则转换为 numpy 数组
        elif isinstance(data, torch.Tensor):
            numpy_data = data.numpy()
        # 如果是列表或元组，则转换为 numpy 数组
        elif isinstance(data, (list, tuple)):
            numpy_data = np.array(data)
        else:
            raise ValueError(f"Unrecognized type of data: {data}. Please specify the format_class parameter.")
        
        # 根据 ndim 调整维度
        if ndim == 1:
            numpy_data = numpy_data.squeeze()
        else:
            numpy_data = numpy_data.reshape(1, -1) if numpy_data.ndim == 1 else numpy_data
        return numpy_data
    
    elif format_class == 'list':
        # 如果已经是列表，则直接返回
        if isinstance(data, list):
            return data
        # 否则，转换为列表
        else:
            return np.array(data).tolist()
    
    elif format_class == 'tuple':
        # 如果已经是元组，则直接返回
        if isinstance(data, tuple):
            return data
        # 否则，转换为元组
        else:
            return tuple(np.array(data).tolist())
    
    else:
        raise ValueError(f"Unsupported format class: {format_class}. Supported types include: 'torch', 'numpy', 'list', 'tuple'")


# 获取xyxy格式的box
def get_box_xyxy(point1, point2):
    """
    通过输入两个坐标点生成一个 n,4 形状的 torch 张量 box。

    参数:
    point1 (Union[Tuple[float, float], List[Tuple[float, float]], torch.Tensor, np.ndarray]):
        第一个坐标点，可以是 (n, 2) 形状或 (2,) 形状的张量、numpy 数组、列表或元组。
    point2 (Union[Tuple[float, float], List[Tuple[float, float]], torch.Tensor, np.ndarray]):
        第二个坐标点，可以是 (n, 2) 形状或 (2,) 形状的张量、numpy 数组、列表或元组。

    返回:
    torch.Tensor: 形状为 (n, 4) 的张量，表示 (x1, y1, x2, y2)。
    """
    # 验证并标准化第一个坐标点
    logger.debug(f"get_box_xyxy point1: {point1}, point2: {point2}")
    if isinstance(point1, (tuple, list)) and len(point1) == 2 and all(isinstance(p, (torch.Tensor, np.ndarray, list, tuple)) for p in point1):
        p1_x, p1_y = point1
    else:
        p1_x, p1_y, _, _ = validate_coord(point1, 'Point 1')

    # 验证并标准化第二个坐标点
    if isinstance(point2, (tuple, list)) and len(point2) == 2 and all(isinstance(p, (torch.Tensor, np.ndarray, list, tuple)) for p in point2):
        p2_x, p2_y = point2
    else:
        p2_x, p2_y, _, _ = validate_coord(point2, 'Point 2')

    p1 = torch.tensor(p1_x, dtype=torch.float32).unsqueeze(-1), torch.tensor(p1_y, dtype=torch.float32).unsqueeze(-1)
    p2 = torch.tensor(p2_x, dtype=torch.float32).unsqueeze(-1), torch.tensor(p2_y, dtype=torch.float32).unsqueeze(-1)

    # 将两个坐标点组合成 (n, 2) 形状
    p1_tensor = torch.cat(p1, dim=1)
    p2_tensor = torch.cat(p2, dim=1)

    # 确保两个坐标点具有相同的形状
    if p1_tensor.shape != p2_tensor.shape:
        raise ValueError("Point 1 and Point 2 must have the same shape.")

    # 计算裁剪框的左上角和右下角坐标
    x1 = torch.min(p1_tensor[:, 0], p2_tensor[:, 0])
    y1 = torch.min(p1_tensor[:, 1], p2_tensor[:, 1])
    x2 = torch.max(p1_tensor[:, 0], p2_tensor[:, 0])
    y2 = torch.max(p1_tensor[:, 1], p2_tensor[:, 1])

    # 拼接裁剪框坐标
    box_xyxy = torch.cat((x1.unsqueeze(-1), y1.unsqueeze(-1), x2.unsqueeze(-1), y2.unsqueeze(-1)), dim=1)
    
    return box_xyxy

# 获取xywh格式的box
def get_box_xywh(coordinate, width, height):
    """
    通过输入坐标、宽度和高度生成一个 n,4 形状的 torch 张量 box。

    参数:
    coordinate (Union[Tuple[float, float], List[Tuple[float, float]], torch.Tensor, np.ndarray]):
        输入的坐标，可以是 (n, 2) 形状或 (2,) 形状的张量、numpy 数组、列表或元组。
    width (float or Tensor): 单个宽度值或与坐标相同长度的张量。
    height (float or Tensor): 单个高度值或与坐标相同长度的张量。

    返回:
    torch.Tensor: 形状为 (n, 4) 的张量，表示 (x, y, width, height)。
    """
    # 验证并标准化输入坐标    # 验证并标准化第一个坐标点
    logger.debug(f"get_box_xywh coordinate: {coordinate}")
    if isinstance(coordinate, (tuple, list)) and len(coordinate) == 2 and all(isinstance(p, (torch.Tensor, np.ndarray, list, tuple)) for p in coordinate):
        coord_x, coord_y = coordinate
    else:
        coord_x, coord_y, original_type, original_ndim = validate_coord(coordinate, 'Coordinate')

        # 将坐标转换为 torch.Tensor 并调整形状
        if original_ndim == 1:
            coord_x = torch.tensor([coord_x], dtype=torch.float32)
            coord_y = torch.tensor([coord_y], dtype=torch.float32)
        else:
            coord_x = torch.tensor(coord_x, dtype=torch.float32)
            coord_y = torch.tensor(coord_y, dtype=torch.float32)
    
    # 将拆包后的坐标组合成 (n, 2) 形状
    coordinates = torch.stack((coord_x, coord_y), dim=1)
    # 创建宽度和高度张量，并扩展维度以匹配坐标张量的形状
    if isinstance(width, torch.Tensor):
        box_w = width.unsqueeze(-1)
    else:
        box_w = torch.full((coordinates.shape[0], 1), width, dtype=torch.float32)
    
    if isinstance(height, torch.Tensor):
        box_h = height.unsqueeze(-1)
    else:
        box_h = torch.full((coordinates.shape[0], 1), height, dtype=torch.float32)
    
    # 拼接坐标、宽度和高度张量
    box_xywh = torch.cat((coordinates, box_w, box_h), dim=1)
    
    return box_xywh

# 把box从xywh转为xyxy格式
def box_from_xywh(box, format_type=None):
    """
    将中心坐标和宽高形式的边界框转换为左上角和右下角坐标形式的边界框。
    """
    center_x, center_y, width, height, original_type, original_ndim = validate_box(box, "Bounding Box (xywh)")

    # 检查宽度和高度的合法性
    if (width <= 0).any() or (height <= 0).any():
        raise ValueError("数据中的宽度和高度必须为正数。")

    x1 = center_x - width / 2
    y1 = center_y - height / 2
    x2 = center_x + width / 2
    y2 = center_y + height / 2

    # 将 x1, y1, x2, y2 组合成一个 (n, 4) 的张量
    xyxy = torch.stack((x1, y1, x2, y2), dim=1)

    if format_type is None:
        if original_ndim == 2:
            format_type = original_type
        elif original_ndim == 1:
            format_type = original_type + '_1d'
        else:
            logger.warning(f"Unsupported box dimension types {original_ndim}. This will be formatted as a torch.Tensor class Box with a Shape of (n, 4).")
            format_type = 'torch'

    logger.debug(f"box_from_xywh x1.shape: {x1.shape}, data: {x1}")
    logger.debug(f"box_from_xywh y1.shape: {y1.shape}, data: {y1}")
    logger.debug(f"box_from_xywh x2.shape: {x2.shape}, data: {x2}")
    logger.debug(f"box_from_xywh y2.shape: {y2.shape}, data: {y2}")
    logger.debug(f"box_from_xywh xyxy.shape: {xyxy.shape}, data: {xyxy}")
    
    return format_box(xyxy, format_type)


# 把box从xyxy转为xywh格式
def box_to_xywh(box, format_type=None):
    """
    将左上角和右下角坐标形式的边界框转换为中心坐标和宽高形式的边界框。
    """
    x1, y1, x2, y2, original_type, original_ndim = validate_box(box, "Bounding Box (xyxy)")

    if format_type is None:
        if original_ndim == '(n,4)':
            format_type = original_type
        if original_ndim == '(4,)':
            format_type = original_type + '_1d'

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    width = x2 - x1
    height = y2 - y1

    # 将 center_x, center_y, width, height 组合成一个 (n, 4) 的张量
    xywh = torch.stack((center_x, center_y, width, height), dim=1) if format_type == torch.Tensor else \
        np.stack((center_x, center_y, width, height), axis=1)

    logger.debug(f"box_to_xywh center_x.shape: {center_x.shape}, data: {center_x}")
    logger.debug(f"box_to_xywh center_y.shape: {center_y.shape}, data: {center_y}")
    logger.debug(f"box_to_xywh width.shape: {width.shape}, data: {width}")
    logger.debug(f"box_to_xywh height.shape: {height.shape}, data: {height}")
    logger.debug(f"box_to_xywh xywh.shape: {xywh.shape}, data: {xywh}")
    
    return format_box(xywh, format_type)


'''
以下是格式化坐标（Coordinate）的方法
'''
import torch
import numpy as np

def validate_coord(data, name="Coordinate"):
    """
    验证输入数据的类型和形状，并返回原始数据类型和拆包后的数据。

    参数:
    data: 输入数据，形状为 (n, 2) 或 (2,) 的张量、numpy 数组、列表或元组。
    name: 输入数据的名称，用于错误信息。

    返回:
    data_x: 拆包后的 X 坐标。
    data_y: 拆包后的 Y 坐标。
    original_type: 原始数据类型。
    original_ndim: 原始数据的维度。
    """
    original_type = None
    if isinstance(data, (list, tuple)):
        # 转换为 numpy 数组
        data = np.array(data)
        original_type = type(data)
    elif isinstance(data, np.ndarray):
        data = data
        original_type = np.ndarray
    elif isinstance(data, torch.Tensor):
        data = data
        original_type = torch.Tensor
    else:
        raise ValueError(f"{name} 必须是 torch 张量、numpy 数组、列表或元组")

    # 检查数据的维度和形状
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError(f"{name} 必须是形状为 (n, 2) 或 (2,) 的张量、numpy 数组、列表或元组")
    elif data.ndim == 2 and data.shape[1] == 2:
        original_ndim = 2
    elif data.ndim == 1 and data.shape[0] == 2:
        original_ndim = 1

    # 返回拆包后的数据和原始数据类型
    return data[..., 0], data[..., 1], original_type, original_ndim


def format_coord(data, format_class=None, ndim=None):
    """
    根据指定的格式化类型参数对坐标数据进行格式化。

    参数:
    data: 待格式化的坐标数据，可以是 torch.Tensor、numpy 数组、列表或元组。
    format_class: 格式化类型参数，默认为 None 时按 'torch' 执行。可以是 None、'torch'、'numpy'、'list'、'tuple'，
                  也可以是 torch.Tensor 或 numpy.ndarray 类型。
    ndim: 数据的维度，默认为 None 时按 2 执行。如果提供，则使用此维度值。

    返回:
    格式化后的数据。

    可能抛出的异常:
    ValueError: 如果输入的格式化类型不支持。
    """
    
    # 默认设置
    if format_class is None:
        format_class = 'torch'
    
    # 如果 format_class 是 torch.Tensor 或 numpy.ndarray 类型，则转换为相应的字符串类型
    if isinstance(format_class, type):
        if format_class == torch.Tensor:
            format_class = 'torch'
        elif format_class == np.ndarray:
            format_class = 'numpy'
        else:
            raise ValueError(f"Unsupported format class: {format_class}. Supported types include: 'torch', 'numpy', 'list', 'tuple'")
    
    # 处理 ndim
    if ndim is None:
        ndim = 2  # 默认为 (n, 2) 形状

    # 根据 format_class 进行格式化
    if format_class == 'torch':
        # 如果已经是 torch.Tensor，则直接使用
        if isinstance(data, torch.Tensor):
            tensor_data = data
        # 如果是 numpy 数组，则转换为 torch.Tensor
        elif isinstance(data, np.ndarray):
            tensor_data = torch.tensor(data)
        # 如果是列表或元组，则转换为 torch.Tensor
        elif isinstance(data, (list, tuple)):
            tensor_data = torch.tensor(data)
        else:
            raise ValueError("Unrecognized data type. Please specify the format_class parameter.")
        
        # 根据 ndim 调整维度
        if ndim == 1:
            tensor_data = tensor_data.squeeze()
        else:
            tensor_data = tensor_data.unsqueeze(0) if tensor_data.ndim == 1 else tensor_data
        return tensor_data
    
    elif format_class == 'numpy':
        # 如果已经是 numpy 数组，则直接使用
        if isinstance(data, np.ndarray):
            numpy_data = data
        # 如果是 torch.Tensor，则转换为 numpy 数组
        elif isinstance(data, torch.Tensor):
            numpy_data = data.numpy()
        # 如果是列表或元组，则转换为 numpy 数组
        elif isinstance(data, (list, tuple)):
            numpy_data = np.array(data)
        else:
            raise ValueError("Unrecognized data type. Please specify the format_class parameter.")
        
        # 根据 ndim 调整维度
        if ndim == 1:
            numpy_data = numpy_data.squeeze()
        else:
            numpy_data = numpy_data.reshape(1, -1) if numpy_data.ndim == 1 else numpy_data
        return numpy_data
    
    elif format_class == 'list':
        # 如果已经是列表，则直接返回
        if isinstance(data, list):
            return data
        # 否则，转换为列表
        else:
            return np.array(data).tolist()
    
    elif format_class == 'tuple':
        # 如果已经是元组，则直接返回
        if isinstance(data, tuple):
            return data
        # 否则，转换为元组
        else:
            return tuple(np.array(data).tolist())
    
    else:
        raise ValueError(f"Unsupported format class: {format_class}. Supported types include: 'torch', 'numpy', 'list', 'tuple'")


'''
以下是关于Bounding Box的一些算法
'''
def calc_scale_to_fit_box(image, target_width, target_height, box, box_res_best, box_res_threshold):
    """
    计算图像的最佳缩放比例。

    参数:
    image: (B, H, W, C) 形状的 float32 型 torch 张量。
    target_width, target_height: 目标图像的宽度和高度。
    box: (B, 4)形状的torch张量人脸框，每个人脸框的内部值为 x1, y1, x2, y2。
    box_res_best: 人脸框的最佳分辨率像素数。
    box_res_threshold: 人脸框的最大分辨率像素数。

    返回:
    final_ratio: 计算出的(B, )形状的，每个 batch 的最佳缩放比例。
    """
    B, _, _, _ = image.shape
    
    final_ratios = []

    for i in range(B):
        img = image[i]
        bbox = box[i]

        # 验证 box_res_best 和 box_res_threshold
        if box_res_best <= 0:
            raise ValueError(f"box_res_best 必须为正数。")
        if box_res_threshold <= 0:
            raise ValueError(f"box_res_threshold 必须为正数。")
        if box_res_threshold < box_res_best:
            raise ValueError(f"box_res_threshold 必须大于等于 box_res_best。")

        I_h, I_w, _ = img.shape

        # 目标宽高大于当前图片宽高，需要放大，不满足图像允许条件。
        if target_height > I_h or target_width > I_w:
            raise ValueError(f"target width > current image width ({target_width} > {I_w}), or target height > current image height ({target_height} > {I_h})。")

        # 使用统一的验证box函数进行解包。
        x1, y1, x2, y2, _, _ = validate_box(bbox.unsqueeze(0), "Scale FIT Bounding Box")
        f_w = x2 - x1 + 1
        f_h = y2 - y1 + 1
        current_box_resolution = f_w * f_h

        # 计算3个比例
        min_ratio = max(target_width / I_w, target_height / I_h)  # 缩小图像的极值比例
        optimal_ratio = (box_res_best / current_box_resolution) ** 0.5  # 达到最佳box分辨率的缩小比例
        max_ratio = (box_res_threshold / current_box_resolution) **0.5  # 达到最大box分辨率阈值的缩小比例
        
        # 只能放大图片才能达到最佳box分辨率，假定当前box已经满足需要，不缩放就是最优解。
        if optimal_ratio > 1:
            logger.info(f"Use of 1, Because optimal_ratio({optimal_ratio}) > 1.")
            final_ratio = 1
        # 最佳box缩小比在预期范围内，取最佳box缩小比。
        elif min_ratio <= optimal_ratio <= 1:
            logger.info(f"Use of optimal_ratio. Because min_ratio({min_ratio}) <= optimal_ratio({optimal_ratio}) <=1.")
            final_ratio = optimal_ratio
        # 极值缩小比在box预期缩小范围内，取极值缩小比。
        elif optimal_ratio < min_ratio <= max_ratio:
            logger.info(f"Use of min_ratio. Because optimal_ratio({optimal_ratio}) < min_ratio({min_ratio}) <= max_ratio({max_ratio}).")
            final_ratio = min_ratio
        # 阈值box缩小比小于极值缩小比，不满足box允许条件。即使按能接受的缩放极值，也无法满足 box 的阈值限制
        elif max_ratio < min_ratio:
            logger.info(f"Use of min_ratio. Because max_ratio({max_ratio}) < min_ratio({min_ratio}). Even at acceptable scaling extremes, the threshold limit of the box cannot be met.")
            final_ratio = min_ratio

        final_ratios.append(final_ratio)

    return torch.tensor(final_ratios)

# 这个方法太偏向业务流程
def calc_crop_origin(image, face_box, target_centers, target_width, target_height):
    """
    计算裁剪的起始坐标。
    
    参数:
        image (torch.Tensor): 调整大小后的图像张量，形状为 BxHxWxC。
        face_box (torch.Tensor): 每个批次的人脸边界框坐标 [x1, y1, x2, y2]，形状为 (n, 4)。
        target_centers (torch.Tensor): 目标中心坐标，形状为 (B, 2)。
        target_width (int): 输出图像的目标宽度。
        target_height (int): 输出图像的目标高度。
        
    返回:
        torch.Tensor: 裁剪起始坐标，形状为 (B, 2)。
    """
    resized_width, resized_height = image.shape[2:]

    # 提取人脸框坐标
    x1fs, y1fs, x2fs, y2fs = face_box.unbind(1)

    # 计算裁剪比例
    crop_ratio = torch.min(target_width / resized_width, target_height / resized_height)
    
    # 计算偏移量
    dxs = (resized_width // 2 - target_centers[:, 0]) * (1 - crop_ratio)
    dys = (resized_height // 2 - target_centers[:, 1]) * (1 - crop_ratio)
    
    # 更新目标中心点
    target_centers = torch.stack([resized_width // 2, resized_height // 2], dim=-1) - torch.stack([dxs, dys], dim=-1)
    
    # 计算裁剪起始坐标
    crop_xs = (target_centers[:, 0] - target_width // 2).round().clamp(min=0, max=resized_width - target_width).int()
    crop_ys = (target_centers[:, 1] - target_height // 2).round().clamp(min=0, max=resized_height - target_height).int()

    # 确保裁剪框包含人脸框
    for i in range(len(x1fs)):
        if not (crop_xs[i] <= x1fs[i] < crop_xs[i] + target_width and crop_xs[i] <= x2fs[i] < crop_xs[i] + target_width and crop_ys[i] <= y1fs[i] < crop_ys[i] + target_height and crop_ys[i] <= y2fs[i] < crop_ys[i] + target_height):
            if x1fs[i] < crop_xs[i]:
                crop_xs[i] = x1fs[i]
            if x2fs[i] >= crop_xs[i] + target_width:
                crop_xs[i] = max(0, x2fs[i] - target_width)
            if y1fs[i] < crop_ys[i]:
                crop_ys[i] = y1fs[i]
            if y2fs[i] >= crop_ys[i] + target_height:
                crop_ys[i] = max(0, y2fs[i] - target_height)
        crop_xs[i] = crop_xs[i].clamp(min=0, max=resized_width - target_width)
        crop_ys[i] = crop_ys[i].clamp(min=0, max=resized_height - target_height)

    return torch.stack([crop_xs, crop_ys], dim=-1)

def box_into_shape(box, shape):
    """
    确保 box 不超出指定的宽度和高度，当 box 溢出某一侧边界时，将 box 平移进范围内。

    :param box: (n, 4) 形状的 torch 张量或 numpy 数组，其中每个元素表示一个框的坐标 [x1, y1, x2, y2]。
    :param shape: (h, w) 形状的图像的高度、宽度元组。
    :return: 修正后的 bounding box。
    """
    # 检查 box 的形状
    if box.ndim != 2 or box.shape[1] != 4:
        raise ValueError(f"box 的形状应为 (n, 4)，但实际形状为 {box.shape}")

    # 检查 width 和 height 的类型
    height, width = shape
    if not isinstance(width, (int, float)) or not isinstance(height, (int, float)):
        raise ValueError(f"width 和 height 应为整数或浮点数，但是实际类型为 {type(width)} 和 {type(height)}")

    if isinstance(box, torch.Tensor):
        # 确保 box 的数据类型为 float
        box = box.to(torch.float32)
        x1, y1, x2, y2 = box.T
        x1, x2 = torch.min(x1, x2), torch.max(x1, x2)
        y1, y2 = torch.min(y1, y2), torch.max(y1, y2)
        # 计算边界框的宽度和高度
        box_w = x2 - x1
        box_h = y2 - y1
        # 计算边界框的中心点
        centers_x = (x1 + x2) / 2
        centers_y = (y1 + y2) / 2
        # 初始化偏移量为 0，数据类型与 box 一致
        offset_x = torch.zeros_like(centers_x)
        offset_y = torch.zeros_like(centers_y)
        # 如果左上角超出图像范围，计算平移量
        offset_x[x1 < 0] = -x1[x1 < 0]
        offset_y[y1 < 0] = -y1[y1 < 0]
        # 如果右下角超出图像范围，计算平移量
        offset_x[x2 > width] = width - x2[x2 > width]
        offset_y[y2 > height] = height - y2[y2 > height]
        # 计算边界框的左上角和右下角的新坐标
        new_x1 = torch.round(centers_x - box_w / 2 + offset_x)
        new_y1 = torch.round(centers_y - box_h / 2 + offset_y)
        new_x2 = torch.round(centers_x + box_w / 2 + offset_x)
        new_y2 = torch.round(centers_y + box_h / 2 + offset_y)
        # 返回新的边界框坐标
        return torch.stack([new_x1, new_y1, new_x2, new_y2], dim=1).to(box.dtype)

    elif isinstance(box, np.ndarray):
        x1, y1, x2, y2 = box.T
        x1, x2 = np.minimum(x1, x2), np.maximum(x1, x2)
        y1, y2 = np.minimum(y1, y2), np.maximum(y1, y2)
        # 计算边界框的宽度和高度
        box_w = x2 - x1
        box_h = y2 - y1
        # 计算边界框的中心点
        centers_x = (x1 + x2) / 2
        centers_y = (y1 + y2) / 2
        # 初始化偏移量为 0，数据类型与 box 一致
        offset_x = np.zeros_like(centers_x)
        offset_y = np.zeros_like(centers_y)
        # 如果左上角超出图像范围，计算平移量
        offset_x[x1 < 0] = -x1[x1 < 0]
        offset_y[y1 < 0] = -y1[y1 < 0]
        # 如果右下角超出图像范围，计算平移量
        offset_x[x2 > width] = width - x2[x2 > width]
        offset_y[y2 > height] = height - y2[y2 > height]
        # 计算边界框的左上角和右下角的新坐标
        new_x1 = np.round(centers_x - box_w / 2 + offset_x)
        new_y1 = np.round(centers_y - box_h / 2 + offset_y)
        new_x2 = np.round(centers_x + box_w / 2 + offset_x)
        new_y2 = np.round(centers_y + box_h / 2 + offset_y)
        # 返回新的边界框坐标
        return np.stack([new_x1, new_y1, new_x2, new_y2], axis=1).astype(box.dtype)

    else:
        raise ValueError(f"Unsupported box type: {type(box)}")

def box_into_image(box, image):
    """
    确保 box 不超出图像边界，当 box 溢出某一侧边界时，将 box 平移进范围内。
    box: (n, 4) 形状的 torch 张量或 numpy 数组
    image: 可以是任意合法形状的 torch 张量或 numpy 数组
    """
    # 获取图像的形状类型和实际形状(h, w)
    _, shape = FormatImage.check_shape(image)
    # 确保 box 不超出图像边界
    return box_into_shape(box, shape)
'''
def box_into_image(image, box):
    """
    确保 box 不超出图像边界，当 box 溢出某一侧边界时，将box平移进范围内。
    image: 可以是 (b, h, w, c), (b, c, h, w), (h, w, c) 或 (c, h, w) 形状的 tensor 或 numpy 数组
    box: (b, 4) 形状的 tensor 或 numpy 数组
    """
    b, h, w = image.shape[:3]

    # 确保边界框的坐标是有效的
    x1, y1, x2, y2 = box.T
    x1, x2 = torch.min(x1, x2), torch.max(x1, x2)
    y1, y2 = torch.min(y1, y2), torch.max(y1, y2)

    # 获取 box 的数据类型
    box_dtype = box.dtype

    # 计算边界框的宽度和高度
    box_w = x2 - x1
    box_h = y2 - y1

    # 计算边界框的中心点
    centers_x = (x1 + x2) / 2
    centers_y = (y1 + y2) / 2

    # 初始化偏移量为 0，数据类型与 box 一致
    offset_x = torch.zeros_like(centers_x, dtype=box_dtype)
    offset_y = torch.zeros_like(centers_y, dtype=box_dtype)

    # 如果左上角超出图像范围，计算平移量
    offset_x[x1 < 0] = -x1[x1 < 0]
    offset_y[y1 < 0] = -y1[y1 < 0]

    # 如果右下角超出图像范围，计算平移量
    offset_x[x2 > w] = w - x2[x2 > w]
    offset_y[y2 > h] = h - y2[y2 > h]

    # 计算边界框的左上角和右下角的新坐标
    new_x1 = torch.round(centers_x - box_w / 2 + offset_x).to(box_dtype)
    new_y1 = torch.round(centers_y - box_h / 2 + offset_y).to(box_dtype)
    new_x2 = torch.round(centers_x + box_w / 2 + offset_x).to(box_dtype)
    new_y2 = torch.round(centers_y + box_h / 2 + offset_y).to(box_dtype)

    # 返回新的边界框坐标
    return torch.stack([new_x1, new_y1, new_x2, new_y2], dim=1)
'''

def box_within_shape(box, shape):
    """
    将 bounding box 的坐标修正为不超出图像边界。

    :param box: (n, 4) 形状的 torch.Tensor 或 np.ndarray，其中每个元素表示一个框的坐标 [x1, y1, x2, y2]。
    :param shape: (h, w) 形状的图像的高度、宽度元组。
    :return: 修正后的 bounding box。
    """
    # 检查 box 的形状
    if box.ndim != 2 or box.shape[1] != 4:
        raise ValueError("box 的形状应为 (n, 4)")
    height, width = shape
    if isinstance(box, torch.Tensor):
        # 修正 x1 和 y1，确保它们不低于 0
        box[:, 0].clamp_(min=0)  # x1
        box[:, 1].clamp_(min=0)  # y1
        
        # 修正 x2 和 y2，确保它们不超过图像宽度和高度
        box[:, 2].clamp_(max=width)  # x2
        box[:, 3].clamp_(max=height)  # y2
        
    elif isinstance(box, np.ndarray):
        # 使用 np.clip 进行修正
        box[:, 0] = np.clip(box[:, 0], a_min=0, a_max=width)  # x1
        box[:, 1] = np.clip(box[:, 1], a_min=0, a_max=height)  # y1
        box[:, 2] = np.clip(box[:, 2], a_min=0, a_max=width)  # x2
        box[:, 3] = np.clip(box[:, 3], a_min=0, a_max=height)  # y2
        
    else:
        raise ValueError(f"Unsupported box type: {type(box)}")
    
    return box

def box_within_image(box, image):
    """
    确保 box 不超出图像边界，将溢出边界的点移入图像范围内。
    image: 可以是 (b, h, w, c), (b, c, h, w), (h, w, c) 或 (c, h, w) 形状的 tensor 或 numpy 数组
    box: (n, 4) 形状的 tensor 或 numpy 数数组，或者是 (4,) 形状的 list 或 tuple
    """
    # 验证 box 数据格式
    if isinstance(box, (list, tuple)):
        # 如果是 (4,) 形状的 list 或 tuple，转换为 (1, 4) 形状的 numpy 数组
        box = np.array(box, dtype=np.float32).reshape(-1, 4)
    elif isinstance(box, (torch.Tensor, np.ndarray)):
        if box.ndim == 1:
            box = box.reshape(-1, 4)
        if box.shape[1] != 4:
            raise ValueError("Box must have shape (n, 4)")
    else:
        raise ValueError(f"Unsupported box type: {type(box)}")

    # 获取图像的形状类型和实际形状
    shape_type, shape = FormatImage.check_shape(image)

    # 确保 box 不超出图像边界
    return box_within_shape(box, shape)

def box_scale(box_xywh, ratio, method='center'):
    """
    根据指定的比例缩放边界框。

    参数:
    box_xywh: 形状为 (batch_size, 4) 的 torch.Tensor 边界框，每个边界框的内部值为 center_x, center_y, width, height。
    ratio: 缩放比例，可以是标量或形状为 (batch_size,) 的 torch.Tensor，用于缩放边界框。
    method: 缩放模式，可以是 'center'、'topleft' 或 'image_topleft'，
            分别表示从边界框的中心缩放、从边界框的左上角缩放或从图像的左上角缩放。

    返回:
    scaled_box_xywh: 缩放后的边界框张量，形状为 (batch_size, 4)，以 xywh 形式表示。
    """
    batch_size = box_xywh.shape[0]

    logger.info(f"box_scale original ratio:{ratio}")
    # 如果 ratio 是标量，将其扩展为 shape (batch_size,) 的张量
    if isinstance(ratio, (int, float)):
        ratio = torch.full((batch_size,), ratio, dtype=torch.float32, device=box_xywh.device)
        logger.info(f"box_scale convert to torch ratio:{ratio}")
    
    # 提取中心点坐标和宽高
    center_x, center_y, width, height = box_xywh[:, 0], box_xywh[:, 1], box_xywh[:, 2], box_xywh[:, 3]
    logger.info(f"box_scale center_x:{center_x}, center_y:{center_y}, width:{width}, height:{height}, ")

    # 根据模式选择缩放方式
    if method == 'center':
        # 从边界框的中心缩放
        new_width = width * ratio
        new_height = height * ratio
        new_center_x = center_x
        new_center_y = center_y
    elif method == 'topleft':
        # 从边界框的左上角缩放
        new_width = width * ratio
        new_height = height * ratio
        new_center_x = center_x + (width - new_width) / 2
        new_center_y = center_y + (height - new_height) / 2
    elif method == 'image_topleft':
        # 从图像的左上角缩放
        new_x1 = (center_x - width / 2) * ratio
        new_y1 = (center_y - height / 2) * ratio
        new_x2 = (center_x + width / 2) * ratio
        new_y2 = (center_y + height / 2) * ratio
        new_center_x = (new_x1 + new_x2) / 2
        new_center_y = (new_y1 + new_y2) / 2
        new_width = new_x2 - new_x1
        new_height = new_y2 - new_y1
    else:
        raise ValueError("Invalid method. Must be one of 'center', 'topleft', or 'image_topleft'.")
    logger.info(f"box_scale new_center_x:{new_center_x}, new_center_y:{new_center_y}, new_width:{new_width}, height:{new_height}, ")

    # 组合成新的边界框张量
    scaled_box_xywh = torch.stack([new_center_x, new_center_y, new_width, new_height], dim=1)

    return scaled_box_xywh

def box_to_square(box_xyxy, shape, ratio=1):
    """将边界框转换为正方形，并按需缩放，确保缩放后仍在图像范围内。输出为xywh格式及边长标量。"""
    box_xywh = box_to_xywh(box_xyxy)  # 将box转换为xywh格式
    x, y, w, h, _, _ = validate_box(box_xywh)  # 验证 box 并值为 (n,) 形状的 torch.Tensor
    long = torch.amax(torch.max(w, h), dim=0).item()  # 计算宽度和高度的最大值，并取第一个元素（即转换为标量）
    ht, wt = shape
    max_ratio = min(wt / w, ht / h)
    ratio = min(ratio, max_ratio)

    side_length = int(long * ratio)  # 计算填充后的长度
    adjusted_box_xywh = get_box_xywh((x, y), side_length, side_length)
    adjusted_box = box_from_xywh(adjusted_box_xywh)
    adjusted_box = box_into_shape(adjusted_box, shape).int()
    return adjusted_box, side_length


def crop_box_with_gravity(image, target_width, target_height, gravity=None):
    # 检查输入参数
    if not isinstance(image, torch.Tensor) or len(image.shape) != 4:
        raise ValueError("image 必须是形状为 (batch_size, height, width, channels) 的 torch 张量")
    
    batch_size, height, width, channels = image.shape
    device = image.device

    if torch.any(target_width <= 0) or torch.any(target_height <= 0):
        raise ValueError("target_width 和 target_height 必须是正数")

    # 将 target_width 和 target_height 转换为张量，并扩展为 batch_size 的形状
    if not isinstance(target_width, torch.Tensor):
        target_width = torch.full((batch_size,), target_width, dtype=torch.float32, device=device)
    if not isinstance(target_height, torch.Tensor):
        target_height = torch.full((batch_size,), target_height, dtype=torch.float32, device=device)

    logger.debug(f"target_width.shape: {target_width.shape}, data: {target_width}, dtype: {target_width.dtype}")
    logger.debug(f"target_height.shape: {target_height.shape}, data: {target_height}, dtype: {target_height.dtype}")

    # 计算一半的目标宽度和高度
    half_width_target = target_width / 2
    half_height_target = target_height / 2

    logger.debug(f"half_width_target.shape: {half_width_target.shape}, data: {half_width_target}, dtype: {half_width_target.dtype}")
    logger.debug(f"half_height_target.shape: {half_height_target.shape}, data: {half_height_target}, dtype: {half_height_target.dtype}")

    # 使用广播创建批量图像的中心点坐标
    image_center_x = torch.tensor(width / 2, device=device, dtype=torch.float32).repeat(batch_size)
    image_center_y = torch.tensor(height / 2, device=device, dtype=torch.float32).repeat(batch_size)

    logger.debug(f"image_center_x.shape: {image_center_x.shape}, data: {image_center_x}, dtype: {image_center_x.dtype}")
    logger.debug(f"image_center_y.shape: {image_center_y.shape}, data: {image_center_y}, dtype: {image_center_y.dtype}")

    # 将 width 和 height 转换成张量，并扩展为 batch_size 的形状
    width_tensor = torch.tensor(width, device=device, dtype=torch.float32).repeat(batch_size)
    height_tensor = torch.tensor(height, device=device, dtype=torch.float32).repeat(batch_size)

    logger.debug(f"width_tensor.shape: {width_tensor.shape}, data: {width_tensor}, dtype: {width_tensor.dtype}")
    logger.debug(f"height_tensor.shape: {height_tensor.shape}, data: {height_tensor}, dtype: {height_tensor.dtype}")

    if gravity is None:
        # 使用张量运算创建裁剪框坐标张量
        x1 = image_center_x - half_width_target
        y1 = image_center_y - half_height_target
        x2 = image_center_x + half_width_target
        y2 = image_center_y + half_height_target

        logger.debug(f"x1.shape: {x1.shape}, data: {x1}, dtype: {x1.dtype}")
        logger.debug(f"y1.shape: {y1.shape}, data: {y1}, dtype: {y1.dtype}")
        logger.debug(f"x2.shape: {x2.shape}, data: {x2}, dtype: {x2.dtype}")
        logger.debug(f"y2.shape: {y2.shape}, data: {y2}, dtype: {y2.dtype}")

        return torch.stack((x1, y1, x2, y2), dim=1).to(torch.int32)
    else:
        gravity_x, gravity_y, _, _ = validate_coord(gravity, "Gravity")

        if gravity_x.shape[0] != batch_size:
            raise ValueError(f"Number of images ({batch_size}) and gravity points ({gravity_x.shape[0]}) must match.")

        # 计算重心相对于图像中心的偏移值
        offset_x = gravity_x - image_center_x
        offset_y = gravity_y - image_center_y

        logger.debug(f"gravity_x.shape: {gravity_x.shape}, data: {gravity_x}, dtype: {gravity_x.dtype}")
        logger.debug(f"gravity_y.shape: {gravity_y.shape}, data: {gravity_y}, dtype: {gravity_y.dtype}")
        logger.debug(f"offset_x.shape: {offset_x.shape}, data: {offset_x}, dtype: {offset_x.dtype}")
        logger.debug(f"offset_y.shape: {offset_y.shape}, data: {offset_y}, dtype: {offset_y.dtype}")

        # 应用偏移值和宽高的比值，计算裁剪框的中心点
        adjusted_center_x = gravity_x - offset_x * (target_width / width_tensor)
        adjusted_center_y = gravity_y - offset_y * (target_height / height_tensor)

        logger.debug(f"adjusted_center_x.shape: {adjusted_center_x.shape}, data: {adjusted_center_x}, dtype: {adjusted_center_x.dtype}")
        logger.debug(f"adjusted_center_y.shape: {adjusted_center_y.shape}, data: {adjusted_center_y}, dtype: {adjusted_center_y.dtype}")

        # 计算裁剪框的边界
        x1 = adjusted_center_x - half_width_target
        y1 = adjusted_center_y - half_height_target
        x2 = adjusted_center_x + half_width_target
        y2 = adjusted_center_y + half_height_target

        logger.debug(f"x1.shape: {x1.shape}, data: {x1}, dtype: {x1.dtype}")
        logger.debug(f"y1.shape: {y1.shape}, data: {y1}, dtype: {y1.dtype}")
        logger.debug(f"x2.shape: {x2.shape}, data: {x2}, dtype: {x2.dtype}")
        logger.debug(f"y2.shape: {y2.shape}, data: {y2}, dtype: {y2.dtype}")

        # 创建裁剪框坐标张量
        adjusted_box = torch.stack((x1, y1, x2, y2), dim=1)

        return adjusted_box

def box_center_min_rect(box):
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

def box_center_mean(box):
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

def box_center_weight(box):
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
    from ..operations.box import OpsBox
    # 验证并解包 ref_box 和 dst_box
    dst_box, d_ndim, d_sdim = OpsBox.validate(dst_box)
    ref_box, r_ndim, r_sdim = OpsBox.validate(ref_box)

    if d_sdim != r_sdim:
        raise ValueError("dst_box 和 ref_box 的空间维度必须相同")
    
    if dtype is None:
        dtype = dst_box.dtype

    # 强制统一 dtype
    dst_box, ref_box = OpsType.unify_inputs(dst_box, ref_box, 
        dtype=dtype or dst_box.dtype, 
        ndim=max(d_ndim, r_ndim, 2)
    )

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

def box_contain_align_shape(dst_coord, dst_shape, ref_coord, ref_shape):
    """
    计算一个使目标形状与参考形状按指定坐标对齐，并通过缩放参考形状，确保目标形状能完整包含参考形状的最小框。
    """
    logger.info("normbox_and_minscale function STARTUP!")
    logger.debug(f"dst_coord: {dst_coord}, dst_shape: {dst_shape}, ref_coord: {ref_coord}, ref_shape: {ref_shape}")
    # 确保 ref_coord 的批次大小为 1
    if ref_coord.shape[0] != 1:
        raise ValueError("ref_coord must have a batch size of 1.")

    # 扩展 ref_coord 的批次大小以匹配 dst_coord
    B = dst_coord.shape[0]
    exp_ref_coord = ref_coord.expand(B, -1)

    # 计算目标和参考坐标系的宽高比
    H_t, W_t = dst_shape
    t_aspect_ratio = W_t / H_t  # 计算目标图像的宽高比
    H_r, W_r = ref_shape
    r_aspect_ratio = W_r / H_r  # 计算参考图像的宽高比
    logger.debug(f"Raw H_t={H_t} W_t={W_t} H_r={H_r} W_r={W_r}, target aspect ratio={t_aspect_ratio}, reference aspect ratio={r_aspect_ratio}")

    # 归一化对齐点坐标
    norm_ref_coord = exp_ref_coord / torch.tensor([W_r, H_r], dtype=torch.float32)
    norm_dst_coord = dst_coord / torch.tensor([W_t, H_t], dtype=torch.float32)
    logger.debug(f"norm_ref_coord: {norm_ref_coord}, norm_dst_coord: {norm_dst_coord}.")

    # 调整 ref_coord 的宽高比，使其与 dst_coord 的宽高比一致
    adjust_ratio = t_aspect_ratio / r_aspect_ratio
    adjust_x = 1 if adjust_ratio > 1 else adjust_ratio
    adjust_y = 1 / adjust_ratio if adjust_ratio > 1 else 1
    aspect_ratio = torch.tensor([adjust_x, adjust_y], dtype=torch.float32)
    logger.debug(f"adjust_x: {adjust_x}, adjust_y: {adjust_y}, adjust_ratio: {adjust_ratio}, aspect_ratio: {aspect_ratio}.")

    # 计算归一化的偏移量
    norm_offset = norm_ref_coord - norm_dst_coord
    logger.debug(f"norm_offset: {norm_offset}.")

    # 计算最小包含比，基于偏移值的绝对值与1+偏移值绝对值的比例中的较大者
    norm_spill_x = abs(norm_offset[:, 0])  # 两个归一化坐标系对齐后的 x 轴偏移量
    norm_spill_y = abs(norm_offset[:, 1])  # 两个归一化坐标系对齐后的 y 轴偏移量
    norm_min_scale = 1 / (1 + torch.max(norm_spill_x, norm_spill_y))[..., None]  # 两个归一化坐标系对齐后，使 reference 坐标系能被 target 坐标系完整包含的缩小倍数
    logger.debug(f"norm_min_scale: {norm_min_scale}.")

    # 应用宽高比和最小包含比，计算新的归一化参考坐标
    new_norm_ref_coord = norm_ref_coord * norm_min_scale * aspect_ratio  # 应用宽高比和缩放，计算新的归一化参考坐标
    logger.debug(f"new_norm_ref_coord: {new_norm_ref_coord}.")
    # 应用宽高比和最小包含比，计算新的归一化偏移值

    # 应用了宽高比和缩放后的参考形状宽高
    new_r_w = adjust_x * norm_min_scale
    new_r_h = adjust_y * norm_min_scale
    logger.debug(f"new_r_w: {new_r_w}, new_r_h: {new_r_h}.")

    # 将参考坐标与目标坐标对齐，计算裁剪框的坐标。由于[:, 0]的提取方式，需要使用[..., None]增加维度，使其与norm_dst_coord的维度一致
    # 要在 target 坐标系中还原与 reference 形状相同宽高比的裁剪框，需要反向应用宽高比到xy轴坐标，
    new_x1 = (norm_dst_coord[:, 0] - norm_ref_coord[:, 0] * adjust_y * norm_min_scale[:, 0])[..., None]
    new_y1 = (norm_dst_coord[:, 1] - norm_ref_coord[:, 1] * adjust_x * norm_min_scale[:, 0])[..., None]
    new_x2 = (norm_dst_coord[:, 0] + (1 - norm_ref_coord[:, 0]) * adjust_y * norm_min_scale[:, 0])[..., None]
    new_y2 = (norm_dst_coord[:, 1] + (1 - norm_ref_coord[:, 1]) * adjust_x * norm_min_scale[:, 0])[..., None]
    logger.debug(f"New normalized x1, y1, x2, y2: {new_x1}, {new_y1}, {new_x2}, {new_y2}")

    # 校准位置偏移
    # 计算 x 方向的偏移量
    o_x = torch.zeros_like(new_x1)  # 初始化偏移量为 0
    o_x[new_x1 < 0] = new_x1[new_x1 < 0]  # 如果 x1 < 0，则偏移量为 x1
    o_x[new_x2 > 1] = new_x2[new_x2 > 1] - 1  # 如果 x2 > 1，则偏移量为 x2 - 1
    # 计算 y 方向的偏移量
    o_y = torch.zeros_like(new_y1)  # 初始化偏移量为 0
    o_y[new_y1 < 0] = new_y1[new_y1 < 0]  # 如果 y1 < 0，则偏移量为 y1
    o_y[new_y2 > 1] = new_y2[new_y2 > 1] - 1  # 如果 y2 > 1，则偏移量为 y2 - 1
    logger.debug(f"Calibration  o_x: {o_x}, o_y: {o_y}")

    # 构建归一化的(b,4)形状裁剪框
    # norm_box = torch.cat((new_x1[None, ...], new_y1[None, ...], new_x2[None, ...], new_y2[None, ...]), dim=1)
    norm_box = torch.cat((new_x1 - o_x, new_y1 - o_y, new_x2 - o_x, new_y2 - o_y), dim=1)
    logger.debug(f"norm_box: {norm_box}")

    # 计算裁剪框在原图中的实际坐标
    top_left = (norm_box[:, :2] * torch.tensor([W_t, H_t])).type(torch.int)
    bottom_right = (norm_box[:, 2:] * torch.tensor([W_t, H_t])).type(torch.int)
    logger.debug(f"top_left: {top_left}, bottom_right: {bottom_right}")

    # 计算裁剪框的宽高
    logger.debug(f"box_w: {bottom_right[:, 0] - top_left[:, 0]}, box_h: {bottom_right[:, 1] - top_left[:, 1]}")

    crop_box = torch.cat((top_left, bottom_right), dim=1)

    # 计算裁剪框在原图中的实际坐标
    ref_coord_x = norm_ref_coord[:, 0] * W_r * norm_min_scale[:, 0] * adjust_x
    ref_coord_y = norm_ref_coord[:, 1] * H_r * norm_min_scale[:, 0] * adjust_y
    reference_w = W_r * norm_min_scale[:, 0] * adjust_x
    reference_h = H_r * norm_min_scale[:, 0] * adjust_y
    # 实际x1:dst_coord - 缩放后的ref_coord_x
    reality_x1 = dst_coord - ref_coord_x
    # 实际y1:dst_coord - 缩放后的ref_coord_y
    reality_y1 = dst_coord - ref_coord_y
    # 实际x2:dst_coord - 缩放后的ref_coord_x + ref_shape缩放后宽
    reality_x2 = dst_coord - ref_coord_x + reference_w
    # 实际y2:dst_coord - 缩放后的ref_coord_y + ref_shape缩放后高
    reality_y2 = dst_coord - ref_coord_y + reference_h
    logger.debug(f"reality_x1: {reality_x1}, reality_y1: {reality_y1}, reality_x2: {reality_x2}, reality_y2: {reality_y2}")
    reality_box = torch.stack((reality_x1, reality_y1, reality_x2, reality_y2), dim=1).type(torch.int)

    logger.debug(f"Crop box: {crop_box}, Reality box: {reality_box}")
    return crop_box, norm_box

def box_to_mask(
        box: Union[np.ndarray, torch.Tensor, List, Tuple],
        shape: Tuple[int, int],
        dtype: Optional[Union[type, torch.dtype]] = None,
        device: Any = None
    ) -> Union[np.ndarray, torch.Tensor]:
    """
    将边界框转换为掩码张量
    
    参数:
        box: 边界框，格式为 [x1, y1, x2, y2] 或 [x1, y1, z1, x2, y2, z2]
        shape: 掩码的形状 (height, width)
        dtype: 返回掩码的数据类型
        device: 目标设备（仅对torch有效）
    
    返回:
        形状为 (n, height, width) 的掩码张量
    """
    # 验证边界框并统一格式
    from ..operations.box import OpsBox
    box_arr, ndim, sdim = OpsBox.validate(box)
    
    # 确保二维处理（只取x,y坐标）
    if sdim > 2:
        if isinstance(box_arr, torch.Tensor):
            box_arr = box_arr[:, :4]  # 只取前4个元素 (x1, y1, x2, y2)
        else:  # numpy or array-like
            box_arr = box_arr[:, :4]
        sdim = 2
    
    # 转换为二维数组格式 (n, 4)
    if ndim == 1:
        if isinstance(box_arr, torch.Tensor):
            box_arr = box_arr.unsqueeze(0)
        else:  # numpy or array-like
            box_arr = np.expand_dims(box_arr, axis=0)
    
    # 获取高度和宽度
    h, w = int(shape[0]), int(shape[1])
    
    # 根据框架类型创建掩码
    if isinstance(box_arr, torch.Tensor):
        # 为torch创建掩码
        mask = torch.zeros((len(box_arr), h, w), dtype=torch.float32, device=box_arr.device)
        if device:
            mask = mask.to(device)
        
        x1 = box_arr[:, 0].long().clamp(0, w)
        y1 = box_arr[:, 1].long().clamp(0, h)
        x2 = box_arr[:, 2].long().clamp(0, w)
        y2 = box_arr[:, 3].long().clamp(0, h)
        
        for i in range(len(box_arr)):
            if x2[i] > x1[i] and y2[i] > y1[i]:
                mask[i, y1[i]:y2[i], x1[i]:x2[i]] = 1.0
    
    else:
        # 为numpy或其他数组创建掩码
        masks = []
        for b in box_arr:
            mask = np.zeros((h, w), dtype=np.float32)
            x1, y1, x2, y2 = max(0, min(w-1, b[0])), max(0, min(h-1, b[1])), max(0, min(w-1, b[2])), max(0, min(h-1, b[3]))
            if x2 > x1 and y2 > y1:
                mask[int(y1):int(y2), int(x1):int(x2)] = 1
            masks.append(mask)
        mask = np.stack(masks)

    # 转换为目标数据类型
    return OpsType.convert(mask, dtype=dtype, normalize=False)

'''
def create_default_box(type=torch.Tensor):
    """
    创建默认的边界框张量，支持输出为 numpy 或 torch 格式。
    
    参数:
        output_type (str or type): 指定输出格式，可以是以下类型之一：
            - 字符串: 'numpy', 'torch'
            - 类型对象: np.ndarray, torch.Tensor
            默认值为 torch.Tensor。
    
    返回:
        np.ndarray 或 torch.Tensor: 形状为 (1, 4) 的默认边界框，格式为 (x_min, y_min, x_max, y_max)。
    
    异常:
        ValueError: 如果 output_type 不是支持的类型或字符串。
    """
    # 定义默认边界框的值
    default_box_value = [0, 0, 1, 1]

    # 字符串到类型对象的映射
    type_mapping = {
        'numpy': np.ndarray,
        'torch': torch.Tensor,
    }

    # 根据 type 创建相应类型的张量
    if isinstance(type, str):
        type = type.lower()
        if type in CLASS_MAPPING:
            type = CLASS_MAPPING[type]
        else:
            raise ValueError(f"Unsupported string value for type. Use one of: {list(CLASS_MAPPING.keys())}.")
    
    # 检查 type 是否为支持的类型
    if issubclass(type, np.ndarray):
        return np.array([default_box_value], dtype=np.float32)
    elif issubclass(type, torch.Tensor):
        return torch.tensor([default_box_value], dtype=torch.float32)
    else:
        raise ValueError(f"type must be a subclass of np.ndarray or torch.Tensor. Got: {type}.")
'''
def create_default_box(dtype=torch.Tensor):
    """
    创建默认的边界框张量，支持输出为 numpy 或 torch 格式。
    
    参数:
        dtype (str or type): 指定输出格式，可以是以下类型之一：
            - 字符串: 'numpy', 'torch'
            - 类型对象: np.ndarray, torch.Tensor
            - 数据类型: np.float32, torch.int64等
            默认值为 torch.Tensor。
    
    返回:
        np.ndarray 或 torch.Tensor: 形状为 (1, 4) 的默认边界框，格式为 (x_min, y_min, x_max, y_max)。
    
    异常:
        ValueError: 如果 dtype 不是支持的类型或字符串。
    """
    # 定义默认边界框的值
    box_value = [0, 0, 1, 1]

    # 使用 Type 类创建并转换默认边界框
    return OpsType.convert(box_value, dtype=dtype, normalize=False)

# 作废方法，被 mask.utils.OpsMask.empty() 代替
def create_empty_mask(width, height):
    """
    创建一个指定宽度和高度的空掩码。

    参数:
    width (int | torch.Tensor | np.array | list | tuple): 掩码的宽度。
    height (int | torch.Tensor | np.array | list | tuple): 掩码的高度。

    返回:
    torch.Tensor: 形状为 (1, height, width) 的空掩码张量，数据类型为 float32。

    功能说明:
    该函数根据输入的宽度和高度创建一个形状为 (1, height, width) 的空掩码张量。
    掩码中的所有元素初始值为 0。
    """
    # 校验输入的 width 和 height，数据不规范时进行处理，获取宽度和高度的整数值
    width = convert_to_int(width[0]) if isinstance(width, (torch.Tensor, np.ndarray, list, tuple)) else convert_to_int(width)
    height = convert_to_int(height[0]) if isinstance(height, (torch.Tensor, np.ndarray, list, tuple)) else convert_to_int(height)

    shape = (height, width)
    from .mask_utils import OpsMask
    return OpsMask.empty(shape, ndim=3, dst_dtype=torch.float32)


def box_from_mask(mask, zero_threshold: float = 8e-3):
    """
    从掩码中提取每个批次的边界框坐标。

    参数:
        mask (numpy.ndarray 或 torch.Tensor): 形状为 (B, H, W) 的掩码数组或张量，类型为 float 或 uint8。
                                             掩码中的值表示像素的强度或类别。
        zero_threshold (float): 零像素阈值，低于此阈值的像素将被视为零。默认值为 8e-3。

    返回:
        numpy.ndarray 或 torch.Tensor: 形状为 (B, 4) 的边界框坐标，格式为 (x_min, y_min, x_max, y_max)。
                                      - 当输入为 None 时，返回 None。
                                      - 当输入为空数组或空张量时，返回形状为 (0, 4) 的空数组或空张量。
                                      - 当输入为全零（考虑零像素阈值）时，返回形状为 (B, 4) 的全零数组或张量。
                                      - 返回的数据类型与输入的 mask 类型一致，即如果 mask 是 numpy.ndarray，则返回 numpy.ndarray；
                                        如果 mask 是 torch.Tensor，则返回 torch.Tensor。

    异常:
        ValueError: 如果 mask 的维度不是 3，或者 mask 的数据类型不是 float 或 uint8。
    """

    # 检查输入是否为 None
    if mask is None:
        return None

    # 初始化变量
    tensor_type = type(mask)
    
    if isinstance(mask, np.ndarray):
        lib = np
        device = None
        thresholded_mask = mask >= zero_threshold
    elif isinstance(mask, torch.Tensor):
        lib = torch
        device = mask.device
        thresholded_mask = mask >= zero_threshold
    else:
        raise ValueError("Mask should be either a numpy ndarray or a torch Tensor.")

    # 检查输入是否为空
    if mask.size == 0 or mask.numel() == 0:
        return create_default_box()

    # 校验输入的 mask，数据不规范时进行格式化
    if mask.ndim != 3:
        raise ValueError("Mask should be a 3D array/tensor with shape (B, H, W).")

    # 检查输入是否为全零（考虑零像素阈值）
    if lib.all(~thresholded_mask):
        default_box = lib.array([[0, 0, 0, 0]], dtype=np.float32) if tensor_type == np.ndarray else \
                      torch.tensor([[0, 0, 0, 0]], dtype=torch.float32, device=device)
        return lib.repeat(default_box, mask.shape[0], axis=0)

    # 获取掩码的维度
    B, H, W = mask.shape

    # 初始化一个形状为 (B, 4) 的数组/张量来保存每个批次的边界框
    box = lib.zeros((B, 4), dtype=lib.float32)

    # 遍历每个批次
    for b in range(B):
        # 找到当前批次掩码中大于零像素阈值的元素的索引
        nonzero_indices = lib.where(thresholded_mask[b])

        # 如果没有非零元素，则跳过该批次
        if not nonzero_indices[0].size or not nonzero_indices[1].size:
            continue

        # 计算非零元素的行索引和列索引
        y_indices, x_indices = nonzero_indices

        # 获取最小和最大的行索引
        y_min, y_max = lib.min(y_indices), lib.max(y_indices)

        # 获取最小和最大的列索引
        x_min, x_max = lib.min(x_indices), lib.max(x_indices)

        # 更新边界框数组/张量
        if tensor_type == np.ndarray:
            box[b] = [x_min, y_min, x_max, y_max]
        elif tensor_type == torch.Tensor:
            box[b] = torch.tensor([x_min.item(), y_min.item(), x_max.item(), y_max.item()], device=device)

    return box

def box_from_landmark(landmarks):
    """
    根据地标坐标计算边界框。

    参数:
    landmarks (torch.Tensor): 地标坐标，形状为 (n, m, 2) 或 (n, m, 3)。

    返回:
    bounding_box (torch.Tensor): 边界框，形状为 (n, 4)，每个框包含 (x1, y1, x2, y2)。
    """
    x_coords = landmarks[:, :, 0]
    y_coords = landmarks[:, :, 1]
    x1 = torch.min(x_coords, dim=1).values
    y1 = torch.min(y_coords, dim=1).values
    x2 = torch.max(x_coords, dim=1).values
    y2 = torch.max(y_coords, dim=1).values
    return torch.stack([x1, y1, x2, y2], dim=1)


import torch
import numpy as np
from typing import Any, Dict, List, Union, Callable, Optional

class Sort:
    METHOD = ["original", "conf", "area", "exact", "confarea", "confexact"]
    
    @staticmethod
    def get_indices(
        method: str = "conf", 
        conf: Optional[Union[torch.Tensor, np.ndarray, list]] = None,
        mask: Optional[Union[torch.Tensor, np.ndarray, list]] = None,
        box: Optional[Union[torch.Tensor, np.ndarray, list]] = None,
        shape: Optional[Union[tuple, list]] = None
    ) -> List[int]:
        """
        基于指定方法获取排序索引（支持智能降级）
        
        参数:
            method: 排序方法，可选 "conf", "area", "exact", "confarea", "confexact"
            conf: 置信度张量/数组/列表（长度n，可选）
            mask: 掩码张量/数组/列表（形状(n, h, w)，可选）
            box: 边界框张量/数组/列表（形状(n, 4)，格式(x1,y1,x2,y2)，可选）
            shape: 图像形状 (h, w)，用于精确面积计算（可选）
            
        返回:
            排序后的索引列表
            
        行为说明:
            1. 当指定包含conf的方法（如confarea）但缺少conf时，降级为对应非conf方法（如area）
            2. 当指定包含area/exact的方法但缺少mask/box时，降级为对应非area/exact方法（如conf）
            3. 降级时会记录WARNING日志，最终无法降级时使用original方法
        """
        # 基础校验：方法合法性
        if method not in Sort.METHOD:
            raise ValueError(f"不支持的排序方法: {method}，可选 {Sort.METHOD}")
        
        # 统一转换为Tensor并记录有效性（None表示无效）
        conf = Sort._to_tensor(conf) if conf is not None else None
        mask = Sort._to_tensor(mask) if mask is not None else None
        box = Sort._to_tensor(box) if box is not None else None

        # 定义辅助函数：检查数据有效性并返回长度
        def check_data(data: Optional[torch.Tensor]) -> Optional[int]:
            if data is None:
                return None
            if data.ndim == 0:  # 标量（长度为1）
                return 1
            if data.ndim == 1:
                return data.shape[0]
            if data.ndim == 2 and data.shape[1] == 4:  # box格式(n,4)
                return data.shape[0]
            if data.ndim == 3:  # mask格式(n,h,w)
                return data.shape[0]
            raise ValueError(f"数据维度非法: {data.ndim}（支持1D/2D(n,4)/3D(n,h,w)）")

        # 定义辅助函数：获取数据长度（优先级：conf > mask > box）
        def get_n_items() -> Optional[int]:
            n_conf = check_data(conf)
            n_mask = check_data(mask)
            n_box = check_data(box)
            
            # 优先使用conf的长度（若有效）
            if n_conf is not None:
                if n_mask is not None and n_mask != n_conf:
                    raise ValueError(f"mask长度({n_mask})与conf长度({n_conf})不一致")
                if n_box is not None and n_box != n_conf:
                    raise ValueError(f"box长度({n_box})与conf长度({n_conf})不一致")
                return n_conf
            # 其次使用mask的长度（若有效）
            if n_mask is not None:
                if n_box is not None and n_box != n_mask:
                    raise ValueError(f"box长度({n_box})与mask长度({n_mask})不一致")
                return n_mask
            # 最后使用box的长度（若有效）
            if n_box is not None:
                return n_box
            return None

        # 定义辅助函数：检查数据可用性（是否有至少一个有效数据）
        def has_data() -> bool:
            return check_data(conf) is not None or check_data(mask) is not None or check_data(box) is not None

        # 定义辅助函数：记录降级日志
        def log_downgrade(from_method: str, to_method: str, reason: str):
            logger.warning(f"方法 {from_method} 因{reason}，降级为 {to_method}")

        # ------------------------------
        # 核心逻辑：智能降级循环
        # ------------------------------
        current_method = method
        while True:
            logger.debug(f"尝试方法: {current_method}")
            
            # ------------------------------
            # 阶段1：检查当前方法是否可行
            # ------------------------------
            feasible = False
            try:
                # 检查当前方法的基础依赖
                if current_method == "original":
                    feasible = True  # 无需依赖，直接可行
                elif current_method == "conf":
                    feasible = check_data(conf) is not None  # 需要conf有效
                elif current_method in ["area", "exact"]:
                    # 需要mask或box有效（data_available）
                    data_available = check_data(mask) is not None or check_data(box) is not None
                    feasible = data_available
                elif current_method in ["confarea", "confexact"]:
                    # 需要conf有效 AND mask/box有效（data_available）
                    data_available = check_data(mask) is not None or check_data(box) is not None
                    feasible = (check_data(conf) is not None) and data_available

                if feasible:
                    # 可行：检查数据长度一致性（已通过check_data隐含校验）
                    n_items = get_n_items()
                    if n_items is None or n_items == 0:
                        raise ValueError("有效数据长度为0")
                    break  # 停止降级

            except Exception as e:
                # 当前方法不可行（参数错误），记录错误并继续降级
                logger.debug(f"方法 {current_method} 不可行: {str(e)}")

            # ------------------------------
            # 阶段2：确定降级目标方法
            # ------------------------------
            if current_method == "original":
                # 已经是原始方法，无法再降级
                log_downgrade(current_method, "none", "无有效数据且无降级空间")
                return list(range(get_n_items() or 0))  # 返回空或原始顺序

            # 根据当前方法类型确定降级目标
            if current_method in ["conf", "confarea", "confexact"]:
                # 包含conf的方法：优先降级到非conf的对应方法（area/exact），再降级到original
                if current_method == "conf":
                    target_method = "original"  # conf无依赖，只能降级到original
                    reason = "缺少conf参数"
                else:  # confarea/confexact
                    # 检查是否缺少conf或data_available
                    if check_data(conf) is None:
                        target_method = "area" if current_method == "confarea" else "exact"
                        reason = "缺少conf参数"
                    else:
                        data_available = check_data(mask) is not None or check_data(box) is not None
                        if not data_available:
                            target_method = "area" if current_method == "confarea" else "exact"
                            reason = "缺少mask/box参数"
                        else:
                            # 理论上不会到这里（阶段1已校验可行）
                            target_method = "original"
                            reason = "未知错误"
            elif current_method in ["area", "exact"]:
                # 包含area/exact的方法：优先降级到conf（如果有），再降级到original
                if check_data(conf) is not None:
                    target_method = "conf"
                    reason = "缺少mask/box参数"
                else:
                    target_method = "original"
                    reason = "缺少mask/box参数且无conf"
            else:
                # 未知方法，强制降级到original
                target_method = "original"
                reason = "未知方法"

            # 执行降级
            log_downgrade(current_method, target_method, reason)
            current_method = target_method

        # ------------------------------
        # 阶段3：使用最终方法生成索引
        # ------------------------------
        try:
            n_items = get_n_items()
            if n_items is None or n_items == 0:
                return []

            # 设备一致性检查（所有有效数据必须在同一设备）
            devices = set()
            if check_data(conf) is not None:
                devices.add(conf.device)
            if check_data(mask) is not None:
                devices.add(mask.device)
            if check_data(box) is not None:
                devices.add(box.device)
            if len(devices) > 1:
                raise ValueError(f"所有输入（conf/mask/box）需在同一设备上，当前设备：{devices}")
            device = devices.pop() if devices else None

            # 生成排序值
            if current_method == "original":
                indices = list(range(n_items))
            elif current_method == "conf":
                indices = torch.sort(conf, descending=True)[1].tolist()
            elif current_method == "area":
                data_type = "mask" if check_data(mask) is not None else "box"
                data = mask if data_type == "mask" else box
                values = Sort.get_area(data, data_type)
                indices = torch.sort(values, descending=True)[1].tolist()
            elif current_method == "exact":
                data_type = "mask" if check_data(mask) is not None else "box"
                data = mask if data_type == "mask" else box
                values = Sort.get_exact(data, data_type, shape)
                indices = torch.sort(values, descending=True)[1].tolist()
            elif current_method == "confarea":
                data_type = "mask" if check_data(mask) is not None else "box"
                data = mask if data_type == "mask" else box
                area = Sort.get_area(data, data_type)
                values = area * conf
                indices = torch.sort(values, descending=True)[1].tolist()
            elif current_method == "confexact":
                data_type = "mask" if check_data(mask) is not None else "box"
                data = mask if data_type == "mask" else box
                exact = Sort.get_exact(data, data_type, shape)
                values = exact * conf
                indices = torch.sort(values, descending=True)[1].tolist()
            else:
                raise ValueError(f"不支持的方法: {current_method}")

            return indices

        except Exception as e:
            logger.error(f"排序过程中发生错误: {str(e)}")
            # 错误时返回原始顺序（基于有效数据长度）
            return list(range(get_n_items() or 0))
    
    @staticmethod
    def sort(
        indices: List[int], 
        **kwargs: Union[torch.Tensor, np.ndarray, list, None]
    ) -> Dict[str, Union[torch.Tensor, np.ndarray, List[Any]]]:
        """
        根据索引对任意数据进行同步排序
        
        参数:
            indices: 排序索引列表（长度n）
            **kwargs: 待排序数据（键值对，如 {"mask": mask, "box": box, "conf": conf}）
            
        返回:
            Dict[str, ...]: 排序后的数据字典（保持原始数据类型）
            
        注意:
            输入数据需与indices长度匹配（n），否则会触发索引越界错误
        """
        indices_tensor = torch.tensor(indices)
        
        sorted_data: Dict[str, Any] = {}
        for name, data in kwargs.items():
            if data is None:
                sorted_data[name] = None
                continue
                
            # 处理不同数据类型
            if isinstance(data, np.ndarray):
                indices_np = indices_tensor.cpu().numpy()
                sorted_data[name] = data[indices_np]
            elif isinstance(data, torch.Tensor):
                device = data.device
                sorted_data[name] = data[indices_tensor.to(device)]
            elif isinstance(data, list):
                sorted_data[name] = [data[i] for i in indices]
            else:
                sorted_data[name] = data  # 其他类型（如标量）保持不变
                
        return sorted_data
    
    # ------------------------------
    # 辅助方法（增强鲁棒性）
    # ------------------------------
    @staticmethod
    def _to_tensor(data: Union[torch.Tensor, np.ndarray, list, None]) -> Optional[torch.Tensor]:
        """统一转换为torch.Tensor（支持列表/ndarray/Tensor）"""
        if data is None:
            return None
        if isinstance(data, list):
            data = np.array(data)  # 列表转ndarray
        if isinstance(data, np.ndarray):
            return torch.from_numpy(data)
        return data  # 已为Tensor
    
    @staticmethod
    def get_area(
        data: torch.Tensor, 
        data_type: str = "mask"
    ) -> torch.Tensor:
        """计算面积（支持 mask/box）
        
        Args:
            data: 输入数据
                - mask: 3D张量 (n, h, w)，表示每个候选区域的二值/概率掩码
                - box: 2D张量 (n, 4)，表示边界框坐标 (x1, y1, x2, y2)
            data_type: 数据类型标识（"mask" 或 "box"）
            
        Returns:
            torch.Tensor: 每个候选区域的面积（n,）
            
        注意:
            - 当data_type="mask"时：
                - 若掩码为二值（0/1），面积为非零像素数（有效区域大小）
                - 若掩码为概率掩码（如0~1连续值），面积为置信度>0的像素数
            - 当data_type="box"时：
                - 面积 = (x2 - x1) * (y2 - y1)（自动处理越界坐标）
        """
        if data_type == "mask":
            return torch.count_nonzero(data, dim=(1, 2))
        elif data_type == "box":
            return (data[:, 2] - data[:, 0]) * (data[:, 3] - data[:, 1])
        else:
            raise ValueError(f"不支持的数据类型: {data_type}，请使用'mask'或'box'")
    
    @staticmethod
    def get_exact(
        data: torch.Tensor, 
        data_type: str = "mask", 
        shape: Optional[Union[tuple, list]] = None
    ) -> torch.Tensor:
        """计算精确面积（支持 mask/box）
        
        Args:
            data: 输入数据（同get_area）
            data_type: 数据类型标识（同get_area）
            shape: 图像形状 (h, w)，仅当data_type="box"时有效，用于裁剪越界坐标
            
        Returns:
            torch.Tensor: 每个候选区域的精确面积（n,）
            
        注意:
            - 当data_type="mask"时：
                - 精确面积 = 掩码所有像素值的和（适用于概率掩码，反映区域总置信度）
                - 若为二值掩码，结果与get_area一致（非零像素数）
            - 当data_type="box"时：
                - 精确面积 = (x2_clamped - x1_clamped) * (y2_clamped - y1_clamped)
                - 坐标裁剪规则：x1 = max(0, min(x1, w)), x2 = max(0, min(x2, w))
                              y1 = max(0, min(y1, h)), y2 = max(0, min(y2, h))
        """
        if data_type == "mask":
            return torch.sum(data, dim=(1, 2))
        elif data_type == "box":
            box = data.clone()
            if shape is not None:
                h, w = shape
                # 裁剪坐标到图像范围内
                box[:, 0] = torch.clamp(box[:, 0], 0, w)  # x1
                box[:, 1] = torch.clamp(box[:, 1], 0, h)  # y1
                box[:, 2] = torch.clamp(box[:, 2], 0, w)  # x2
                box[:, 3] = torch.clamp(box[:, 3], 0, h)  # y2
            return (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
        else:
            raise ValueError(f"不支持的数据类型: {data_type}，请使用'mask'或'box'")
    
    # ------------------------------
    # 动态方法支持（扩展排序键）
    # ------------------------------
    @staticmethod
    def __getattr__(name: str) -> Callable[..., Dict[str, Any]]:
        """动态方法：支持 Sort.kps(conf=..., kps=...) 等扩展排序"""
        def dynamic_method(
            method: str = "conf", 
            conf: Optional[Union[torch.Tensor, np.ndarray, list]] = None,
            **kwargs: Union[torch.Tensor, np.ndarray, list, None]
        ) -> Dict[str, Any]:
            # 自动识别数据类型（mask/box/kps等）
            data_keys = [k for k in kwargs if kwargs[k] is not None]
            if len(data_keys) == 0:
                raise ValueError("动态方法需要至少一个数据参数（如mask=..., box=...）")
            if len(data_keys) > 1:
                raise ValueError("动态方法仅支持单个数据参数（如 Sort.mask(conf=conf)）")
            
            # 提取数据和类型标识
            data_key = data_keys[0]
            data = kwargs[data_key]
            data_type = data_key.lower()  # 自动推断类型（mask/box/kps）
            
            # 生成排序索引
            indices = Sort.get_indices(
                method=method,
                conf=conf,
                **{data_key: data}  # 传递具体数据参数
            )
            
            # 准备排序数据（包含原始数据和辅助参数）
            sort_kwargs = {data_key: data}
            if conf is not None:
                sort_kwargs["conf"] = conf
            
            # 执行排序
            return Sort.sort(indices, **sort_kwargs)
            
        return dynamic_method

'''
class Sort:
    METHOD = ["original", "area", "exact", "conf", "confarea", "confexact"]

    @staticmethod
    def _check_conf(conf, n_items, device):
        if conf is not None:
            if conf.shape != (n_items,):
                raise ValueError(f"conf 的形状应为 ({n_items},)")
            return conf.to(device)
        return None

    @staticmethod
    def _sort_by(values, descending=True):
        return torch.sort(values, descending=descending)[1].tolist()

    @staticmethod
    def _sort_by_conf(values, conf, method):
        if method == 'conf':
            return Sort._sort_by(conf) if conf is not None else list(range(len(values)))
        elif method in ['confarea', 'confexact']:
            return Sort._sort_by(values * conf) if conf is not None else Sort._sort_by(values)
        else:
            return Sort._sort_by(values)

    @staticmethod
    def mask(mask, method='exact', conf=None):
        device = mask.device
        n_mask = mask.shape[0]
        conf = Sort._check_conf(conf, n_mask, device)

        if method == 'original':
            return list(range(n_mask))
        elif 'area' in method:
            values = torch.count_nonzero(mask, dim=(1, 2))
        elif 'exact' in method:
            values = torch.sum(mask, dim=(1, 2))
        elif method == 'conf':
            return Sort._sort_by(conf) if conf is not None else list(range(n_mask))
        elif method not in Sort.METHOD:
            raise ValueError(f"Unsupported sorting method: {method}")

        return Sort._sort_by_conf(values, conf, method)

    @staticmethod
    def box(box, method="exact", conf=None, shape=None):
        if box.ndim != 2 or box.shape[1] != 4:
            raise ValueError("box 的形状应为 (n, 4)")

        device = box.device
        n_box = box.shape[0]
        conf = Sort._check_conf(conf, n_box, device)

        if method == 'original':
            return list(range(n_box))
        elif 'area' in method:
            values = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
        elif 'exact' in method:
            if shape is not None:
                box = box_within_shape(box, shape)
            values = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
        elif method == 'conf':
            return Sort._sort_by(conf) if conf is not None else list(range(n_box))
        elif method not in Sort.METHOD:
            raise ValueError(f"Unsupported sorting method: {method}")

        return Sort._sort_by_conf(values, conf, method)
'''

from scipy.ndimage import label, generate_binary_structure
# 提取边缘关键点
def keypoints_from_edge(mask, num_segments=10):
    """
    提取mask边缘的关键点
    :param mask: 输入的mask
    :param num_segments: 分段数量
    :return: 关键点的坐标列表
    """
    # 将mask转换为numpy数组
    mask_np = mask.squeeze().cpu().numpy()
    
    # 使用结构元素来检测边缘
    structure = generate_binary_structure(2, 2)
    labeled_array, num_features = label(mask_np > 0, structure=structure)
    
    # 提取边缘像素
    edge_pixels = np.where(labeled_array > 0)
    
    # 如果边缘像素数量少于num_segments，则返回所有边缘像素
    if len(edge_pixels[0]) < num_segments:
        return list(zip(edge_pixels[0], edge_pixels[1]))
    
    # 从边缘像素中均匀选择关键点
    step = len(edge_pixels[0]) // num_segments
    key_points = [(edge_pixels[0][i * step], edge_pixels[1][i * step]) for i in range(num_segments)]
    
    return key_points


def calc_offset(coord1, coord2):
    """
    计算坐标点2相对于坐标点1的偏移值。

    参数:
    coord1 (torch.Tensor): 第一个坐标点张量，形状为 (batch_size, 2)。
    coord2 (torch.Tensor): 第二个坐标点张量，形状为 (batch_size, 2)。

    返回:
    torch.Tensor: 偏移值张量，形状为 (batch_size, 2)，分别为 (offset_x, offset_y)。
    """
    # 确保输入的张量形状正确
    if coord1.shape[-1] != 2 or coord2.shape[-1] != 2:
        raise ValueError("输入的坐标点张量必须具有形状 (batch_size, 2)")
    
    # 计算偏移值
    offset = coord2 - coord1
    return offset

# 还没有debug
def relative_coord(coord, reference_box, scale=None):
    """
    将原始坐标转换为相对于边界框左上角的相对坐标。

    :param coord: 原始坐标，形状为坐标 (m, coord_dim) 或 关键点（坐标组） (n, m, coord_dim)
    :param reference_box: 边界框，形状为 (n, 4)，内部为 (x1, y1, x2, y2)
    :param scale: 参照边界框的缩放因子，如果为 None，说明没有进行缩放
    :return: 相对坐标，形状为坐标 (n, coord_dim) 或 关键点（坐标组） (n, m, coord_dim)
    """
    # 检查输入形状
    if len(coord.shape) not in (2, 3):
        raise ValueError("coord 的形状必须是 (m, coord_dim) 或 (n, m, coord_dim)")
    if len(reference_box.shape) != 2 or reference_box.shape[1] != 4:
        raise ValueError("reference_box 的形状必须是 (n, 4)")

    # 提取边界框的左上角坐标
    box_x1 = reference_box[:, 0]
    box_y1 = reference_box[:, 1]

    # 检查 coord 的形状
    if len(coord.shape) == 2:
        # 单个坐标 (m, 2) 或 (m, 3)
        coord_dim = coord.shape[1]
        rel_coord = coord[:, :2] - torch.stack([box_x1, box_y1], dim=-1)
    elif len(coord.shape) == 3:
        # 关键点组 (n, m, 2) 或 (n, m, 3)
        coord_dim = coord.shape[2]
        rel_coord = coord[:, :, :2] - torch.stack([box_x1, box_y1], dim=-1).unsqueeze(1)

    # 如果坐标维度为3，保留第三维
    if coord_dim == 3:
        if len(coord.shape) == 2:
            rel_coord = torch.cat([rel_coord, coord[:, 2:]], dim=-1)
        elif len(coord.shape) == 3:
            rel_coord = torch.cat([rel_coord, coord[:, :, 2:]], dim=-1)

    # 处理缩放因子
    if scale is not None:
        if isinstance(scale, (int, float)):
            rel_coord = rel_coord * scale  # 直接进行标量运算
        elif isinstance(scale, torch.Tensor):
            if scale.dim() == 0:
                scale = scale.item()  # 将标量张量转换为 Python 标量
            elif scale.dim() == 1 and len(coord.shape) == 2:
                scale = scale.unsqueeze(-1)  # 将 (n,) 转换为 (n, 1)，并将 scale 的值保留在第2维
            elif scale.dim() == 1 and len(coord.shape) == 3:
                scale = scale.unsqueeze(-1).unsqueeze(-1)  # 将 (n,) 转换为 (n, 1, 1)，并将 scale 的值保留在第3维
            elif scale.dim() == 2 and len(coord.shape) == 3:
                scale = scale.unsqueeze(1)  # 将 (n, 1) 转换为 (n, 1, 1)，并将 scale 的值保留在第3维
            else:
                raise ValueError("scale 必须是标量、一维张量或二维张量")

            # 进行张量与张量或标量的运算
            rel_coord = rel_coord * scale
        else:
            raise ValueError("scale 必须是标量、一维张量或二维张量")

    return rel_coord

def relative_box(box, reference_box, scale=None):
    """
    计算原始边界框相对于参照边界框左上角的相对边界框。

    :param box: 原始边界框，形状为 (n, 4)，内部为 (x1, y1, x2, y2)
    :param reference_box: 参照边界框，形状为 (n, 4)，内部为 (x1, y1, x2, y2)
    :param scale: 参照边界框的缩放因子，标量，或形状为 (n,) 的张量，如果为 None，说明没有进行缩放
    :return: 相对边界框，形状为 (n, 4)，内部为 (x1, y1, x2, y2)
    """
    # 提取参照边界框的左上角坐标
    box_x1 = reference_box[:, 0]
    box_y1 = reference_box[:, 1]

    # 计算相对边界框
    if isinstance(box, torch.Tensor):
        rel_box = box - torch.stack([box_x1, box_y1, box_x1, box_y1], dim=-1)
    elif isinstance(box, np.ndarray):
        rel_box = np.stack([box[:, 0] - box_x1, box[:, 1] - box_y1, box[:, 2] - box_x1, box[:, 3] - box_y1], axis=-1)
    else:
        raise TypeError(f"relative_box 仅支持 numpy 或 torch 输入: {type(box)}")

    if scale is not None:
        if isinstance(scale, (int, float)) or isinstance(scale, torch.Tensor) and scale.dim() == 2:
            pass
        elif isinstance(scale, torch.Tensor) and scale.dim() == 0:
            scale = scale.item()
        elif isinstance(scale, torch.Tensor) and scale.dim() == 1:
            scale = scale.unsqueeze(-1)  # 将 (n,) 转换为 (n, 1)
        else:
            raise ValueError("scale 必须是标量、一维张量或二维张量")
        
        rel_box = rel_box * scale

    return rel_box

def convert_to_int(value):
    if isinstance(value, int):
        return value
    elif isinstance(value, float):
        return int(round(value))
    elif isinstance(value, str):
        try:
            return int(round(value))
        except ValueError:
            raise ValueError(f"Cannot convert string '{value}' to integer.")
    elif isinstance(value, (list, tuple)):
        return type(value)(convert_to_int(v) for v in value)
    elif isinstance(value, np.ndarray):
        return value.astype(int)
    elif isinstance(value, torch.Tensor):
        return value.to(torch.int32)
    else:
        raise TypeError(f"Unsupported type for width/height: {type(value)}")