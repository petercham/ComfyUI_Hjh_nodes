"""
image_saver.py (v0.98 - GPU集群-任务-环节缓存分离架构)

✅ 严格遵循要求：
   1. TaskInfo 绑定 image + config（任务唯一）
   2. 环节缓存（fidelity/params/path_plan）独立管理，多任务共享
   3. 所有环节接口无参数，通过 TaskInfo 驱动
   4. 缓存 LRU + 原子更新，性能最优
   5. config 局部参数更新关联 hash 及数据
"""

from __future__ import annotations
from pathlib import Path
from typing import (
    Dict, List, Tuple, Optional, Any, Union, Literal, NamedTuple
)
from dataclasses import dataclass, field, replace
import os
import numpy as np
import torch
import torch.nn.functional as F
import imageio.v3 as iio
from PIL import Image as PILImage
from collections import OrderedDict

# 使用 xxhash 的 xxh3_64
try:
    import xxhash
    class Hasher:
        @staticmethod
        def hexdigest(data: Union[bytes, memoryview]) -> str:
            # xxhash 可以直接处理 memoryview，实现零拷贝
            return xxhash.xxh3_64(data).hexdigest()
except ImportError:
    import hashlib
    class Hasher:
        @staticmethod
        def hexdigest(data: bytes) -> str:
            # 无加密需求，只需要高性能低碰撞
            return hashlib.blake2b(data, digest_size=16).hexdigest()

from .path_hook import PathHook, PathPlan
from .logger import logger


# ===== 核心数据结构 =====
class FormatInfo(NamedTuple):
    """格式信息

    ``backend``：写出后端，默认 ``"imageio"`` 保旧三参构造兼容；
    png 16-bit / exr half 的精度路由在 ``write()`` 分流点按批次 dtype
    二次判定为 ``"pyav"``（见 ``_resolve_backend``，单一真源）。
    """
    container: str
    codec: str
    extension: str
    backend: str = "imageio"

@dataclass(frozen=True)
class TaskInfo:
    """任务信息（绑定 image + config）"""
    image: np.ndarray           # 规范化后的 (N, H, W, C) 连续内存
    task_hash: str              # 源数据哈希（用于快速判断是否需要重建任务）
    config: "SaveConfig"        # 完整配置（不变）
    # ✅ 计算环节 hash，缓存索引（遵循 frozen 约束，解耦预创建不完整实例，和更新 config 后计算）
    fidelity_hash: str          # fidelity_info 缓存索引
    path_plan_hash: str         # path_plan 缓存索引
    params_hash: str            # write_params 缓存索引
    # ✅ 任务内缓存（无需全局共享）
    prepared_list: Optional[PreparedList] = None  # 预处理结果
    path_context: Optional[PathContext] = None    # 路径上下文

@dataclass
class PreparedList:
    """预处理后的数据（任务专属）"""
    batches: List[np.ndarray]

@dataclass
class PathContext:
    """路径上下文（任务专属）"""
    full_paths: List[str]

class SaveResult(NamedTuple):
    saved_paths: List[str]
    path_plan: PathPlan
    # Saver 品质语义（SP-0 §3）：quality 未映射到任何原生参数时
    # quality_applied=False；映射了的附 effective_* 回显（含 quality_tier 档位名）。
    quality_applied: bool = False
    effective_params: Optional[Dict[str, Any]] = None


# ===== ✅ 核心：SaveConfig（参数校验核心）=====
@dataclass
class SaveConfig:
    """保存配置（支持灵活更新 + 严格校验）"""
    # 环节缓存相关参数
    format: str = "png"
    quality: float = 0.85   # ✅ 严格限制2位小数
    fps: Optional[float] = None  # 视频格式自动替换为 24.0
    need_hdr: bool = True
    keep_alpha: bool = True
    channels: str = "auto"  # 仅 png 生效：auto / grayscale / RGB / RGBA

    # 处理源数据相关参数
    max_frames_per_file: Optional[int] = None   # 仅 sequence 时有效
    replace_white: bool = False  # 仅 use_alpha 时有效
    hdr_mapping: Literal["linear", "log", "gamma2.2"] = "linear"  # 仅 use_hdr 时有效
    
    # 写入数据用参数
    meta: Optional[Dict[str, Union[str, int, float]]] = None
    
    # 规划路径参数
    filename_prefix: str = "normedio"
    timefolder: Literal[0, 1, 2, 3] = 0     # 0: 无; 1: 年/; 2: 年/月/; 3: 年/月/日
    suffixes: Optional[List[str]] = None    # ✅ 空列表注册为 None
    size: Optional[Union[int, Tuple[int, int]]] = None  # ✅ 0 或 (0,0) 注册为 None

    def __post_init__(self):
        """✅ 严格参数校验"""
        # 1. format 验证
        if not isinstance(self.format, str) or not self.format:
            raise ValueError("format must be non-empty string")

        # 1b. channels 验证（仅 png 生效，其余格式忽略但取值仍须合法）
        if self.channels not in {"auto", "grayscale", "RGB", "RGBA"}:
            raise ValueError(
                f"channels must be one of ['auto', 'grayscale', 'RGB', "
                f"'RGBA'], got {self.channels!r}"
            )

        # 2. Quality 限制2位小数
        if not isinstance(self.quality, (int, float)):
            raise TypeError("quality must be numeric")
        self.quality = round(float(self.quality), 2)  # ✅ 严格2位小数
        if not (0.0 <= self.quality <= 1.0):
            raise ValueError("quality must be between 0.0 and 1.0")

        # 3. FPS 验证
        if self.fps is not None:
            if not isinstance(self.fps, (int, float)):
                raise TypeError("fps must be numeric or None")
            if self.fps <= 0:
                raise ValueError("fps must be positive")
        # format 为视频格式时，fps 为 None 或 0 自动按 24.0 注册
        if not self.fps and self.format in VIDEO_FORMATS_NO_AUDIO:
            self.fps = 24.0

        # 4. suffixes 处理：空列表、空字符串 → None
        if self.suffixes and len(self.suffixes) == 0:
            object.__setattr__(self, 'suffixes', None)

        # 5. size 处理：0 或 (0,x), (x,0) → None
        if self.size is not None:
            if isinstance(self.size, (int, float)):
                if self.size == 0:
                    object.__setattr__(self, 'size', None)
            elif isinstance(self.size, (tuple, list)) and len(self.size) == 2:
                if self.size[0] == 0 or self.size[1] == 0:
                    object.__setattr__(self, 'size', None)
            else:
                raise TypeError("size must be int, float, or 2-tuple")

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "SaveConfig":
        """从字典构建配置（支持增量更新）"""
        # 过滤有效字段
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in valid_fields}
        return cls(**filtered_dict)

    def update(self, **kwargs) -> "SaveConfig":
        """增量更新配置（返回新实例）"""
        # 过滤有效字段
        valid_fields = {f.name for f in self.__dataclass_fields__.values()}
        update_dict = {k: v for k, v in kwargs.items() if k in valid_fields}
        return replace(self, **update_dict)


# ===== 格式配置 =====
@dataclass(frozen=True)
class FormatConfig:
    ico_size: int = 256
    icns_size: int = 1024
    gif_min_colors: int = 2
    gif_max_colors: int = 256
    jpeg_min_quality: int = 10
    jpeg_max_quality: int = 95
    crf_maps: Dict[str, Tuple[int, int]] = field(default_factory=lambda: {
        "h264": (18, 28), "hevc": (20, 30), "vp9": (25, 40), "av1": (25, 45), "mpeg4": (2, 31),
    })

    @property
    def gif_color_range(self) -> int:
        return self.gif_max_colors - self.gif_min_colors

_FORMAT_CONFIG = FormatConfig()

# 格式常量
SUPPORTED_DTYPES = [np.uint8, np.float32, np.float64, np.float16]
HDR_DTYPES = [np.float32, np.float64, np.float16]
_BASE_IMAGE = ["jpg", "jpeg", "jfif", "bmp", "gif"]
_ALPHA_IMAGE = ["avif", "png", "webp", "j2c", "j2k", "jp2", "jpc", "jpf", "jpx", "icns", "ico", "exr", "tif", "tiff"]
_HDR_IMAGE = ["exr", "hdr", "pfm", "tiff", "tif"]
_HDR_CODEC = ["vp9", "hevc", "av1"]
IMAGE_FORMATS = _BASE_IMAGE + _ALPHA_IMAGE
# SP-1：avif 移出序列集——单帧 AVIF 走图像分支，序列分支会误注 duration
# 并污染 fps 语义（SP-0 §2）。放行集由 SINGLE_FRAME_IMAGE_FORMATS 承接。
SEQUENCE_IMAGE = ["apng", "gif", "tiff", "webp"]
# 单编解码无声视频格式（SaveSequenceAdvanced 使用；用于 fps 默认判定，与下面 :232 有音轨三段式区分）
VIDEO_FORMATS_NO_AUDIO = ["mp4:h264", "mp4:hevc", "mp4:mpeg4", "mkv:h264", "mkv:hevc", "mkv:mpeg4", "mkv:vp9", "mkv:av1"]

# 视频序列格式（无音频流）
# 完全免费
FREE_SEQUENCE_VIDEO = ["mkv:av1", "mkv:vp9", "webm:av1", "webm:vp9", "mxf:cineform", "nut:rawvideo"]
# 需商业授权的常用格式
COMMON_SEQUENCE_VIDEO = ["mp4:h264", "mp4:hevc", "mkv:h264", "mkv:hevc", "mov:h264", "mov:hevc", "ts:h264", "avi:mpeg4"]
# 所有视频序列格式
SEQUENCE_VIDEO = list(sorted(set(FREE_SEQUENCE_VIDEO + COMMON_SEQUENCE_VIDEO)))

# 音频格式
# 完全免费
FREE_AUDIO_FORMATS = [
  "ape:ape", "flac:flac", "gsm:gsm", 
  "m4a:alac", "mp2:mp2", "mp3:mp3", 
  "nut:pcm_s16le", "nut:pcm_s24le", "nut:pcm_s32le", 
  "ogg:opus", "ogg:vorbis", 
  "wav:pcm_s16le", "wav:pcm_s24le", "wav:pcm_s32le", 
  "wv:wavpack", 
]
# 需商业授权的常用格式
COMMON_AUDIO_FORMATS = ["mp4:aac", "m4a:aac", "3gp:amr-nb", "3gp:amr-wb", "ts:aac_latm"]
# DEPRECATED / UNUSED: 音频格式表（20 种），当前没有任何节点消费，audio 后端走独立模块。
# 本轮仅保留登记，不激活、不删除历史定义；后续 SaveAudio 票据需重新评估。
AUDIO_FORMATS_LEGACY = list(sorted(set(FREE_AUDIO_FORMATS + COMMON_AUDIO_FORMATS)))

# 视频格式（有音频流）
# 完全免费
FREE_VIDEO_FORMATS = [
  "mkv:av1:flac", "mkv:av1:opus", "mkv:av1:pcm_s16le", "mkv:av1:pcm_s24le", "mkv:av1:pcm_s32le", 
  "mkv:ffv1:flac", "mkv:ffv1:pcm_s16le", "mkv:ffv1:pcm_s24le", "mkv:ffv1:pcm_s32le", "mkv:vp9:opus", "mkv:vp9:mp3",
  "webm:av1:opus", "webm:vp9:opus",
  "mxf:cineform:flac", "mxf:cineform:pcm_s16le", "mxf:cineform:pcm_s24le", "mxf:cineform:pcm_s32le",
  "nut:rawvideo:pcm_s16le", "nut:rawvideo:pcm_s24le", "nut:rawvideo:pcm_s32le"
]
# 需商业授权的常用格式
COMMON_VIDEO_FORMATS = [
  "mp4:h264:aac", "mp4:hevc:aac", 
  "mkv:h264:aac", "mkv:h264:alac", "mkv:hevc:aac", "mkv:hevc:alac",
  "mov:h264:aac", "mov:h264:alac", "mov:hevc:aac",
  "ts:h264:aac", "ts:h264:mp3",
  "avi:mpeg4:mp3"
]
# 有音轨三段式视频格式（32 种），当前没有任何节点消费，仅供后续参考登记，不激活。
VIDEO_FORMATS_WITH_AUDIO = list(sorted(set(FREE_VIDEO_FORMATS + COMMON_VIDEO_FORMATS)))

# 说明：SEQUENCE_* 指「单文件内多帧容器」（APNG/GIF/WebP 等），与「图像队列」的文件集合分批调度无关。
SEQUENCE_FORMATS = list(sorted(set(SEQUENCE_IMAGE + SEQUENCE_VIDEO)))

# 单帧图像格式放行集。SEQUENCE_* 指「单文件内多帧容器」，单帧格式与之分开，
# 不得进 SEQUENCE_IMAGE（会误加 duration 并破坏该语义）。
# hdr/pfm 后端实测不可达，维持排除（SP-0 §4）。
#
# SP-1 按 SP-0 §4 路由矩阵扩门：后端已实现且参数映射已存在的行直接放行——
#   png（8-bit imageio / 16-bit pyav）、jpg/jpeg/jfif/bmp/JP2 家族、avif、
#   exr（float32 imageio flags / float16 pyav half）。
# heif/heic 与 hdr/pfm 一并排除，不为小众格式引入可选依赖与部署维护成本。
SINGLE_FRAME_IMAGE_FORMATS = [
    "exr",
    "png", "jpg", "jpeg", "jfif", "bmp",
    "j2c", "j2k", "jp2", "jpc", "jpf", "jpx",
    "avif",
]

# ===== Saver 品质语义（SP-0 §3）=====
# 对外唯一旋钮 quality ∈ [0, 1]；档位命名仅用于文档与 info 声明，
# 阈值取自 exr flags 三档边界（0.34 / 0.67），三处映射共用同一组边界。
def quality_tier(quality: float) -> str:
    """quality → 档位名：draft [0, 0.34) / standard [0.34, 0.67) / max [0.67, 1.0]。"""
    if quality < 0.34:
        return "draft"
    if quality < 0.67:
        return "standard"
    return "max"

# ===== PyAV 直编规格表（SP-1）=====
# 声明式：(container, precision, 通道数) → {dtype, frame_fmt, stream_fmt,
# options}。原生编码旋钮只出现于此表（或三个 _get_*_write_params）。
# PNG 16-bit 帧格式为小端、流格式为大端，encode 前须 reformat；
# EXR half 档先 float32→float16 取整再回 float32（官方模式），避免 FFmpeg
# 截断转换丢精度。PNG 编码器在现行 FFmpeg 构建下无可用压缩选项
# （compression 探针实测被忽略），故 PNG PyAV 路径 quality_applied=False。
# SP-1-YELLOW 黄 2 清理：删除未被消费的 ``scale`` 字段（uint16 输入本就
# 为 0..65535 全量程语义、无缩放需求）与 exr ``"float"`` 三行——float32
# 一律由 ``_resolve_backend`` 分流至 imageio，pyav 只收 png 16-bit 与
# exr half 两档，故不保留不可达的 float 规格。
_PYAV_SPECS: Dict[Tuple[str, str, int], Dict[str, Any]] = {
    ("png", "16-bit", 1): {"dtype": np.uint16,
                           "frame_fmt": "gray16le", "stream_fmt": "gray16be"},
    ("png", "16-bit", 3): {"dtype": np.uint16,
                           "frame_fmt": "rgb48le", "stream_fmt": "rgb48be"},
    ("png", "16-bit", 4): {"dtype": np.uint16,
                           "frame_fmt": "rgba64le", "stream_fmt": "rgba64be"},
    ("exr", "half", 1): {"dtype": np.float32,
                         "frame_fmt": "grayf32le", "stream_fmt": "grayf32le",
                         "options": {"format": "half", "compression": "zip16"}},
    ("exr", "half", 3): {"dtype": np.float32,
                         "frame_fmt": "gbrpf32le", "stream_fmt": "gbrpf32le",
                         "options": {"format": "half", "compression": "zip16"}},
    ("exr", "half", 4): {"dtype": np.float32,
                         "frame_fmt": "gbrapf32le", "stream_fmt": "gbrapf32le",
                         "options": {"format": "half", "compression": "zip16"}},
}


# ===== 环节缓存管理器 =====
class CacheManager:
    """环节缓存管理器（类级别，多实例共享）"""
    
    def __init__(self, max_size: int = 128):
        self.max_size = max_size
        self.fidelity: OrderedDict[str, Tuple[bool, bool]] = OrderedDict()
        self.path_plan: OrderedDict[str, PathPlan] = OrderedDict()
        self.params: OrderedDict[str, Dict[str, Any]] = OrderedDict()

    def _evict_if_needed(self, cache: OrderedDict) -> None:
        """LRU 驱逐"""
        while len(cache) > self.max_size:
            cache.popitem(last=False)

    def get_fidelity(self, fidelity_hash: str) -> Optional[Tuple[bool, bool]]:
        """获取 fidelity_info 缓存"""
        info = self.fidelity.get(fidelity_hash)
        if info is not None:
            # 提升到最近使用
            self.fidelity.move_to_end(fidelity_hash, last=True)
        return info

    def set_fidelity(self, fidelity_hash: str, info: Tuple[bool, bool]) -> None:
        """设置 fidelity_info 缓存"""
        self.fidelity[fidelity_hash] = info
        self._evict_if_needed(self.fidelity)

    def get_path_plan(self, path_plan_hash: str) -> Optional[PathPlan]:
        """获取 path_plan 缓存"""
        plan = self.path_plan.get(path_plan_hash)
        if plan is not None:
            self.path_plan.move_to_end(path_plan_hash, last=True)
        return plan

    def set_path_plan(self, path_plan_hash: str, plan: PathPlan) -> None:
        """设置 path_plan 缓存"""
        self.path_plan[path_plan_hash] = plan
        self._evict_if_needed(self.path_plan)

    def get_params(self, params_hash: str) -> Optional[Dict[str, Any]]:
        """获取 write_params 缓存"""
        params = self.params.get(params_hash)
        if params is not None:
            self.params.move_to_end(params_hash, last=True)
        return params

    def set_params(self, params_hash: str, params: Dict[str, Any]) -> None:
        """设置 write_params 缓存"""
        self.params[params_hash] = params
        self._evict_if_needed(self.params)

    def clear_all(self) -> None:
        """清空所有缓存"""
        self.fidelity.clear()
        self.path_plan.clear()
        self.params.clear()


# ===== 核心 ImageSaver 类 =====
class ImageSaver:
    """
    通用图像保存器（v0.3 GPU 分布式-任务-环节缓存分离版）
    ⚠️ 残留文件清理策略：
    1. 运行时：仅清理本实例正常退出时的残留（PathHook 的 TTL=2小时，兼容30分钟长视频写入）
    2. 崩溃时：依赖 NAS 全局策略清理（find /nas -name "*.tmp" -mtime +1 -delete）
    3. 绝不跨实例清理，避免误删其他进程文件（每日重启间隔需 > TTL）
    """

    # 全局缓存管理器（类级别共享）
    _cache: CacheManager = CacheManager(max_size=128)

    def __init__(self, base_dir: str, path_hook: Optional[PathHook] = None):
        self.base_dir = Path(base_dir).resolve()
        self.path_hook = path_hook or PathHook(str(self.base_dir))

        # 实例状态
        self.task: Optional[TaskInfo] = None

    # ===== 🔑 哈希构建 =====
    def _build_task_hash(self, normalized_image: np.ndarray) -> str:
        """构建任务哈希（image）"""
        # 仅使用连续内存的源数据 image，相同任务可配置不同的具体 config
        buffer = memoryview(normalized_image)  # 避免内存拷贝
        return Hasher.hexdigest(buffer)

    def _build_fidelity_hash(self, config: SaveConfig, normalized_dtype: np.dtype, normalized_shape: Tuple[int, ...]) -> str:
        """构建 fidelity 缓存键"""
        key_bytes = f"{config.format}:{config.need_hdr}:{config.keep_alpha}:{normalized_dtype}:{normalized_shape[-1]}:{config.channels}".encode()
        return Hasher.hexdigest(key_bytes)

    def _build_path_plan_hash(self, config: SaveConfig) -> str:
        """构建 path_plan 缓存键"""
        suffix_str = str(sorted(config.suffixes)) if config.suffixes else "None"
        size_str = str(config.size) if config.size else "None"
        key_bytes = f"{config.filename_prefix}:{suffix_str}:{config.timefolder}:{size_str}".encode()
        return Hasher.hexdigest(key_bytes)

    def _build_params_hash(self, config: SaveConfig, fidelity_info: Tuple[bool, bool]) -> str:
        """构建 write_params 缓存键"""
        use_hdr, use_alpha = fidelity_info
        fps_str = f":{config.fps:.2f}" if config.fps is not None else ""
        key_bytes = f"{config.format}:{use_hdr}:{use_alpha}:{config.quality:.2f}{fps_str}".encode()
        return Hasher.hexdigest(key_bytes)

    # ===== 🔑 任务管理 =====
    def build_task(self, image: Union[torch.Tensor, np.ndarray], config_dict: Dict[str, Any]) -> TaskInfo:
        """
        创建新任务（源数据 + 配置 + 完整初始化）
        """
        # 1. 规范化图像，并获取图像 hash
        normalized_image, task_hash = self.normalize_image_and_get_hash(image)

        # 2. 验证并构建配置（自动校验）
        config = SaveConfig.from_dict(config_dict)

        # 3. 构建环节 hash（基于新配置）
        fidelity_hash = self._build_fidelity_hash(config, normalized_image.dtype, normalized_image.shape)
        path_plan_hash = self._build_path_plan_hash(config)

        # 4. 计算 fidelity_info（用于 params_hash）
        fidelity_info = self._cache.get_fidelity(fidelity_hash)
        if fidelity_info is None:
            fidelity_info = self._compute_fidelity_info(normalized_image, config)
            self._cache.set_fidelity(fidelity_hash, fidelity_info)

        params_hash = self._build_params_hash(config, fidelity_info)

        # 5. 创建完整 TaskInfo（包含 config）
        new_task = TaskInfo(
            image=normalized_image,
            task_hash=task_hash,
            config=config,
            fidelity_hash=fidelity_hash,
            path_plan_hash=path_plan_hash,
            params_hash=params_hash,
            prepared_list=None,  # 初始为空
            path_context=None,   # 初始为空
        )

        # 6. 设置当前任务
        self.task = new_task
        return new_task

    def normalize_image_and_get_hash(self, image: Union[torch.Tensor, np.ndarray]) -> str:
        """开放规范化任意图像 image 并获取其 xxhash 的接口给应用层（任务无关，避免输入大批次数据）"""
        normalized_image = hash_image = self._normalize_image(image)
        if normalized_image.shape[0] > 10:
            # 避免输入大批次数据，避免内存过大
            start, end = image[:5,...], image[-5:,...]
            hash_image = np.concatenate([start, end], axis=0)
        task_hash = self._build_task_hash(hash_image)
        return (normalized_image, task_hash,)
        

    def update_config(self, config_dict: Dict[str, Any]) -> TaskInfo:
        """
        更新当前任务的配置（触发缓存失效 + 重建）
        """
        if not self.task:
            raise RuntimeError("No task exists to update config")

        # 1. 验证并构建新配置
        new_config = SaveConfig.from_dict(config_dict)
        old_config = self.task.config

        # 2. 构建新环节 hash，并判断是否变化
        fidelity_hash = self._build_fidelity_hash(new_config, self.task.image.dtype, self.task.image.shape)
        fidelity_changed = fidelity_hash != self.task.fidelity_hash
        path_plan_hash = self._build_path_plan_hash(new_config)
        path_changed = path_plan_hash != self.task.path_plan_hash

        # 3. 获取 fidelity_info（用于 params_hash 和 prepared_changed 判断）
        fidelity_info = self._cache.get_fidelity(fidelity_hash)
        if fidelity_info is None or fidelity_changed:
            fidelity_info = self._compute_fidelity_info(self.task.image, new_config)
            self._cache.set_fidelity(fidelity_hash, fidelity_info)

        params_hash = self._build_params_hash(new_config, fidelity_info)
        params_changed = params_hash != self.task.params_hash or fidelity_changed

        # 4. 判断 prepared_list 是否需要重建
        prepared_changed = fidelity_changed

        if not prepared_changed:
            # 附加条件1：分批参数变化
            if (new_config.fps != old_config.fps or 
                new_config.max_frames_per_file != old_config.max_frames_per_file):
                prepared_changed = True

            # 附加条件2：Alpha 预乘参数变化（仅当 use_alpha=True 时有效）
            if fidelity_info[1] and new_config.replace_white != old_config.replace_white:
                prepared_changed = True

            # 附加条件3：HDR 映射参数变化（仅当 use_hdr=True 时有效）
            if fidelity_info[0] and new_config.hdr_mapping != old_config.hdr_mapping:
                prepared_changed = True

        # 5. 重建 TaskInfo，按需清理缓存
        new_task = TaskInfo(
            image=self.task.image,
            task_hash=self.task.task_hash,
            config=new_config,
            fidelity_hash=fidelity_hash,
            path_plan_hash=path_plan_hash,
            params_hash=params_hash,
            # 按需清理任务缓存
            prepared_list=None if prepared_changed else self.task.prepared_list,
            path_context=None if path_changed else self.task.path_context,
        )
        self.task = new_task
        return new_task

    def _normalize_image(self, image: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """规范化图像为 (N, H, W, C) 连续内存，以便 xxhash"""
        if isinstance(image, torch.Tensor):
            numpy_image = image.detach().cpu().numpy()
        else:
            numpy_image = image

        if numpy_image.size == 0:
            raise ValueError("Image is empty")
        if len(numpy_image.shape) not in (3, 4):
            raise ValueError(f"Unsupported shape: {numpy_image.shape}")

        if len(numpy_image.shape) == 3:
            numpy_image = numpy_image[np.newaxis, ...]

        N, H, W, C = numpy_image.shape
        if H <= 0 or W <= 0 or C not in (1, 3, 4):
            raise ValueError(f"Invalid dimensions: H={H}, W={W}, C={C}")

        if not numpy_image.flags['C_CONTIGUOUS']:
            numpy_image = np.ascontiguousarray(numpy_image)

        return numpy_image

    def _compute_fidelity_info(self, image: np.ndarray, config: SaveConfig) -> Tuple[bool, bool]:
        """计算精度信息（与 image 强相关，但结果可缓存）"""
        fmt_info = ImageSaver.get_format_info(config.format)
        is_hdr_dtype = image.dtype in HDR_DTYPES
        has_alpha = image.shape[-1] == 4
        logger.debug(f"Fidelity by {image.dtype=} and {image.shape=} - HDR={is_hdr_dtype}, Alpha={has_alpha}")

        # exr 在 float 输入下恒走有效 HDR 通道（忽略 need_hdr 开关）：
        # EXR 后端仅收 float32，走 SDR 会先 clip [0,1] 再转 uint8 后被后端拒绝。
        use_hdr = (config.need_hdr or fmt_info.container == "exr") and is_hdr_dtype and (
            fmt_info.container in _HDR_IMAGE
            # or (fmt_info.codec and fmt_info.codec in _HDR_CODEC)
        )
        use_alpha = config.keep_alpha and has_alpha and (
            fmt_info.container in _ALPHA_IMAGE or (fmt_info.codec and fmt_info.codec in _HDR_CODEC)
        )

        return (use_hdr, use_alpha)

    @staticmethod
    def _resolve_backend(fmt_info: FormatInfo, dtype: Any) -> str:
        """精度二次判定：(容器, prepare_source 后批次 dtype) → backend。

        png uint16 → pyav；exr float16 → pyav（half 档）；其余沿用
        ``get_format_info`` 的默认 backend（imageio）。
        """
        if fmt_info.container == "png" and dtype == np.uint16:
            return "pyav"
        if fmt_info.container == "exr" and dtype == np.float16:
            return "pyav"
        return fmt_info.backend

    @classmethod
    def get_format_info(cls, format: str) -> FormatInfo:
        """获取格式信息（任务无关）。backend 按容器定默认值（恒 imageio），
        精度路由在 write() 分流点按批次 dtype 二次完成。"""
        clean_fmt = format.lstrip('.').lower()
        if (clean_fmt not in SEQUENCE_FORMATS
                and clean_fmt not in SINGLE_FRAME_IMAGE_FORMATS):
            raise ValueError(f"Unsupported format: {format}")
        if ':' in clean_fmt:
            container, codec = clean_fmt.split(':', 1)
            return FormatInfo(container=container, codec=codec,
                              extension=f".{container}", backend="imageio")
        else:
            return FormatInfo(container=clean_fmt, codec="",
                              extension=f".{clean_fmt}", backend="imageio")

    # ===== 🔑 任务管道构建后的接口及辅助方法（所有环节原则无参数，绑定当前任务）=====
    def prepare_source(self) -> PreparedList:
        """✅ 无参数：预处理数据（任务专属缓存）"""
        # 多分支辅助方法需要 task_info 传入减少重复调用
        task_info = self._ensure_task()

        # ✅ 检查任务内缓存
        if task_info.prepared_list is not None:
            return task_info.prepared_list

        # 多分支辅助方法需要 use_hdr, use_alpha 参数，预提取分别传入
        use_hdr, use_alpha = self._cache.get_fidelity(task_info.fidelity_hash) or (False, False)

        # ✅ HDR/SDR 分支之前 优先处理 Alpha 通道；png 且显式 channels
        # 时通道归一排在 alpha 合成之前并取代其作用（D7：keep_alpha /
        # replace_white 在此情形下不再生效），否则走现有 alpha 路径。
        if (task_info.config.format.lstrip(".").lower() == "png"
                and task_info.config.channels != "auto"):
            processed_image = self._apply_png_channels(
                task_info.image, task_info.config.channels)
            # imageio/PIL 不接受 (..., 1) 末轴单通道（PIL 只认 (H, W) 灰度）；
            # uint16 保留 (..., 1) 以走 pyav 16-bit 1 通道规格表。
            if (task_info.config.channels == "grayscale"
                    and processed_image.dtype != np.uint16):
                processed_image = processed_image[..., 0]
        else:
            processed_image = self._process_alpha_channel(task_info, use_alpha)

        # 应用 HDR/SDR 处理，需传入方法内的中间数据 processed_image
        if use_hdr:
            processed_image = self._apply_hdr_processing(processed_image, task_info)
        else:
            # png 保 uint16 精度供 pyav 16-bit 路由；其余格式维持 uint8 归一。
            preserve_uint16 = task_info.config.format.lstrip(".").lower() == "png"
            processed_image = self._apply_sdr_processing(
                processed_image, preserve_uint16=preserve_uint16)

        # EXR imageio 后端仅接受 float32；float64 在此归一。float16 保留——
        # 它是 pyav half 档的路由信号，_write_pyav 内做取整后回 float32 编码。
        if (use_hdr and task_info.config.format.lstrip(".").lower() == "exr"
                and processed_image.dtype == np.float64):
            processed_image = processed_image.astype(np.float32)

        # 分批
        batches = self._split_into_batches(processed_image, task_info)
        prepared_list = PreparedList(batches)

        # ✅ 更新任务缓存
        self.task = replace(task_info, prepared_list=prepared_list)
        return prepared_list

    @staticmethod
    def _apply_png_channels(image: np.ndarray, channels: str) -> np.ndarray:
        """png 通道归一（官方 SaveImageAdvanced 同款语义，保源 dtype）。

        ``grayscale``：3/4 通道取前三通道 Rec.601 加权和
        ``0.299R+0.587G+0.114B`` 并丢弃 alpha，输出 ``(..., 1)``；
        ``RGB``：截前三通道（1 通道先扩为 3）；``RGBA``：保 alpha，
        缺失时补不透明 alpha。整数 dtype 用 ``np.rint`` 后 clip 至
        dtype 上限，浮点 clip [0, 1]。返回新数组，不改输入。
        """
        if channels not in ("grayscale", "RGB", "RGBA"):
            raise ValueError(
                f"_apply_png_channels: unsupported channels {channels!r}; "
                f"expected 'grayscale', 'RGB' or 'RGBA'"
            )
        if image.ndim < 1:
            raise ValueError(f"_apply_png_channels: expected ndim >= 1, got {image.shape}")
        # 二维视为单通道灰度图，统一按末轴通道数处理。
        work = image[..., None] if image.ndim == 2 else image
        n_channels = int(work.shape[-1])

        def _opaque_value() -> float:
            if np.issubdtype(image.dtype, np.integer):
                return float(np.iinfo(image.dtype).max)
            return 1.0

        def _append_opaque_alpha(arr: np.ndarray) -> np.ndarray:
            alpha = np.full(arr.shape[:-1] + (1,), _opaque_value(), dtype=image.dtype)
            return np.concatenate([arr, alpha], axis=-1)

        if channels == "grayscale":
            if n_channels == 1:
                result = np.array(work, copy=True)
            else:
                rgb = work[..., :3].astype(np.float64)
                gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
                if np.issubdtype(image.dtype, np.integer):
                    result = np.clip(np.rint(gray), 0, _opaque_value()).astype(image.dtype)
                else:
                    result = np.clip(gray, 0.0, 1.0).astype(image.dtype)
                result = result[..., None]
            return result
        if channels == "RGB":
            if n_channels == 1:
                return np.repeat(np.array(work, copy=True), 3, axis=-1)
            if n_channels >= 3:
                return np.array(work[..., :3], copy=True)
            # 2 通道等罕见形态：复制末通道补齐到 3（不静默丢数据）。
            padded = np.array(work, copy=True)
            while padded.shape[-1] < 3:
                padded = np.concatenate([padded, padded[..., -1:]], axis=-1)
            return padded
        # RGBA
        if n_channels == 1:
            return _append_opaque_alpha(np.repeat(np.array(work, copy=True), 3, axis=-1))
        if n_channels == 3:
            return _append_opaque_alpha(np.array(work, copy=True))
        if n_channels == 4:
            return np.array(work, copy=True)
        if n_channels > 4:
            return np.array(work[..., :4], copy=True)
        # 2 通道：补齐到 3 再补 alpha。
        padded = np.array(work, copy=True)
        while padded.shape[-1] < 3:
            padded = np.concatenate([padded, padded[..., -1:]], axis=-1)
        return _append_opaque_alpha(padded)

    def _process_alpha_channel(self, task_info: TaskInfo, use_alpha: bool) -> np.ndarray:
        """Alpha 通道处理"""
        image = task_info.image

        if not use_alpha or image.shape[-1] != 4:
            return image

        bg_value = 1.0 if task_info.config.replace_white else 0.0

        # 处理不同dtype的最大值
        if image.dtype == np.uint8:
            max_val = 255.0
        elif image.dtype == np.uint16:
            max_val = 65535.0
        elif image.dtype in (np.float16, np.float32, np.float64):
            max_val = 1.0
        else:
            raise ValueError(f"Unsupported dtype: {image.dtype}")

        alpha = image[..., 3:4].astype(np.float32)
        rgb = image[..., :3].astype(np.float32)

        # 正确合成：C = A*F + B*(1-A)
        result = bg_value + (rgb - bg_value) * alpha / max_val
        return np.clip(result, 0, max_val).astype(image.dtype)

    def _apply_hdr_processing(self, processed_image: np.ndarray, task_info: TaskInfo) -> np.ndarray:
        """应用 HDR 处理（调试版）"""
        hdr_mapping = task_info.config.hdr_mapping
        
        # ✅ 调试：记录处理前的统计信息
        logger.debug(f"HDR Processing - Input: dtype={processed_image.dtype}, min={processed_image.min():.6f}, max={processed_image.max():.6f}, mean={processed_image.mean():.6f}")
        
        if hdr_mapping == "linear":
            result = processed_image
        elif hdr_mapping == "log":
            epsilon = np.finfo(processed_image.dtype).eps * 10
            safe_image = np.clip(processed_image, epsilon, None)
            max_val = max(np.max(safe_image), 1.0)
            logger.debug(f"HDR Log - max_val={max_val:.6f}, epsilon={epsilon:.6f}")
            if max_val > epsilon:
                result = np.log1p(safe_image) / np.log1p(max_val)
            else:
                result = safe_image
        elif hdr_mapping == "gamma2.2":
            gamma = 2.2
            max_val = np.max(processed_image) if np.max(processed_image) > 1.0 else 1.0
            logger.debug(f"HDR Gamma - max_val={max_val:.6f}")
            if max_val > 1.0:
                normalized = processed_image / max_val
                result = np.power(normalized, 1/gamma)
            else:
                result = np.power(processed_image, 1/gamma)
        else:
            result = processed_image
        
        # ✅ 调试：记录处理后的统计信息
        logger.debug(f"HDR Processing - Output: dtype={result.dtype}, min={result.min():.6f}, max={result.max():.6f}, mean={result.mean():.6f}")
        return result

    def _apply_sdr_processing(self, processed_image: np.ndarray,
                              preserve_uint16: bool = False) -> np.ndarray:
        """应用 SDR 处理（Alpha 已处理）（调试版）

        ``preserve_uint16``（仅 png）：uint16 输入保 16-bit 精度透传，
        供 write() 的 pyav 路由；默认行为仍是截断到 [0, 255] 的 uint8。
        """
        logger.debug(f"SDR Processing - Input: dtype={processed_image.dtype}, min={processed_image.min():.6f}, max={processed_image.max():.6f}, mean={processed_image.mean():.6f}")

        if processed_image.dtype in (np.float32, np.float64, np.float16):
            logger.debug(f"SDR Processing - Float to Uint8")
            clamped_image = np.clip(processed_image, 0, 1)
            result = (clamped_image * 255.0).astype(np.uint8)
        elif processed_image.dtype == np.uint16 and preserve_uint16:
            logger.debug(f"SDR Processing - Uint16 preserved")
            result = np.clip(processed_image, 0, 65535).astype(np.uint16)
        else:
            logger.debug(f"SDR Processing - Uint8 to Uint8")
            result = np.clip(processed_image, 0, 255).astype(np.uint8)
        
        logger.debug(f"SDR Processing - Output: dtype={result.dtype}, min={result.min()}, max={result.max()}, mean={result.mean():.2f}")
        return result

    def _split_into_batches(self, batch_image: np.ndarray, task_info: TaskInfo) -> List[np.ndarray]:
        """分割成多个批次"""
        max_frames = task_info.config.max_frames_per_file
        total_frames = batch_image.shape[0]
        logger.info(f"Splitting into batches - max_frames={max_frames}, total_frames={total_frames}")

        # ✅ 修复：max_frames 为 None 时，表示按单张图像保存（每帧一个批次）
        if max_frames is None:
            # 每帧单独一个批次
            batches = [batch_image[i:i+1] for i in range(total_frames)]
            logger.info(f"Split into {len(batches)} individual frames (max_frames=None)")
            return batches
        elif max_frames == 0 or max_frames >= total_frames:
            return [batch_image]

        batches = []
        for start_idx in range(0, total_frames, max_frames):
            end_idx = min(start_idx + max_frames, total_frames)
            batches.append(batch_image[start_idx:end_idx])
        return batches

    def plan_path(self) -> PathPlan:
        """✅ 无参数：规划路径（环节缓存）"""
        task_info = self._ensure_task()

        # ✅ 检查环节缓存
        path_plan = self._cache.get_path_plan(task_info.path_plan_hash)
        if path_plan is not None:
            return path_plan

        # 构建 suffix_list
        suffix_list = task_info.config.suffixes.copy() if task_info.config.suffixes else []
        size = task_info.config.size
        if size:  # size 的字符串规范化应该是 config 构建过程负责的，也能简化哈希冗余
            if isinstance(size, tuple) and len(size) == 2:
                suffix_list = [f"{size[0]}x{size[1]}"] + suffix_list
            elif isinstance(size, (int, float)):
                suffix_list = [str(int(size))] + suffix_list

        # 规划路径
        path_plan = self.path_hook.plan_path(
            filename_prefix=task_info.config.filename_prefix,
            suffix=suffix_list,
            timefolder=task_info.config.timefolder,
        )

        # ✅ 更新环节缓存
        self._cache.set_path_plan(task_info.path_plan_hash, path_plan)
        return path_plan

    def reserve_paths(self) -> PathContext:
        """✅ 无参数：预占路径（任务专属缓存）"""
        task_info = self._ensure_task()

        # ✅ 检查任务内缓存
        if task_info.path_context is not None:
            return task_info.path_context

        path_plan = self._cache.get_path_plan(self.task.path_plan_hash) or self.plan_path()
        prepared_list = self.prepare_source()
        fmt_info = ImageSaver.get_format_info(task_info.config.format)

        full_paths = self.path_hook.get_full_paths(
            path_plan=path_plan,
            extension=fmt_info.extension,
            batch_size=len(prepared_list.batches),
            timestamp=False,
            counter_digits=5,
        )

        path_context = PathContext(full_paths)

        # ✅ 更新任务缓存
        self.task = replace(task_info, path_context=path_context)
        return path_context

    def get_params(self) -> Dict[str, Any]:
        """获取写入参数（环节缓存）"""
        task_info = self._ensure_task()
        # ✅ 检查环节缓存
        params = self._cache.get_params(task_info.params_hash)
        if params is not None:
            return params.copy()

        # 后续多处需要 config 及 fmt_info，集中提取
        config = task_info.config
        fmt_info = ImageSaver.get_format_info(config.format)
        # SP-1-YELLOW 黄 3（方案 b）：后端分流单一真源为 write() 按批次
        # dtype 现判（``_resolve_backend``）；params_hash 不含 dtype，故
        # get_params 不再做仅作用于局部的 backend 精度替换，params dict
        # 也不携带 backend——pyav 参数不在此计算（write 时现算）。

        if fmt_info.codec:  # 视频
            params = self._get_video_write_params(config, fmt_info)
        elif fmt_info.container in SEQUENCE_IMAGE:  # 序列
            params = self._get_sequence_write_params(config, fmt_info)
        elif fmt_info.container in IMAGE_FORMATS:  # 图像
            params = self._get_image_write_params(config, fmt_info)
        else:
            raise ValueError(f"Unsupported format: {config.format}")

        # ✅ 更新环节缓存
        self._cache.set_params(task_info.params_hash, params)
        return params.copy()

    def _get_image_write_params(self, config: SaveConfig, fmt_info: FormatInfo) -> Dict[str, Any]:
        """获取图像写入参数"""
        q = config.quality  # 已经是2位小数
        fmt = fmt_info.container.lower()
        params = {}

        if fmt in ("jpeg", "jpg", "jfif"):    #️ JPEG
            params["quality"] = int(_FORMAT_CONFIG.jpeg_min_quality + q * (_FORMAT_CONFIG.jpeg_max_quality - _FORMAT_CONFIG.jpeg_min_quality))
        elif fmt in ("j2c", "j2k", "jp2", "jpc", "jpf", "jpx"): # JPEG 2000
            params["quality"] = int(10 + q * 90)
        elif fmt == "webp":
            if q >= 0.95:
                params["lossless"] = True
                params["quality"] = 30
            else:
                params["lossless"] = False
                params["quality"] = int(q * 100)   # 无损时，quality 只影响写入速度，实际测试 0.3 最快
        elif fmt in ("png", "apng"):    #️ PNG
            params["compress_level"] = int(1 + q * 8)
        elif fmt in ("tiff", "tif"):    #️ TIFF
            if q >= 0.9:
                params["compression"] = "none"
            elif q >= 0.6:
                params["compression"] = "deflate"
            else:
                params["compression"] = "lzma"
        elif fmt == "avif":
            # quality 越高 speed 越低（libavif 语义）；Pillow 侧无范围校验，
            # 钳制到 0..10 保证合法性（公式不动，SP-0 §2）。
            params["quality"] = int(10 + q * 90)
            params["speed"] = max(0, min(10, int(10 - q * 10)))
        elif fmt == "gif":
            colors = min(256, _FORMAT_CONFIG.gif_min_colors + int(q * _FORMAT_CONFIG.gif_color_range))
            params["colors"] = colors
        elif fmt == "exr":
            # FreeImage EXR-FI 仅接受 flags:int（实测 compression/quality 均 TypeError）。
            # 恒带 EXR_FLOAT(0x1)：缺此位 float32 输入会被降存 half（头通道 type=1）。
            # quality 只映射压缩强度，全部档位无损（往返 max_err=0.0 实测）。
            # 禁用 PXR24(0x10)/B44(0x20)/LC(0x40) 等有损或通道重采样位。
            if q < 0.34:
                params["flags"] = 0x1 | 0x2   # FLOAT | NONE（头 compression=0）
            elif q < 0.67:
                params["flags"] = 0x1 | 0x4   # FLOAT | ZIP （头 compression=3）
            else:
                params["flags"] = 0x1 | 0x8   # FLOAT | PIZ （头 compression=4）

        return params

    def _get_video_write_params(self, config: SaveConfig, fmt_info: FormatInfo) -> Dict[str, Any]:
        """获取视频写入参数"""
        q = config.quality

        codec = fmt_info.codec
        min_crf, max_crf = _FORMAT_CONFIG.crf_maps.get(codec, (23, 28))
        crf = str(int(round(max_crf - q * (max_crf - min_crf))))
        preset = "slow" if q > 0.7 else "medium" if q > 0.5 else "fast"

        output_params = []
        if codec in ("av1", "hevc"):
            output_params += ["-strict", "-2"]
        if codec == "av1":
            cpu_used = str("2" if q > 0.8 else "4" if q > 0.5 else "6")
            output_params += ["-crf", crf, "-cpu-used", cpu_used, "-b:v", "0", "-row-mt", "1",
            "-aq-mode", "1" if q > 0.7 else "0"]
        elif fmt_info.codec == "hevc":
            output_params += ["-c:v", "libx265", "-crf", crf, "-preset", preset, "-tag:v", "hvc1"]
        elif fmt_info.codec == "h264":
            output_params += ["-c:v", "libx264", "-crf", crf, "-preset", preset,]
        elif codec == "vp9":
            output_params += ["-c:v", "libvpx-vp9", "-crf", crf, "-b:v", "0", "-preset", preset,]
        elif codec == "mpeg4":
            output_params += ["-c:v", "mpeg4", "-qscale:v", crf, "-mbd", "rd", "-flags", "+mv4+qpel",]

        # 像素格式
        use_hdr, use_alpha = self._cache.get_fidelity(self.task.fidelity_hash) or (False, False)
        pixel_format = "yuva420p10le" if use_hdr and use_alpha else "yuv420p10le" if use_hdr else "yuva420p" if use_alpha else "yuv420p"
        output_params += ["-pix_fmt", pixel_format, "-movflags", "+faststart"]

        return {
            "fps": float(config.fps or 24.0),   # 所有封装器的统一帧率参数
            "output_params": [str(x) for x in output_params]  # 所有编码器参数
        }

    def _get_sequence_write_params(self, config: SaveConfig, fmt_info: FormatInfo) -> Dict[str, Any]:
        """获取序列写入参数"""
        fps = config.fps or 24.0
        fmt = fmt_info.container
        params = {}
        # 非动画序列帧格式，不添加 duration 参数
        if fmt not in ("tif", "tiff", "ico", "icns"):
            params["duration"] = round(1000 / fps)  # 单位：毫秒

        # gif 和 webp 格式，默认添加 loop 参数
        if fmt in ("gif", "webp"):
            params["loop"] = 0

        image_params = self._get_image_write_params(config, fmt_info)
        # 组合 image 编码参数和 sequence 封装特有参数
        return {**params, **image_params}

    def _write_pyav(self, batch_data: np.ndarray, fmt_info: FormatInfo,
                    full_path: str) -> None:
        """PyAV 直编旁路：``CodecContext.create`` 编码取 packets 落盘。

        仅处理单帧批次（png 16-bit / exr half）。exr float32 由
        ``_resolve_backend`` 分流至 imageio，故此处非 float16 的 exr
        直接拒绝。参数按批次现算，不进 params_hash 缓存。失败直接抛
        原异常——禁止任何回退（不试 FFMPEG、不试 imageio 兜底）。
        """
        import av  # 惰性导入：模块加载不依赖 av
        from fractions import Fraction

        if len(batch_data) != 1:
            raise ValueError(
                f"pyav backend ({fmt_info.container}) requires single-frame "
                f"batches, got {len(batch_data)} frames"
            )
        single = batch_data[0]
        height, width, channels = single.shape
        if fmt_info.container == "png":
            precision = "16-bit"
        elif fmt_info.container == "exr":
            if single.dtype != np.float16:
                raise ValueError(
                    f"pyav backend (exr) requires float16 (half), got "
                    f"{single.dtype}; float32 exr routes via imageio"
                )
            precision = "half"
        else:
            raise ValueError(f"pyav backend not defined for format: {fmt_info.container}")

        spec = _PYAV_SPECS.get((fmt_info.container, precision, channels))
        if spec is None:
            raise ValueError(
                f"No pyav spec for {fmt_info.container}/{precision}/"
                f"{channels} channels"
            )

        arr = single.astype(spec["dtype"], copy=False)
        if fmt_info.container == "exr" and precision == "half":
            # float32→float16 取整再回 float32，避免 FFmpeg 截断丢精度。
            arr = arr.astype(np.float16).astype(np.float32)

        codec = av.CodecContext.create(fmt_info.container, "w")
        codec.width = width
        codec.height = height
        codec.pix_fmt = spec["stream_fmt"]
        codec.time_base = Fraction(1, 1)
        if spec.get("options"):
            codec.options = dict(spec["options"])

        frame = av.VideoFrame.from_ndarray(arr, format=spec["frame_fmt"])
        if spec["frame_fmt"] != spec["stream_fmt"]:
            frame = frame.reformat(format=spec["stream_fmt"])
        frame.pts = 0
        frame.time_base = codec.time_base

        packets = list(codec.encode(frame)) + list(codec.encode(None))
        Path(full_path).write_bytes(b"".join(bytes(p) for p in packets))

    def _quality_declaration(self, config: SaveConfig, fmt_info: FormatInfo,
                             params: Dict[str, Any],
                             first_batch: Optional[np.ndarray]) -> Tuple[bool, Dict[str, Any]]:
        """品质声明：返回 (quality_applied, effective_params)。

        ``effective_*`` 只在三个 ``_get_*_write_params`` 或 ``_write_pyav``
        规格表内出现的原生旋钮的回显；pyav 路径无可用原生旋钮（PNG 编码器
        忽略 compression、EXR zip16 固定），恒 ``quality_applied=False``。
        """
        effective: Dict[str, Any] = {"quality_tier": quality_tier(config.quality)}
        if first_batch is not None and ImageSaver._resolve_backend(
                fmt_info, first_batch.dtype) == "pyav":
            effective["backend"] = "pyav"
            # _resolve_backend 判 pyav 当且仅当 png uint16 或 exr float16，
            # 故 exr 此处恒为 half 档（float32 已分流 imageio）。
            precision = "16-bit" if fmt_info.container == "png" else "half"
            spec = _PYAV_SPECS.get((fmt_info.container, precision,
                                    first_batch.shape[-1]))
            if spec is not None:
                effective["effective_pixel_format"] = spec["stream_fmt"]
            return False, effective

        if "output_params" in params:  # 视频分支
            output_params = params["output_params"]
            for flag, key in (("-crf", "effective_crf"), ("-qscale:v", "effective_qscale"),
                              ("-preset", "effective_preset"), ("-pix_fmt", "effective_pix_fmt")):
                if flag in output_params:
                    idx = output_params.index(flag)
                    if idx + 1 < len(output_params):
                        effective[key] = output_params[idx + 1]
            return True, effective

        # 图像分支：映射到原生参数即 applied，未映射（空 params）即未应用。
        mapped = {
            "quality": "effective_quality",
            "lossless": "effective_lossless",
            "compress_level": "effective_compress_level",
            "compression": "effective_compression",
            "speed": "effective_speed",
            "colors": "effective_colors",
            "flags": "effective_flags",
        }
        for native_key, effective_key in mapped.items():
            if native_key in params:
                effective[effective_key] = params[native_key]
        return bool(effective.keys() - {"quality_tier"}), effective

    def write(self) -> SaveResult:
        """完整的写入实现（修复版）"""
        task_info = self._ensure_task()
        logger.debug(f"Task loaded: format={task_info.config.format}, shape={task_info.image.shape}")
        
        prepared_list = task_info.prepared_list or self.prepare_source()
        logger.debug(f"Prepared batches: {len(prepared_list.batches)} batches")
        
        path_context = task_info.path_context or self.reserve_paths()
        logger.debug(f"Path context: {len(path_context.full_paths)} paths, paths={path_context.full_paths}")
        
        # 获取参数
        kwargs = self._cache.get_params(task_info.params_hash) or self.get_params()
        logger.debug(f"Write params: {kwargs}")
        
        fmt_info = ImageSaver.get_format_info(task_info.config.format)
        extension = fmt_info.extension
        logger.debug(f"Format extension: {extension}")

        fps = kwargs.get("fps", 24.0)
        output_params = kwargs.get("output_params", [])
        if not output_params:# 如果是图像格式，强制指定 extension 和 metadata 参数
            kwargs["extension"] = extension
            meta = task_info.config.meta
            if meta:
                kwargs["metadata"] = meta
                logger.debug(f"Metadata: {len(str(meta))} chars")

        quality_applied, effective_params = self._quality_declaration(
            task_info.config, fmt_info, kwargs,
            prepared_list.batches[0] if prepared_list.batches else None)

        saved_paths = []
        for i, batch_data in enumerate(prepared_list.batches):
            if i >= len(path_context.full_paths):
                logger.warning(f"Batch {i} has no pre-allocated path")
                continue

            full_path = path_context.full_paths[i]
            logger.debug(f"Writing batch {i} to: {full_path}")
            logger.debug(f"Batch data: shape={batch_data.shape}, dtype={batch_data.dtype}")
            logger.debug(f"Batch data range: {batch_data.min()} to {batch_data.max()}")
            logger.debug(f"Batch data mean: {batch_data.mean()}")

            try:
                with self.path_hook.atomic_write(full_path) as temp_path:
                    if output_params:  # 视频：编码器参数
                        iio.imwrite(temp_path, batch_data, fps=fps, output_params=output_params)
                    elif ImageSaver._resolve_backend(fmt_info, batch_data.dtype) == "pyav":
                        # PyAV 直编旁路（png 16-bit / exr half）；失败直抛，
                        # 禁 FFMPEG 回退与 imageio 兜底。
                        self._write_pyav(batch_data, fmt_info, full_path)
                    else:  # 图像：imageio 分发
                        iio.imwrite(full_path, batch_data, **kwargs)
                saved_paths.append(full_path)
            except Exception as e:
                # SP-1：FFMPEG 回退废除——回退成功后仍无条件抛首因且产物不
                # 计入 saved_paths，是死回退。图像与视频路径统一记录日志后
                # 抛首因，不做任何二次尝试。
                logger.error(f"Error writing batch {i} to {full_path}: {e}")
                raise

        path_plan = self.plan_path()
        logger.debug(f"Write completed: {len(saved_paths)} files saved")
        return SaveResult(
            saved_paths=saved_paths,
            path_plan=path_plan,
            quality_applied=quality_applied,
            effective_params=effective_params,
        )

    # ===== 🔑 统一保存 =====
    def save(self, image: Union[torch.Tensor, np.ndarray], config: Dict[str, Any]) -> SaveResult:
        """✅ 保存（创建任务 + 执行）"""
        # 1. 构建任务
        task_info = self.build_task(image, config)
        # 2. 执行配置操作（源数据无关）
        # 2.1 配置操作：规划基础路径
        path_plan = self.plan_path()
        # 2.2 配置操作：获取写入参数
        write_params = self.get_params()
        # 3. 执行数据操作（源数据绑定）
        # 3.1 数据操作：预处理源数据
        prepared_list = self.prepare_source()
        # 3.2 数据操作：预占文件名路径
        path_context = self.reserve_paths()
        # 4. 实际原子写入
        save_result = self.write()
        # 5. 清理写入缓存
        self.clear_write_cache()
        return save_result  # SaveResult(saved_paths, path_plan)

    def _ensure_task(self) -> TaskInfo:
        """确保任务已构建"""
        if self.task is None:
            raise RuntimeError("No task built. Call build_task() first.")
        return self.task

    # ===== 缓存管理 =====
    @classmethod
    def clear_class_cache(cls) -> None:
        """清空类级别缓存"""
        cls._cache.clear_all()

    def clear_instance_cache(self) -> None:
        """清空实例缓存"""
        self.task = None

    def clear_write_cache(self) -> None:
        # Frozen dataclass 不能被非法修改，使用 replace 创建新实例
        if self.task is not None:
            self.task = replace(self.task, prepared_list=None, path_context=None)

# ===== 模块导出 =====
__all__ = [
    "ImageSaver", "TaskInfo", "PreparedList", "PathContext", "SaveResult",
    "FormatInfo", "FormatConfig", "SaveConfig", "CacheManager"
]

