"""IO 节点收口模块：音视频四类（NG-1）自 ``audio_nodes.py`` /
``video_nodes.py`` 原样搬入，image 三类（NG-2）自 ``image_nodes.py``
原样搬入；类名、display name、INPUT_TYPES 与 run 行为不变，仅 category
统一为 ``HJH-Tools 🎨/IO``。

公共 helper 按两源文件逐一 diff 后合并：语义等价者单份公共实现
（``_is_http_url`` / ``_hidden_input`` / ``_json_output`` 等），
``_effective_source`` / ``_combo_upload_supported`` 参数化合并；
``_format_input`` / ``_normalize_format_input`` / ``INFO_FIELDS`` 两源
实现不等价，分别以 ``_audio_*`` / ``_video_*`` 命名保留各自实现。
编码门禁仍在 ``utils.audio_saver`` / ``utils.video_saver``，路径解析在
``utils.path_resolver``、``utils.audio_loader``、``utils.video_probe``。
"""

import hashlib
import json
import os
import shutil
import sys

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

try:  # define_schema 期需枚举 input 目录，故 folder_paths 上移模块顶层
    import folder_paths
except Exception:  # noqa: BLE001 - 缺失时 Combo 入口降级为旧形态单 STRING，不影响 execute
    folder_paths = None

try:  # 生产包内相对导入
    from .utils import audio_loader, audio_saver, video_probe, video_saver
    from .utils.path_resolver import resolve_single_input, wait_file_stable
except ImportError:  # 测试以文件路径直接加载本模块时的回退
    import importlib.util as _ilu

    def _load_sibling(name, filename):
        spec = _ilu.spec_from_file_location(
            name, os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
        )
        module = _ilu.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    audio_loader = _load_sibling("_io_nodes_audio_loader", "utils/audio_loader.py")
    audio_saver = _load_sibling("_io_nodes_audio_saver", "utils/audio_saver.py")
    video_probe = _load_sibling("_io_nodes_video_probe", "utils/video_probe.py")
    video_saver = _load_sibling("_io_nodes_video_saver", "utils/video_saver.py")
    _pr = _load_sibling("_io_nodes_path_resolver", "utils/path_resolver.py")
    resolve_single_input = _pr.resolve_single_input
    wait_file_stable = _pr.wait_file_stable



try:  # 生产包内相对导入：图像 IO 三类的后端与公共工具
    from .utils.logger import logger
    from .utils.image_loader import (
        resolve_input_to_paths,
        process_input_with_batching,
        load_paths_to_tensors,
        calculate_optimal_batch_size,
        process_tensors_by_orientation,
        unify_image_list_to_batch,
        build_batch_info_json,
    )
    from .utils.image_saver import SaveConfig, ImageSaver, SaveResult, IMAGE_FORMATS
    from .utils.common_utils import OpsResize
except ImportError:  # 测试以文件路径直接加载本模块时的回退
    # utils 子模块含相对导入链，不能逐文件直载；以合成包根目录锚定
    # ``<pkg>.utils.*`` 命名空间后按包导入。宿主依赖缺席时降级为 None，
    # 模块仍可加载（图像三类仅在真实调用时才访问这些名字）。
    try:
        import importlib as _ilu2
        import types as _types

        _pkg_name = "_io_nodes_fallback_pkg"
        if _pkg_name not in sys.modules:
            _pkg = _types.ModuleType(_pkg_name)
            _pkg.__path__ = [os.path.dirname(os.path.abspath(__file__))]
            sys.modules[_pkg_name] = _pkg
        _img_loader = _ilu2.import_module(f"{_pkg_name}.utils.image_loader")
        _img_saver = _ilu2.import_module(f"{_pkg_name}.utils.image_saver")
        _common = _ilu2.import_module(f"{_pkg_name}.utils.common_utils")
        _logger_mod = _ilu2.import_module(f"{_pkg_name}.utils.logger")
        resolve_input_to_paths = _img_loader.resolve_input_to_paths
        process_input_with_batching = _img_loader.process_input_with_batching
        load_paths_to_tensors = _img_loader.load_paths_to_tensors
        calculate_optimal_batch_size = _img_loader.calculate_optimal_batch_size
        process_tensors_by_orientation = _img_loader.process_tensors_by_orientation
        unify_image_list_to_batch = _img_loader.unify_image_list_to_batch
        build_batch_info_json = _img_loader.build_batch_info_json
        SaveConfig = _img_saver.SaveConfig
        ImageSaver = _img_saver.ImageSaver
        SaveResult = _img_saver.SaveResult
        IMAGE_FORMATS = _img_saver.IMAGE_FORMATS
        OpsResize = _common.OpsResize
        logger = _logger_mod.logger
    except Exception:  # noqa: BLE001 - 宿主依赖缺席只降级，不阻断模块加载
        resolve_input_to_paths = None
        process_input_with_batching = None
        load_paths_to_tensors = None
        calculate_optimal_batch_size = None
        process_tensors_by_orientation = None
        unify_image_list_to_batch = None
        build_batch_info_json = None
        SaveConfig = None
        ImageSaver = None
        SaveResult = None
        IMAGE_FORMATS = None
        OpsResize = None
        logger = None


# 全局最大分辨率（与 image_nodes.ResizeImageListToBatch 一致）
MAX_RESOLUTION = getattr(folder_paths, "MAX_RESOLUTION", 8192) if folder_paths is not None else 8192


def _load_io():
    """优先使用真实 comfy_api IO；本机 PyAV 版本与 comfy_api 冲突导致导入失败时
    回退到最小鸭子类型桩，保证模块可独立加载测试（define_schema 形态不变）。"""
    try:
        from comfy_api.latest import IO

        return IO
    except Exception:  # noqa: BLE001 - 仅回退 IO 命名空间，节点逻辑不变
        class _Input:
            def __init__(self, name, **kwargs):
                self.name = name
                self.kwargs = kwargs

        class _Output:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs

        class _TypeNamespace:
            Input = _Input
            Output = _Output

        class _Schema:
            def __init__(self, node_id=None, display_name=None, category=None,
                         inputs=None, outputs=None, hidden=None, **kwargs):
                self.node_id = node_id
                self.display_name = display_name
                self.category = category
                self.inputs = list(inputs or [])
                self.outputs = list(outputs or [])
                self.hidden = hidden
                self.kwargs = kwargs

        class _NodeOutput:
            def __init__(self, *args, ui=None, **kwargs):
                self.args = args
                self.ui = ui
                self.kwargs = kwargs

        class _StubIO:
            Schema = _Schema
            NodeOutput = _NodeOutput
            ComfyNode = object
            String = _TypeNamespace()
            Audio = _TypeNamespace()
            Video = _TypeNamespace()
            Combo = _TypeNamespace()
            Float = _TypeNamespace()
            Boolean = _TypeNamespace()
            Hidden = _TypeNamespace()

        return _StubIO()


def _load_ui_namespace():
    """优先真实 comfy_api ``UI``（``SavedAudios`` / ``SavedResult``）。

    宿主不可用时回退最小鸭子类型载荷：``SavedResult`` 为 dict 子类、
    ``SavedAudios.as_dict()`` 返回 ``{"audio": [...]}``，与真实宿主形态
    一致供测试断言；生产环境恒走真实 UI 类。读取失败只降级命名空间，
    不让模块加载崩溃，也不经 ``AudioSaveHelper`` 重存。
    """
    try:
        from comfy_api.latest import UI

        return UI
    except Exception:  # noqa: BLE001 - 宿主缺席时仍可加载测试
        class _SavedResult(dict):
            def __init__(self, filename, subfolder, type):  # noqa: A002 - 与宿主同名参数
                super().__init__(filename=filename, subfolder=subfolder,
                                 type=getattr(type, "value", type))

            @property
            def filename(self):
                return self["filename"]

            @property
            def subfolder(self):
                return self["subfolder"]

            @property
            def type(self):
                return self["type"]

        class _SavedAudios:
            def __init__(self, results):
                self.results = results

            def as_dict(self):
                return {"audio": self.results}

        class _FallbackUI:
            SavedResult = _SavedResult
            SavedAudios = _SavedAudios

        return _FallbackUI()


def _load_video_ui_namespace():
    """优先真实 comfy_api ``ui``；宿主不可用时回退最小鸭子类型预览载荷。

    降级载荷只承载 filename/subfolder/type 三字段，与真实 ``SavedResult``
    （dict 子类）/ ``PreviewVideo`` 的 ``as_dict()`` 形态一致，供测试断言；
    生产环境恒走真实 ui 类。
    """
    try:
        from comfy_api.latest import ui

        return ui
    except Exception:  # noqa: BLE001 - 宿主缺席时仍可加载测试
        class _SavedResult(dict):
            def __init__(self, filename, subfolder, type):  # noqa: A002 - 与宿主同名参数
                super().__init__(filename=filename, subfolder=subfolder,
                                 type=getattr(type, "value", type))

            @property
            def filename(self):
                return self["filename"]

            @property
            def subfolder(self):
                return self["subfolder"]

            @property
            def type(self):
                return self["type"]

        class _PreviewVideo:
            def __init__(self, values, **kwargs):
                self.values = values

            def as_dict(self):
                return {"images": self.values, "animated": (True,)}

        class _FallbackUI:
            SavedResult = _SavedResult
            PreviewVideo = _PreviewVideo

        return _FallbackUI()


def _load_video_proxy_class():
    """优先真实 VideoFromFile；宿主 comfy_api 不可用时返回降级惰性代理类。

    降级代理只持有源路径属性，不做任何帧级处理——帧展开属下游职责。
    """
    try:
        from comfy_api.latest._input_impl.video_types import VideoFromFile

        return VideoFromFile
    except Exception:  # noqa: BLE001 - 宿主缺席时仍可加载测试
        class _LazyVideoProxy:
            def __init__(self, source_path):
                self.source_path = str(source_path)

        return _LazyVideoProxy


IO = _load_io()
UI = _load_ui_namespace()
ui = _load_video_ui_namespace()
_ComfyNodeBase = getattr(IO, "ComfyNode", object)
_VideoProxy = _load_video_proxy_class()


# info JSON 七字段闭集（顺序即输出顺序），音频加载。
AUDIO_INFO_FIELDS = (
    "source_path",
    "sample_rate",
    "channels",
    "duration_seconds",
    "waveform_shape",
    "format",
    "codec",
)


# info JSON 七字段闭集（顺序即输出顺序），视频加载，按 v4 定案不得增减。
VIDEO_INFO_FIELDS = (
    "source_path",
    "width",
    "height",
    "fps",
    "duration",
    "frame_count",
    "estimated",
)


# save_info JSON 信封闭集（顺序即输出顺序），视频保存。
# save_info JSON 信封闭集（顺序即输出顺序）。
SAVE_INFO_FIELDS = (
    "mode",
    "format_requested",
    "format_effective",
    "quality",
    "quality_applied",
    "effective_crf",
    "preset",
    "bit_depth",
    "color_space",
    "hdr_gate",
    "metadata_embedded",
    "saved_paths",
    "source_has_audio",
    "source_audio_codec",
    "pix_fmt",
    "encode_path",
    "frames_encoded",
)


def _is_http_url(value):
    return isinstance(value, str) and value.lower().startswith(("http://", "https://"))


def _effective_source(primary, secondary=""):
    """双入口收敛：``secondary`` 非空优先，否则取主输入；都为空返回 ""。"""
    if isinstance(secondary, str) and secondary.strip():
        return secondary
    if isinstance(primary, str) and primary.strip():
        return primary
    return ""


def _combo_upload_supported(upload_kind):
    """真实 comfy_api 才有 ``IO.UploadType.<upload_kind>``；桩 IO 无此属性时降级。

    ``upload_kind`` 取 ``"audio"``（HjhLoadAudio）或 ``"video"``（HjhLoadVideo）。
    """
    upload_type = getattr(IO, "UploadType", None)
    combo = getattr(IO, "Combo", None)
    return (
        upload_type is not None
        and hasattr(upload_type, upload_kind)
        and combo is not None
        and hasattr(combo, "Input")
    )


def _hidden_input(name):
    """hidden 输入构造：真实 comfy_api 用 ``IO.Hidden.input``，桩用 ``Input``。"""
    hidden = getattr(IO, "Hidden", None)
    if hidden is None:
        return None
    factory = getattr(hidden, "input", None) or getattr(hidden, "Input", None)
    return factory(name) if factory is not None else None


def _json_output(name, tooltip=None):
    """JSON 类型输出：真实宿主经 IO.Custom("JSON") 生成 io_type=="JSON"
    的 Output；桩 IO 无 Custom 时降级为 IO.String.Output（测试桩环境可用，
    真实宿主恒走 JSON 分支）。"""
    custom = getattr(IO, "Custom", None)
    if callable(custom):
        try:
            return custom("JSON").Output(name, tooltip=tooltip)
        except Exception:
            pass
    return IO.String.Output(name, tooltip=tooltip)


def _folder_type_output():
    """FolderType.output（真实 IO）；桩 IO 无 FolderType 时回退字符串 "output"。"""
    folder_type = getattr(IO, "FolderType", None)
    return folder_type.output if folder_type is not None else "output"


def _output_directory(folder_paths):
    """宿主输出目录路径（官方 nodes_audio.py 经 ``_get_directory_by_folder_type``
    同款 ``get_output_directory()``）。``get_save_image_path`` 第二参是目录
    路径字符串而非 FolderType；缺失时回退 ``FolderType.output`` / "output"。"""
    getter = getattr(folder_paths, "get_output_directory", None)
    if callable(getter):
        try:
            return getter()
        except Exception:  # noqa: BLE001 - 目录解析失败只降级，不中断保存
            pass
    folder_type = getattr(folder_paths, "FolderType", None)
    return folder_type.output if folder_type is not None else "output"


def _host_metadata_disabled():
    """宿主全局开关 ``--disable-metadata``（comfy.cli_args args 单例）。

    读取失败（含宿主缺席 / 测试桩）一律默认视为未禁用，不写死结论——
    本节点只在 META 与宿主开关同时放行时嵌入 prompt / extra_pnginfo。
    """
    try:
        from comfy.cli_args import args

        return bool(getattr(args, "disable_metadata", False))
    except Exception:  # noqa: BLE001 - 读取失败默认未禁用（不阻断保存）
        return False


def _split_saved_output_name(output_path, output_dir, fallback_subfolder):
    """按落盘 output_path 相对 output 目录拆出 (filename, subfolder)。

    output_path 不在 output_dir 之下（测试桩目录与 FolderType 回落等）
    时退回 (basename, 五元组返回的 subfolder)。
    """
    try:
        rel = os.path.relpath(output_path, output_dir)
    except Exception:  # noqa: BLE001 - 拆分失败走回落形态
        rel = ""
    if rel and not os.path.isabs(rel) and rel != ".." \
            and not rel.startswith(".." + os.sep):
        subfolder, _, filename = rel.replace("\\", "/").rpartition("/")
        if filename:
            return filename, subfolder
    return os.path.basename(str(output_path)), fallback_subfolder or ""


def _dynamiccombo_supported():
    """真实 comfy_api 才有 ``IO.DynamicCombo``（Input + Option）；桩 IO
    无此命名空间时 define_schema 降级为旧形态平铺 Combo，不得崩溃。"""
    dc = getattr(IO, "DynamicCombo", None)
    return dc is not None and hasattr(dc, "Input") and hasattr(dc, "Option")


def _input_audio_options():
    """schema 期枚举 input 目录的音频/视频文件名（官方 nodes_audio.py:402-411 同款）。

    返回 sorted 列表；folder_paths 不可用或枚举抛异常（如权限）时返回 None，
    由 define_schema 降级——不让 define_schema 因目录枚举崩溃，也不在此
    静默把错误带到 execute 阶段（降级形制见 define_schema 注释）。
    """
    if folder_paths is None:
        return None
    try:
        input_dir = folder_paths.get_input_directory()
        os.makedirs(input_dir, exist_ok=True)
        files = folder_paths.filter_files_content_types(
            os.listdir(input_dir), ["audio", "video"])
    except Exception:  # noqa: BLE001 - schema 期目录枚举失败只降级，不抛
        return None
    return sorted(files)


def _probe_format_codec(local_path):
    """只读容器头：返回 (container.format.name, 音频流 codec 名)。

    任何异常都回退 (None, None)，不影响解码主流程。
    """
    try:
        import av

        container = av.open(local_path)
        try:
            fmt = container.format.name if container.format else None
            codec = None
            if container.streams.audio:
                codec = container.streams.audio[0].codec_context.name
            return fmt, codec
        finally:
            container.close()
    except Exception:  # noqa: BLE001 - 探测为辅助信息，失败不阻断加载
        return None, None


class HjhLoadAudio(_ComfyNodeBase):
    @classmethod
    def define_schema(cls):
        options = _input_audio_options()
        if options is not None and _combo_upload_supported("audio"):
            # 双入口：Combo 选择器（官方同名 "audio"，upload=audio）为主，
            # STRING "audio_path" 为次（路径优先，HTTP(S) 只走此入口）。
            # 次输入 optional=True：只传 Combo 的旧 prompt 校验放行，
            # execute 期由签名默认值 "" 兜底。
            inputs = [
                IO.Combo.Input("audio", upload=IO.UploadType.audio, options=options),
                IO.String.Input("audio_path", default="", optional=True),
                # T7 时间窗：0.0 = 从头 / 到文件末尾；仅双入口分支，
                # 降级分支（桩 IO）不加 Float 输入。
                IO.Float.Input("seek_seconds", default=0.0, min=0.0, optional=True),
                IO.Float.Input("duration", default=0.0, min=0.0, optional=True),
            ]
        else:
            # 降级：桩 IO 无 UploadType，或 folder_paths 不可用 / schema 期
            # 目录枚举失败时退回旧形态单 String("audio")，保证加载与执行不崩。
            inputs = [IO.String.Input("audio")]
        return IO.Schema(
            node_id="HjhLoadAudio",
            display_name="Load Audio",
            category="HJH-Tools 🎨/IO",
            inputs=inputs,
            outputs=[IO.Audio.Output(), IO.String.Output("info")],
        )

    @classmethod
    def execute(cls, audio=None, audio_path="", seek_seconds=0.0, duration=0.0):
        source = _effective_source(audio, audio_path)
        try:
            resolved = resolve_single_input(
                source, extensions=tuple(sorted(audio_loader.audio_input_extensions()))
            )
            # 负值由 loader 抛 ValueError，此处 except 包为 RuntimeError；
            # info.duration_seconds 由截断后 waveform 形状自动反映。
            result = audio_loader.load_audio(
                resolved, start_seconds=seek_seconds, duration_seconds=duration)
            waveform = result["waveform"]
            sample_rate = int(result["sample_rate"])
            if _is_http_url(resolved):
                # HTTP 不重下探针：format/codec 保持 None。
                fmt, codec = None, None
            else:
                fmt, codec = _probe_format_codec(resolved)
            info = {
                "source_path": resolved,
                "sample_rate": sample_rate,
                "channels": int(waveform.shape[1]),
                "duration_seconds": waveform.shape[2] / sample_rate,
                "waveform_shape": [int(dim) for dim in waveform.shape],
                "format": fmt,
                "codec": codec,
            }
        except Exception as exc:  # noqa: BLE001 - 转为可读错误，避免未捕获异常
            raise RuntimeError(f"failed to load audio {source!r}: {exc}") from exc
        return IO.NodeOutput(
            {"waveform": waveform, "sample_rate": sample_rate},
            json.dumps(info, ensure_ascii=False),
        )

    @classmethod
    def fingerprint_inputs(cls, audio=None, audio_path="", **kwargs):
        """缓存键：本地文件内容 sha256 hex（官方 nodes_audio.py:424-429 同款）。

        audio_path 优先于 audio（与 execute 同序）；HTTP(S) / 解析失败 /
        文件不存在返回 float("nan")（不缓存），绝不抛异常；文件只读一次。
        T7 窗口参数不入指纹：宿主 CacheKeySetInputSignature 除指纹外还
        逐项拼入全部字面输入值（comfy_execution/caching.py
        get_immediate_node_signature），seek_seconds/duration 变化必改
        缓存签名，故签名保持不变（结论 b，核实证据见回流件）。
        """
        source = _effective_source(audio, audio_path)
        if not source or _is_http_url(source):
            return float("nan")
        try:
            resolved = resolve_single_input(
                source, extensions=tuple(sorted(audio_loader.audio_input_extensions()))
            )
        except Exception:  # noqa: BLE001 - 指纹失败即不缓存，不阻断执行图
            return float("nan")
        if _is_http_url(resolved) or not os.path.isfile(resolved):
            return float("nan")
        try:
            digest = hashlib.sha256()
            with open(resolved, "rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest()
        except Exception:  # noqa: BLE001 - 读取失败即不缓存
            return float("nan")

    @classmethod
    def validate_inputs(cls, audio=None, audio_path="",
                        seek_seconds=0.0, duration=0.0):
        """预检：窗口非负 / 空串 / 解析失败 / 文件不存在 / 无音频流。"""
        try:
            if seek_seconds < 0:
                return "seek_seconds must be >= 0"
            if duration < 0:
                return "duration must be >= 0"
            source = _effective_source(audio, audio_path)
            if not source:
                return "audio input is empty"
            resolved = resolve_single_input(
                source, extensions=tuple(sorted(audio_loader.audio_input_extensions()))
            )
            if _is_http_url(resolved):
                return True  # URL 可达性在执行期由 fetch_to_temp 判定
            if not os.path.isfile(resolved):
                return f"Invalid audio file: {resolved}"
            import av

            container = av.open(resolved)
            try:
                if not container.streams.audio:
                    return f"no audio stream found in {resolved} (无音频流)"
            finally:
                container.close()
            return True
        except Exception as exc:  # noqa: BLE001 - 预检绝不抛未捕获异常
            return f"invalid audio input: {exc}"


def _format_options():
    """format COMBO 选项：fidelity ∪ specified（含 legacy）∩ 编码器快照可用集。

    define_schema 无输入上下文，legacy 是否开启在 execute 期由
    include_legacy_formats 硬校验（关时请求 legacy 报错，不静默放行）。
    """
    try:
        seen = []
        for mode, legacy in (("fidelity", False), ("specified", True)):
            for fmt in audio_saver.available_formats(mode, legacy):
                if fmt not in seen:
                    seen.append(fmt)
        return tuple(seen) or audio_saver.FIDELITY_FORMATS
    except Exception:  # noqa: BLE001 - schema 定义期探测失败回退静态白名单
        return audio_saver.FIDELITY_FORMATS + tuple(
            dict.fromkeys(audio_saver.audio_codecs.TIER1_FORMATS
                          + audio_saver.audio_codecs.LEGACY_FORMATS)
        )


# mp3 / opus 质量档 -> 顶层 Float ``quality`` 的映射（T6 DynamicCombo 子输入）。
# 档位优先于顶层 quality；映射值经既有 QUALITY_BIT_RATE_ANCHORS 落到实际码率，
# info 以 saver 回报的 ``effective_bit_rate`` 为准，不宣称档位即实际码率。
_MP3_QUALITY_TIERS = {"V0": 0.9, "128k": 0.5, "320k": 1.0}
_OPUS_QUALITY_TIERS = {
    "64k": 0.5, "96k": 0.625, "128k": 0.75, "192k": 0.875, "320k": 1.0,
}

# 带质量档子输入的设计格式 -> (子输入 options, 子输入 default, 档位映射表)。
# 与官方 nodes_audio.py:306-318 同款档位集与默认值。
_QUALITY_TIER_FORMATS = {
    "mp3:mp3": (["V0", "128k", "320k"], "V0", _MP3_QUALITY_TIERS),
    "ogg:opus": (
        ["64k", "96k", "128k", "192k", "320k"], "128k", _OPUS_QUALITY_TIERS),
}


def _audio_format_input():
    """``format`` 输入构造：DynamicCombo 时 fidelity 组（FIDELITY_FORMATS
    白名单序）空子输入、specified 组（Tier1 ∪ legacy，可用性过滤口径同
    ``_format_options()``）中 mp3/opus 内嵌质量档子输入；无 DynamicCombo
    时降级旧形态平铺 Combo，选项与默认值与改造前一致。"""
    if not _dynamiccombo_supported():
        return IO.Combo.Input(
            "format", options=list(_format_options()),
            default=audio_saver.DEFAULT_FORMAT)
    options = []
    seen = set()
    for mode, legacy in (("fidelity", False), ("specified", True)):
        for fmt in audio_saver.available_formats(mode, legacy):
            if fmt in seen:
                continue
            seen.add(fmt)
            tier = _QUALITY_TIER_FORMATS.get(fmt)
            sub_inputs = (
                [IO.Combo.Input("quality", options=list(tier[0]),
                                default=tier[1])]
                if tier else []
            )
            options.append(IO.DynamicCombo.Option(fmt, sub_inputs))
    if not options:
        # 编码器探测全不可用时回退静态白名单，保证 schema 可建。
        options = [IO.DynamicCombo.Option(fmt, [])
                   for fmt in audio_saver.FIDELITY_FORMATS]
    # 默认对齐：前端取首 Option 为 GUI 默认，将唯一同时在 fidelity 与
    # Tier1 白名单内的 flac:flac 提升为首项；其余选项保持构造顺序，
    # 集合与去重语义不变。
    for _idx, _opt in enumerate(options):
        if _opt.key == "flac:flac":
            if _idx:
                options.insert(0, options.pop(_idx))
            break
    return IO.DynamicCombo.Input("format", options=options)


def _audio_normalize_format_input(format_value):
    """dict / str 双形态收敛为 ``(设计格式串, quality 覆盖值或 None)``。

    DynamicCombo 提交形制 ``{"format": <Option 名>, "quality": <档位>}``：
    先抽出 ``"format"`` 字符串再走既有 ``resolve_format`` 调用语义；
    ``"quality"`` 档位仅对 mp3/opus 合法并映射为 Float quality，未知档位
    或非档位格式携带档位硬报错（禁静默回落顶层 quality）。str 形为既有
    直调 / 旧工作流，原样返回且无覆盖值。
    """
    if isinstance(format_value, dict):
        requested = format_value.get("format")
        if not isinstance(requested, str) or not requested:
            raise ValueError(
                f"invalid dynamic-combo format payload {format_value!r}: "
                f"missing non-empty 'format' key")
        tier = format_value.get("quality")
        if tier is None:
            return requested, None
        spec = _QUALITY_TIER_FORMATS.get(requested)
        if spec is None or tier not in spec[2]:
            raise ValueError(
                f"quality tier {tier!r} is not valid for format "
                f"{requested!r}; tiered formats: {sorted(_QUALITY_TIER_FORMATS)}")
        return requested, float(spec[2][tier])
    return str(format_value), None


def _folder_paths_module():
    """执行期解析 ``folder_paths``：顶层导入已绑定一次，执行期经
    ``sys.modules`` 重取以兼容宿主重载与测试桩注入；两者皆缺失时现导一次。"""
    module = sys.modules.get("folder_paths") or globals().get("folder_paths")
    if module is not None:
        return module
    import folder_paths as imported

    globals()["folder_paths"] = imported
    return imported


def _build_save_audio_ui(output_path, output_dir, fallback_subfolder):
    """落盘后手构保存 ui 载荷 ``SavedAudios([SavedResult(..., FolderType.output)])``。

    自有编码已完成落盘，本函数不经 ``AudioSaveHelper`` 重存——helper 只
    支持 flac/mp3/opus 且自行从 waveform 重编码，会破坏 fidelity 分层与
    「产物仅一份」。构造异常返回 None 由调用方降级为无 ui 的 NodeOutput，
    产物已落盘不受影响。
    """
    try:
        filename, subfolder = _split_saved_output_name(
            output_path, output_dir, fallback_subfolder)
        result = UI.SavedResult(filename, subfolder, _folder_type_output())
        return UI.SavedAudios([result])
    except Exception:  # noqa: BLE001 - ui 载荷为辅助面，失败只降级
        return None


class HjhSaveAudio(_ComfyNodeBase):
    """单文件音频保存节点（AV-3 + T4 超集补齐）：AUDIO -> 文件 + save_info JSON。

    编码纪律全部在 ``utils/audio_saver``；本类只做格式门禁、输出路径解析
    与 info 信封组装。首维恒 1，不重采样、不降声道。T4 补齐：
    ``is_output_node`` 声明、落盘后手构 ``SavedAudios`` ui 载荷、五元组
    路径（dimensions 取 (0, 0)，音频无宽高）、metadata 双门控
    （META 且宿主未禁用）。T6：``format`` 改 DynamicCombo（mp3/opus 内嵌
    质量档子输入，档位优先于顶层 ``quality``），execute 兼容 dict / str
    双形态，保真分层与 resolve_format 调用语义不动。
    """

    @classmethod
    def define_schema(cls):
        hidden = [h for h in (_hidden_input("prompt"), _hidden_input("extra_pnginfo"))
                  if h is not None]
        return IO.Schema(
            node_id="HjhSaveAudio",
            display_name="Save Audio",
            category="HJH-Tools 🎨/IO",
            is_output_node=True,
            inputs=[
                IO.Audio.Input("audio"),
                IO.Combo.Input("mode", options=["fidelity", "specified"],
                               default="specified"),
                _audio_format_input(),
                IO.Float.Input("quality", default=1.0, min=0.0, max=1.0),
                IO.Boolean.Input("META", default=True),
                IO.String.Input("filename_prefix", default="audio/ComfyUI"),
                IO.Boolean.Input("suffix_quality", default=False),
                IO.Boolean.Input("include_legacy_formats", default=False),
            ],
            outputs=[IO.Audio.Output("audio"), IO.String.Output("save_info"),
                     _json_output("save_info_json",
                                  tooltip="落盘结果 JSON（可直连 ReturnPost 回调节点）")],
            hidden=hidden,
        )

    @classmethod
    def execute(cls, audio, mode="specified", format=audio_saver.DEFAULT_FORMAT,
                quality=1.0, META=True, filename_prefix="audio/ComfyUI",
                suffix_quality=False, include_legacy_formats=False,
                prompt=None, extra_pnginfo=None):
        try:
            # dict（DynamicCombo 提交）先抽 "format" 串再走既有门禁；
            # 档位命中时覆盖顶层 quality，否则沿用顶层 quality 现有逻辑。
            requested_format, quality_override = _audio_normalize_format_input(format)
            effective_quality = (
                quality_override if quality_override is not None
                else float(quality))
            resolved_format = audio_saver.resolve_format(
                mode, requested_format,
                include_legacy_formats=include_legacy_formats
            )
            waveform = audio["waveform"]
            sample_rate = int(audio["sample_rate"])
            channels = int(waveform.shape[1])
            total = int(waveform.shape[2])

            fp = _folder_paths_module()
            output_dir = _output_directory(fp)
            # 五元组全量：第二参为 output 目录路径，dimensions 音频取
            # (0, 0)（音频无宽高，仅供 %width% / %height% token 展开）；
            # 第五返回值 normalized_prefix 不另用——filename 已是其 basename。
            (full_folder, filename, counter, subfolder,
             _normalized_prefix) = fp.get_save_image_path(
                filename_prefix, output_dir, 0, 0)
            base = filename.replace("%batch_num%", "0")
            if suffix_quality:
                base = f"{base}_q{int(round(effective_quality * 100))}"
            ext = resolved_format.partition(":")[0]
            output_path = os.path.join(
                full_folder, f"{base}_{counter:05}.{ext}")

            # 双门控：META 布尔与宿主 --disable-metadata 取「且」；任一关闭
            # metadata 恒空，saver 据此回报 metadata_embedded=False。
            metadata = {}
            if META and not _host_metadata_disabled():
                if prompt is not None:
                    metadata["prompt"] = prompt
                if extra_pnginfo:
                    for key, value in extra_pnginfo.items():
                        metadata[key] = value if isinstance(value, str) else json.dumps(value)

            result = audio_saver.save_audio(
                audio, output_path, resolved_format,
                quality=effective_quality, metadata=metadata, mode=mode,
                include_legacy_formats=include_legacy_formats,
            )
            info = {
                "mode": mode,
                "format_requested": requested_format,
                "format_effective": result["format_effective"],
                "sample_rate": sample_rate,
                "channels": channels,
                "duration_seconds": total / sample_rate,
                "quality": effective_quality,
                "quality_applied": result["quality_applied"],
                "effective_bit_rate": result["effective_bit_rate"],
                "effective_compression_level": result["effective_compression_level"],
                "metadata_embedded": result["metadata_embedded"],
                "saved_paths": [output_path],
            }
        except Exception as exc:  # noqa: BLE001 - 转为可读错误，避免未捕获异常
            raise RuntimeError(f"failed to save audio {format!r}: {exc}") from exc
        # 落盘成功后手构 ui 载荷（不经宿主 helper 重存）；构造失败降级
        # 无 ui，产物已落盘不受影响。save_info JSON 输出顺序不变。
        try:
            payload = _build_save_audio_ui(output_path, output_dir, subfolder)
        except Exception:  # noqa: BLE001 - ui 为辅助载荷，任何异常只降级
            payload = None
        if payload is not None:
            return IO.NodeOutput(
                audio, json.dumps(info, ensure_ascii=False),
                json.dumps(info, ensure_ascii=False), ui=payload)
        return IO.NodeOutput(audio, json.dumps(info, ensure_ascii=False),
                             json.dumps(info, ensure_ascii=False))


def _input_video_options():
    """schema 期枚举 input 目录的视频文件名（官方 nodes_video.py:344-355 同款）。

    只收普通文件并经 ``filter_files_content_types(..., ["video"])`` 过滤，
    返回 sorted 列表；folder_paths 不可用或枚举抛异常时返回 None，
    由 define_schema 降级——不让 define_schema 因目录枚举崩溃。
    """
    if folder_paths is None:
        return None
    try:
        input_dir = folder_paths.get_input_directory()
        files = [f for f in os.listdir(input_dir)
                 if os.path.isfile(os.path.join(input_dir, f))]
        files = folder_paths.filter_files_content_types(files, ["video"])
    except Exception:  # noqa: BLE001 - schema 期目录枚举失败只降级，不抛
        return None
    return sorted(files)


def _resolve_video(source):
    """单条目解析 + HTTP 拒绝 + 扩展名过滤；失败抛 ValueError 原样上抛。"""
    if isinstance(source, str) and _is_http_url(source.strip()):
        raise ValueError(
            f"HTTP(S) input is not supported by HjhLoadVideo in v1: "
            f"{source!r}; download the file to local disk first"
        )
    return resolve_single_input(
        source, extensions=tuple(sorted(video_probe.video_source_extensions()))
    )


def _folder_type_input():
    """FolderType.input（真实 IO）；桩 IO 无 FolderType 时回退字符串 "input"。"""
    folder_type = getattr(IO, "FolderType", None)
    return folder_type.input if folder_type is not None else "input"


def _split_preview_name(resolved):
    """按官方 ``preview_input_video`` 拆出 (filename, subfolder)。

    优先 ``folder_paths.annotated_filepath``；不可用时以实际路径
    （绝对路径 / UNC 亦然）按最后一个 ``/`` 拆分，FolderType 仍用 input。
    """
    name = resolved
    annotated = getattr(folder_paths, "annotated_filepath", None) if folder_paths else None
    if callable(annotated):
        try:
            name, _base_dir = annotated(resolved)
        except Exception:  # noqa: BLE001 - 拆分失败退回实际路径拆分，ui 为辅助载荷
            name = resolved
    subfolder, _, filename = str(name).replace("\\", "/").rpartition("/")
    return filename, subfolder


def _build_preview_ui(resolved):
    """构造 ui 预览载荷；HTTP / 任何构造异常返回 None（降级无 ui，不中断主流程）。"""
    if _is_http_url(resolved):
        return None
    try:
        filename, subfolder = _split_preview_name(resolved)
        result = ui.SavedResult(filename, subfolder, _folder_type_input())
        return ui.PreviewVideo([result])
    except Exception:  # noqa: BLE001 - ui 载荷为辅助面，失败只降级
        return None


class HjhLoadVideo(_ComfyNodeBase):
    @classmethod
    def define_schema(cls):
        options = _input_video_options()
        if options is not None and _combo_upload_supported("video"):
            # 双入口：Combo 选择器（官方同名 "file"，upload=video）为主，
            # STRING "video_path" 为次（路径优先，仅本地路径；HTTP 仍拒）。
            # 次输入 optional=True：只传 Combo 的旧 prompt 校验放行，
            # execute 期由签名默认值 "" 兜底。
            inputs = [
                IO.Combo.Input("file", options=options, upload=IO.UploadType.video),
                IO.String.Input("video_path", default="", optional=True),
            ]
        else:
            # 降级：桩 IO 无 UploadType，或 folder_paths 不可用 / schema 期
            # 目录枚举失败时退回旧形态单 String("video")，保证加载与执行不崩。
            inputs = [IO.String.Input("video")]
        return IO.Schema(
            node_id="HjhLoadVideo",
            display_name="Load Video",
            category="HJH-Tools 🎨/IO",
            has_intermediate_output=True,
            inputs=inputs,
            outputs=[IO.Video.Output(), IO.String.Output("info")],
        )

    @classmethod
    def execute(cls, file=None, video_path=""):
        source = _effective_source(file, video_path)
        try:
            resolved = _resolve_video(source)
            if _is_http_url(resolved):
                raise ValueError(
                    f"HTTP(S) input is not supported by HjhLoadVideo in "
                    f"v1: {source!r}; download the file to local disk first"
                )
            if not wait_file_stable(resolved):
                raise RuntimeError(f"video file is not readable/stable: {resolved}")
            probe = video_probe.probe_video(resolved)
            fps = probe["frame_rate"]
            duration = probe["duration_seconds"]
            frame_count = (
                int(round(fps * duration))
                if fps is not None and duration is not None else None
            )
            info = {
                "source_path": resolved,
                "width": probe["width"],
                "height": probe["height"],
                "fps": fps,
                "duration": duration,
                "frame_count": frame_count,
                "estimated": fps is None or duration is None,
            }
        except Exception as exc:  # noqa: BLE001 - 转为可读错误，避免未捕获异常
            raise RuntimeError(f"failed to load video {source!r}: {exc}") from exc
        # ui 预览仅对本地文件构造：HTTP 已在上方拒绝，恒不触发；
        # 构造失败降级返回无 ui 的 NodeOutput，不中断主流程。
        try:
            preview = _build_preview_ui(resolved)
        except Exception:  # noqa: BLE001 - ui 为辅助载荷，任何异常只降级
            preview = None
        if preview is not None:
            return IO.NodeOutput(
                _VideoProxy(resolved), json.dumps(info, ensure_ascii=False), ui=preview)
        return IO.NodeOutput(_VideoProxy(resolved), json.dumps(info, ensure_ascii=False))

    @classmethod
    def fingerprint_inputs(cls, file=None, video_path="", **kwargs):
        """缓存键：解析后的本地文件 mtime float（官方 nodes_video.py:369-374 同款）。

        video_path 优先于 file（与 execute 同序）；解析失败 / 文件不存在 /
        空串 / HTTP 返回 float("nan")（不缓存），绝不抛异常。
        """
        source = _effective_source(file, video_path)
        if not source or _is_http_url(source):
            return float("nan")
        try:
            resolved = resolve_single_input(
                source, extensions=tuple(sorted(video_probe.video_source_extensions()))
            )
        except Exception:  # noqa: BLE001 - 指纹失败即不缓存，不阻断执行图
            return float("nan")
        if _is_http_url(resolved) or not os.path.isfile(resolved):
            return float("nan")
        try:
            return float(os.path.getmtime(resolved))
        except Exception:  # noqa: BLE001 - stat 失败即不缓存
            return float("nan")

    @classmethod
    def validate_inputs(cls, file=None, video_path=""):
        """预检：空串 / HTTP(S) / 解析失败 / 文件不存在 / 无视频流均返回错误串。"""
        try:
            source = _effective_source(file, video_path)
            if not source:
                return "video input is empty"
            if _is_http_url(source.strip()):
                return (
                    "HTTP(S) input is not supported by HjhLoadVideo in v1; "
                    "download the file to local disk first"
                )
            resolved = resolve_single_input(
                source,
                extensions=tuple(sorted(video_probe.video_source_extensions())),
            )
            if _is_http_url(resolved):
                return (
                    "HTTP(S) input is not supported by HjhLoadVideo in v1; "
                    "download the file to local disk first"
                )
            if not os.path.isfile(resolved):
                return f"Invalid video file: {resolved}"
            video_probe.probe_video(resolved)  # 打不开 / 无视频流抛 ValueError
            return True
        except Exception as exc:  # noqa: BLE001 - 预检绝不抛未捕获异常
            return f"invalid video input: {exc}"


def _video_dimensions(video):
    """输入代理宽高：``get_dimensions()`` 可用取之，缺失 / 抛错回落 (0, 0)。

    宽高仅供 ``get_save_image_path`` 展开 ``%width%`` / ``%height%`` token；
    取不到时传 0 与旧行为一致，不阻断保存主流程。
    """
    getter = getattr(video, "get_dimensions", None)
    if callable(getter):
        try:
            width, height = getter()
            return int(width), int(height)
        except Exception:  # noqa: BLE001 - 尺寸不可得只影响 token 展开
            pass
    return 0, 0


def _build_save_preview_ui(output_path, output_dir, fallback_subfolder):
    """落盘后手构保存预览载荷 PreviewVideo(FolderType.output)。

    自有编码已完成落盘，本函数不经任何宿主 helper 重存；构造异常
    返回 None 由调用方降级为无 ui 的 NodeOutput，产物已落盘不受影响。
    """
    try:
        filename, subfolder = _split_saved_output_name(
            output_path, output_dir, fallback_subfolder)
        result = ui.SavedResult(filename, subfolder, _folder_type_output())
        return ui.PreviewVideo([result])
    except Exception:  # noqa: BLE001 - ui 载荷为辅助面，失败只降级
        return None


# 容器选项（T6 DynamicCombo，官方 v0.50.0 nodes_video.py:153-157 同款）：
# auto/mp4/mkv/webm/mov 各带 codec 子输入；webm 仅 auto/av1，mov 仅 prores。
_CONTAINER_CODEC_OPTIONS = {
    "auto": ["auto", "h264", "av1", "prores"],
    "mp4": ["auto", "h264", "av1"],
    "mkv": ["auto", "h264", "av1", "prores"],
    "webm": ["auto", "av1"],
    "mov": ["prores"],
}

# codec="auto" 按容器默认编解码器合成（mp4/mkv->h264，webm->av1，
# mov->prores）；容器 "auto" 时 av1->webm、prores->mov、其余->mp4
# （官方同款规则）。
_AUTO_CODEC_BY_CONTAINER = {"mp4": "h264", "mkv": "h264", "webm": "av1",
                            "mov": "prores"}


def _video_format_input():
    """``format`` 输入构造：DynamicCombo 时容器选项各带 codec 子输入，
    本仓扩展无损矩阵以平铺字符串保留（子输入为空，仅 fidelity 合法，
    门禁见 validate_inputs / video_saver）；无 DynamicCombo 时降级旧形态
    平铺 Combo，选项与默认值与改造前一致。"""
    if not _dynamiccombo_supported():
        return IO.Combo.Input(
            "format",
            options=list(video_saver.FORMAT_MATRIX)
            + list(video_saver.LOSSLESS_FORMAT_MATRIX),
            default=video_saver.DEFAULT_FORMAT)
    options = [
        IO.DynamicCombo.Option(
            container,
            [IO.Combo.Input(
                "codec", options=list(codecs),
                default="prores" if container == "mov" else "auto")],
        )
        for container, codecs in _CONTAINER_CODEC_OPTIONS.items()
    ]
    options += [
        IO.DynamicCombo.Option(fmt, [])
        for fmt in video_saver.LOSSLESS_FORMAT_MATRIX
    ]
    return IO.DynamicCombo.Input("format", options=options)


def _video_normalize_format_input(format_value):
    """dict / str 双形态收敛为设计格式串 ``container:video:audio``。

    dict（DynamicCombo 提交 ``{"format": ..., "codec": ...}``）：
    ``"format"`` 含 ``":"`` 时已是完整设计格式串（无损矩阵平铺选项），
    原样返回；裸容器名时按 ``"codec"`` 子输入合成——``codec="auto"``
    用容器默认编解码器，容器 ``"auto"`` 时 av1->webm、prores->mov、
    其余->mp4，音轨随容器由 ``video_saver.AUDIO_BY_CONTAINER`` 固定。
    str 为既有直调 / 旧工作流，原样返回。未知容器 / 未知 codec /
    非法配对 / 非法类型硬报错，不静默映射。
    """
    if isinstance(format_value, dict):
        container = format_value.get("format")
        if not isinstance(container, str) or not container:
            raise ValueError(
                f"invalid dynamic-combo format payload {format_value!r}: "
                f"missing non-empty 'format' key")
        if ":" in container:
            return container
        codec = format_value.get("codec") or "auto"
        if container == "auto":
            container = {"av1": "webm", "prores": "mov"}.get(codec, "mp4")
        if container not in _AUTO_CODEC_BY_CONTAINER:
            raise ValueError(
                f"unknown container {container!r} in dynamic-combo format "
                f"{format_value!r}; containers: "
                f"{sorted(_CONTAINER_CODEC_OPTIONS)}")
        if codec == "auto":
            codec = _AUTO_CODEC_BY_CONTAINER[container]
        if codec not in video_saver.VIDEO_CODECS:
            raise ValueError(
                f"unsupported codec {codec!r} in dynamic-combo format "
                f"{format_value!r}; delegate codecs: "
                f"{list(video_saver.VIDEO_CODECS)}")
        if codec not in video_saver._CODECS_BY_CONTAINER[container]:
            raise ValueError(
                f"unsupported codec {codec!r} for container {container!r} "
                f"in dynamic-combo format {format_value!r}; container "
                f"{container!r} allows codecs: "
                f"{list(video_saver._CODECS_BY_CONTAINER[container])}")
        return f"{container}:{codec}:{video_saver.AUDIO_BY_CONTAINER[container]}"
    if isinstance(format_value, str):
        return format_value
    raise ValueError(
        f"invalid format payload {format_value!r}: expected str or "
        f"dynamic-combo dict")


class HjhSaveVideo(_ComfyNodeBase):
    """单文件视频保存节点（AV-5 薄适配 + AV-H 无损编码循环）。

    门禁与映射全部在 ``utils/video_saver``；本类只做 schema、输出路径解析
    与 info 信封组装。fidelity 委托格式为 reuse-only 直通，specified 委托
    上游 ``save_to`` 转码；无损格式（ffv1/rawvideo）仅 fidelity 合法，走
    tensor-backed 输入的逐帧编码循环。T3 超集补齐：``is_output_node``
    声明、落盘后手构 PreviewVideo ui 载荷、五元组路径 + dimensions、
    metadata 双门控（META 且宿主未禁用）。T6：``format`` 改 DynamicCombo
    （容器选项带 codec 子输入、无损矩阵平铺保留），execute / validate_inputs
    兼容 dict / str 双形态，门禁与落盘路径不动。
    """

    @classmethod
    def define_schema(cls):
        hidden = [h for h in (_hidden_input("prompt"), _hidden_input("extra_pnginfo"))
                  if h is not None]
        return IO.Schema(
            node_id="HjhSaveVideo",
            display_name="Save Video",
            category="HJH-Tools 🎨/IO",
            is_output_node=True,
            inputs=[
                IO.Video.Input("video"),
                IO.Combo.Input("mode", options=["fidelity", "specified"],
                               default="specified"),
                _video_format_input(),
                IO.Float.Input("quality", default=1.0, min=0.0, max=1.0),
                IO.Boolean.Input("META", default=True),
                IO.String.Input("filename_prefix", default="video/ComfyUI"),
                IO.Boolean.Input("suffix_quality", default=False),
                IO.Combo.Input("bit_depth", options=["auto", 8, 10], default="auto"),
                IO.Combo.Input("color_space",
                               options=["auto", "sRGB", "HDR", "HDR PQ"],
                               default="auto"),
                IO.Combo.Input("preset",
                               options=["auto", "veryfast", "fast", "medium", "slow"],
                               default="auto"),
            ],
            outputs=[IO.Video.Output("video"), IO.String.Output("save_info"),
                     _json_output("save_info_json",
                                  tooltip="落盘结果 JSON（可直连 ReturnPost 回调节点）")],
            hidden=hidden,
        )

    @classmethod
    def execute(cls, video, mode="specified", format=video_saver.DEFAULT_FORMAT,
                quality=1.0, META=True, filename_prefix="video/ComfyUI",
                suffix_quality=False, bit_depth="auto", color_space="auto",
                preset="auto", prompt=None, extra_pnginfo=None):
        try:
            # dict（DynamicCombo 提交）先合成设计格式串再走既有门禁与
            # 落盘路径；str 形态行为零变化。
            format_string = _video_normalize_format_input(format)
            import folder_paths

            output_dir = _output_directory(folder_paths)
            width, height = _video_dimensions(video)
            # 五元组全量：dimensions 供 %width% / %height% 展开；第五返回值
            # normalized_prefix 不另用——filename 已是其 basename，%batch_num%
            # 替换逻辑保持在 filename 上不变。
            (full_folder, filename, counter, subfolder,
             _normalized_prefix) = folder_paths.get_save_image_path(
                filename_prefix, output_dir, width, height)
            base = filename.replace("%batch_num%", "0")
            if suffix_quality:
                base = f"{base}_q{int(round(float(quality) * 100))}"
            ext = format_string.partition(":")[0]
            output_path = os.path.join(full_folder, f"{base}_{counter:05}.{ext}")

            # 双门控：META 布尔与宿主 --disable-metadata 取「且」；任一关闭
            # metadata 恒空，saver 据此回报 metadata_embedded=False。
            metadata = {}
            if META and not _host_metadata_disabled():
                if prompt is not None:
                    metadata["prompt"] = prompt
                if extra_pnginfo:
                    for key, value in extra_pnginfo.items():
                        metadata[key] = value if isinstance(value, str) else json.dumps(value)

            result = video_saver.save_video(
                video, output_path, format_string,
                mode=mode, quality=float(quality), metadata=metadata,
                bit_depth=bit_depth, color_space=color_space, preset=preset,
            )
            info = {
                "mode": mode,
                "format_requested": format_string,
                "format_effective": result["format_effective"],
                "quality": float(quality),
                "quality_applied": result["quality_applied"],
                "effective_crf": result["effective_crf"],
                "preset": result["preset"],
                "bit_depth": result["bit_depth"],
                "color_space": result["color_space"],
                "hdr_gate": result["hdr_gate"],
                "metadata_embedded": result["metadata_embedded"],
                "saved_paths": [output_path],
                "source_has_audio": result["source_has_audio"],
                "source_audio_codec": result["source_audio_codec"],
                "pix_fmt": result.get("pix_fmt"),
                "encode_path": result.get("encode_path"),
                "frames_encoded": result.get("frames_encoded"),
            }
        except Exception as exc:  # noqa: BLE001 - 转为可读错误，避免未捕获异常
            raise RuntimeError(f"failed to save video {format!r}: {exc}") from exc
        # 落盘成功后手构 ui 预览载荷（不经宿主 helper 重存）；构造失败
        # 降级无 ui，产物已落盘不受影响。save_info JSON 输出顺序不变。
        try:
            preview = _build_save_preview_ui(output_path, output_dir, subfolder)
        except Exception:  # noqa: BLE001 - ui 为辅助载荷，任何异常只降级
            preview = None
        if preview is not None:
            return IO.NodeOutput(
                video, json.dumps(info, ensure_ascii=False),
                json.dumps(info, ensure_ascii=False), ui=preview)
        return IO.NodeOutput(video, json.dumps(info, ensure_ascii=False),
                             json.dumps(info, ensure_ascii=False))

    @classmethod
    def validate_inputs(cls, video, mode="specified", format=video_saver.DEFAULT_FORMAT,
                        quality=1.0, META=True, filename_prefix="video/ComfyUI",
                        suffix_quality=False, bit_depth="auto", color_space="auto",
                        preset="auto"):
        """预检：mode / format 矩阵外 / fidelity 专属字段非 auto
        均返回可读错误串，绝不抛未捕获异常。

        不对 ``video`` 做 None 守卫：ComfyUI 预检阶段链接输入按约定以
        None 传入（上游尚未执行），None 不能判为缺失——SMOKE-2 实证
        该守卫会把合法 HjhLoadVideo->HjhSaveVideo 链路误拒。
        """
        try:
            video_saver.validate_mode_fields(mode, bit_depth, color_space, preset)
            format_string = _video_normalize_format_input(format)
            kind, _parsed = video_saver.classify_format(format_string)
            if kind == "lossless" and mode != "fidelity":
                raise ValueError(
                    f"lossless format {format_string!r} requires fidelity mode")
            return True
        except Exception as exc:  # noqa: BLE001 - 预检绝不抛未捕获异常
            return f"invalid save video input: {exc}"




# ===== NG-2：image 三类原样搬入（仅 CATEGORY 统一） =====
class HjhLoadImage:
    @classmethod
    def INPUT_TYPES(cls):
        input_dir = folder_paths.get_input_directory()
        files = [f for f in os.listdir(input_dir)
                 if os.path.isfile(os.path.join(input_dir, f))]
        files = folder_paths.filter_files_content_types(files, ["image"])
        return {
            "required": {
                "image": (sorted(files), {"image_upload": True}),  # GUI 交互入口（必选）
            },
            "optional": {
                "image_paths": ("STRING", {"default": "", "multiline": False}),  # 兼容旧版列表加载输入
                "subdir_keep": ("BOOLEAN", {"default": True}),
                "batch_id": ("INT", {"default": 0, "min": 0, "max": 32767}),
                "max_memory_mb": ("FLOAT", {"default": 1024.0, "min": 512.0, "max": 16384.0}),
                "resize_mode": (OpsResize.METHODS, {"default": "fill_center"}),  # ← 直接复用全部 28 种方法
                "orientation": (["keep", "portrait", "landscape", "auto"], {"default": "keep"}),
                "keep_alpha": ("BOOLEAN", {"default": False}),
                "format": (["comfy", "torch", "cv2"], {
                    "default": "comfy",
                    "tooltip": "comfy: (B,H,W,C) torch.float32 ∈ [0,1]\n"
                               "torch: (B,C,H,W) torch.float32 ∈ [0,1]\n"
                               "cv2: (B,H,W,C) np.uint8 ∈ [0,255] (4D batch ndarray)"
                }),
            }
        }

    CATEGORY = "HJH-Tools 🎨/IO"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "STRING", "INT", "INT", "INT")
    RETURN_NAMES = ("image_batch", "mask_batch", "image_paths", "batch_info", "width", "height", "resolution")
    OUTPUT_IS_LIST = (False, False, True, False, False, False, False)
    FUNCTION = "load_and_resize"

    def load_and_resize(
        self,
        image,           # GUI 选中的文件名（相对 input_dir）
        image_paths,     # 优先路径输入（兼容旧版列表加载）
        subdir_keep=True,
        batch_id=0,
        max_memory_mb=1024.0,
        resize_mode="fill_center",  # ← 直接作为 method 传给 OpsResize
        orientation="keep",
        keep_alpha=False,
        format="comfy",
    ):
        # ── Step 1: 路径决策（完全兼容 HjhLoadImage + 旧版列表加载） ──
        logger.info(f"Loading images from {type(image_paths)=} or {type(image)}")
        input_source = image_paths if image_paths else image

        # ── Step 2: 解析路径 → 获取实际文件列表 ──
        # 🎯 注意：这里直接调用 resolve_input_to_paths，支持：
        #   - 单路径 "a.jpg"
        #   - 目录 "clipspace"
        #   - JSON 列表 "[\"a.jpg\",\"b.jpg\"]"
        #   - 换行/分号分隔等（由 utils 处理）
        #all_paths = resolve_input_to_paths(input_source)
        #if not all_paths:
        #    raise ValueError(f"No images found for input: '{input_source}'")

        # ── Step 3: 高级 batching（复用旧版列表加载后端） ──
        current_batch, batch_info, _ = process_input_with_batching(
            input_source=input_source,  # ← 传 list
            batch_id=batch_id,
            max_memory_mb=max_memory_mb,
            subdir_keep=subdir_keep,
        )

        # ── Step 4: 加载图像 + masks（统一用 torch 格式内部处理） ──
        # mask 直接取 load_paths_to_tensors 透传的源图 alpha 派生结果
        # （1.0 - alpha），不走 extra_masks 重算——keep_alpha=False 时
        # 帧已截断为 RGB，重算会恒返回零张量（默认下 port 1 静默变零）。
        image_tensors, masks, paths, _ = load_paths_to_tensors(
            current_batch, keep_alpha=keep_alpha, format="torch"
        )
        images_comfy = [t.squeeze(0).permute(1, 2, 0) for t in image_tensors]  # → [H, W, C]
        # masks 已为逐帧 (H, W, 1)，与下方 process_tensors_by_orientation 一致

        # ── Step 5: 统一尺寸（复用 ResizeImageListToBatch 核心） ──
        current_sizes = [(img.shape[1], img.shape[0]) for img in images_comfy]  # (W, H)
        target_w, target_h, _ = calculate_optimal_batch_size(
            current_sizes, MAX_RESOLUTION, MAX_RESOLUTION, orientation
        )
        oriented_images, _ = process_tensors_by_orientation(images_comfy, current_sizes, orientation)
        oriented_masks, _ = process_tensors_by_orientation(masks, current_sizes, orientation)

        # 单图保真短路（默认值与官方对齐 D4）：帧展开后恰一张 + orientation
        # 为 keep + (target_w, target_h) 等于原生尺寸（即 calculate_optimal_
        # batch_size 未触发 MAX_RESOLUTION 钳制）时跳过两次
        # unify_image_list_to_batch，直接堆叠，结构上保证像素零差，不再依赖
        # 同尺寸 resample 的恒等假设。通道数仍按 keep_alpha 规则处理
        # （False → 3、True → min(4, max_c)）；判据不成立走原路径。
        if (len(images_comfy) == 1 and orientation == "keep"
                and (target_w, target_h) == current_sizes[0]):
            single = oriented_images[0]  # keep 下 process_tensors_by_orientation 恒等
            target_channels = min(4, single.shape[-1]) if keep_alpha else 3
            if single.shape[-1] > target_channels:
                single = single[..., :target_channels]
            image_batch = single.unsqueeze(0)  # [1, H, W, C]
            mask_single = oriented_masks[0]  # 透传的源图 alpha 派生 mask：[H, W, 1]
            if mask_single.ndim == 4:
                mask_single = mask_single.squeeze(-1)
            mask_batch = mask_single.squeeze(-1).unsqueeze(0)  # → [1, H, W]
        else:
            # 推断通道数
            max_c = max(img.shape[-1] for img in oriented_images)
            target_channels = min(4, max_c) if keep_alpha else 3

            # 🚀 关键：直接使用 resize_mode 作为 method（支持 28 种！）
            image_batch = unify_image_list_to_batch(
                oriented_images,
                target_w, target_h,
                method=resize_mode,     # ← 用户可选 fill_center / crop_bottomright / align_topleft ...
                resampler="auto",       # ← 智能 bicubic↑ / area↓
                channels=target_channels,
            )  # [B, H, W, C] float32 ∈ [0,1]

            mask_batch = unify_image_list_to_batch(
                oriented_masks,
                target_w, target_h,
                method=resize_mode,
                resampler="nearest",
                channels=1,
            )
            if mask_batch.ndim == 4:
                mask_batch = mask_batch.squeeze(-1)  # → [B, H, W]

        # ── Step 6: 按 format 输出（严格遵循 tooltip） ──
        if format == "torch":
            image_batch = image_batch.permute(0, 3, 1, 2)  # [B, C, H, W]
        elif format == "cv2":
            # ✅ 返回 (B, H, W, C) np.uint8 —— 4D batch ndarray
            image_batch = (image_batch * 255).clamp(0, 255).to(torch.uint8).numpy()

        # ── Step 7: 构建返回值 ──
        batch_info.update({
            "resize_mode": resize_mode,
            "orientation": orientation,
            "final_shape": list(image_batch.shape),
            "format": format,
            "status": "success"
        })
        batch_info_json = build_batch_info_json(batch_info, mode="advanced")

        resolution = target_w * target_h

        return (
            image_batch,        # ← 类型依 format 变化：Tensor / ndarray
            mask_batch,         # ← (B, H, W) torch.float32
            paths,              # ← List[str]（与旧版列表加载完全一致）
            batch_info_json,
            target_w,
            target_h,
            resolution
        )

    # ── 缓存与校验（复用 HjhLoadImage 逻辑，支持路径列表） ──
    @staticmethod
    def _effective_fs_path(p):
        # 绝对路径（含 UNC）绕过 annotated 域内检查直查文件系统；
        # 相对名 / [input] 等标注形态保持原 annotated 解析。
        return p if os.path.isabs(p) else folder_paths.get_annotated_filepath(p)

    @classmethod
    def IS_CHANGED(cls, image, image_paths, **kwargs):
        input_source = image_paths.strip() if image_paths.strip() else image
        paths = resolve_input_to_paths(input_source)
        if not paths:
            return float("nan")
        hashes = []
        for p in paths:
            try:
                full = cls._effective_fs_path(p)
                with open(full, 'rb') as f:
                    hashes.append(hashlib.sha256(f.read()).hexdigest())
            except:
                hashes.append(f"ERR_{p}")
        return hashlib.md5("".join(hashes).encode()).hexdigest()

    @classmethod
    def VALIDATE_INPUTS(cls, image, image_paths, **kwargs):
        input_source = image_paths.strip() if image_paths.strip() else image
        paths = resolve_input_to_paths(input_source)
        if not paths:
            return f"No valid images resolved from: '{input_source}'"
        for p in paths:
            if os.path.isabs(p):
                exists = os.path.isfile(p)
            else:
                exists = folder_paths.exists_annotated_filepath(p)
            if not exists:
                return f"Invalid image path: '{p}'"
        return True


class HjhSaveImage:
    """
    ✅ v1.0 重构版：高级单帧图像保存
    - 基于 v0.95 ImageSaver 纯管道架构
    - 支持 PNG/WEBP/EXR/JPEG/TIFF/HEIF/ICO 等
    - 自动嵌入 Prompt/Workflow（PNG tEXt / EXIF）
    - GPU 数据零拷贝预处理
    """
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.prefix_append = ""
        self.saver = ImageSaver(self.output_dir)

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        # ✅ 动态获取可用图像格式（自动过滤不可用格式）
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "ComfyUI", "multiline": False}),
                "format": (IMAGE_FORMATS, {"default": "png"}),
                "quality": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "need_hdr": ("BOOLEAN", {"default": False}),
                "keep_alpha": ("BOOLEAN", {"default": True}),
                "replace_white": ("BOOLEAN", {"default": False}),  # 新增：alpha 背景色
                "hdr_mapping": (["linear", "log", "gamma2.2"], {"default": "linear"}),
                "suffix_quality": ("BOOLEAN", {"default": False}),
                "META": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "size": ("STRING", {"default": "", "multiline": False}),  # 格式："WxH" 或 "W,H" 或 "W H"
                "channels": (["auto", "grayscale", "RGB", "RGBA"], {"default": "auto"}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO"
            },
        }

    RETURN_TYPES = ("JSON",)
    RETURN_NAMES = ("saved_paths",)
    FUNCTION = "save_image"
    OUTPUT_NODE = True
    CATEGORY = "HJH-Tools 🎨/IO"

    def save_image(
        self,
        images: torch.Tensor,
        filename_prefix: str,
        format: str,
        quality: float,
        need_hdr: bool,
        keep_alpha: bool,
        replace_white: bool,
        hdr_mapping: str,
        META: bool,
        suffix_quality: bool,
        size: str = "",
        prompt: Any = None,
        extra_pnginfo: Optional[Dict] = None,
        channels: str = "auto",
    ) -> Dict[str, Any]:
        logger_prefix = f"[HjhSaveImage] B={images.shape[0]}, H={images.shape[1]}, W={images.shape[2]}, C={images.shape[3]}, fmt={format}, hash={self.saver.normalize_image_and_get_hash(images)[1]}"

        # filename_prefix token 展开（官方 get_save_image_path 五元组）：
        # SaveConfig 仅有 filename_prefix 单字段，PathHook 自行由相对前缀
        # 推导 subfolder 并扫描计数，故只取第五返回值 normalized_prefix
        # （已展开 %width%/%height% 等 token 的相对前缀）交 ImageSaver；
        # full_output_folder/counter 与 PathHook 推导等价，不另用。
        # 调用异常（如越界 prefix）直接上抛，不静默回退原值。
        _full_folder, _filename, _counter, _subfolder, normalized_prefix = (
            folder_paths.get_save_image_path(
                filename_prefix, self.output_dir,
                images.shape[2], images.shape[1]))

        # === 构建 SaveConfig ===
        config_dict = {
            "format": format,
            "quality": quality,
            "need_hdr": need_hdr,
            "keep_alpha": keep_alpha,
            "replace_white": replace_white,  # 新增
            "hdr_mapping": hdr_mapping,
            "filename_prefix": normalized_prefix,
            "timefolder": 0,  # ComfyUI 通常不使用时间目录
            "channels": channels,
            "suffixes": [f"q{int(quality * 100)}"] if suffix_quality else None,
        }

        # 解析 size 参数
        if size:
            try:
                if 'x' in size:
                    w, h = map(int, size.split('x'))
                elif ',' in size:
                    w, h = map(int, size.split(','))
                elif ' ' in size:
                    w, h = map(int, size.split())
                else:
                    w, h = int(size), int(size)
                config_dict["size"] = (w, h)
            except (ValueError, IndexError):
                print(f"⚠️ {logger_prefix} | Invalid size format: {size}")

        # 构建 metadata（双门控：META 布尔与宿主 --disable-metadata 取「且」）
        if META and not _host_metadata_disabled() and (prompt or extra_pnginfo):
            meta_dict = {"Software": "ComfyUI Advanced I/O v1.0"}
            if prompt:
                meta_dict["prompt"] = json.dumps(prompt, separators=(',', ':'))
            if extra_pnginfo:
                # ComfyUI workflow 嵌入
                workflow_dict = {}
                for k, v in (extra_pnginfo or {}).items():
                    if isinstance(v, dict) and ("nodes" in v or "links" in v):
                        workflow_dict = v
                        break
                if workflow_dict:
                    meta_dict["workflow"] = json.dumps(workflow_dict, separators=(',', ':'))
            config_dict["meta"] = meta_dict

        # === 执行保存 ===
        try:
            # 初始化 saver（使用 ComfyUI 输出目录）
            saver = ImageSaver(base_dir=self.output_dir)

            # 执行保存
            save_result: SaveResult = saver.save(images, config_dict)

            # 返回 ComfyUI UI 格式
            results = []
            for full_path in save_result.saved_paths:
                # 解析路径为 ComfyUI UI 格式
                path_obj = Path(full_path)
                results.append({
                    "filename": path_obj.name,           # 纯文件名
                    "subfolder": str(path_obj.parent.relative_to(Path(self.output_dir))),  # 相对子目录
                    "type": self.type                    # "output"
                })

            print(f"✅ {logger_prefix} | Saved {len(save_result.saved_paths)} file(s)")
            return {
                "ui": {"images": results},
                "result": (json.dumps(save_result.saved_paths),)
            }

        except Exception as e:
            error_detail = f"{logger_prefix} | Save failed: {e}"
            print(f"❌ {error_detail}")
            raise RuntimeError(error_detail) from e


class CopyImage:
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.prefix_append = ""
        pass
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_path": ("STRING", {"default": "","forceInput": True},),
                "filename_prefix": ("STRING", {"default": "copy"},),
                # "filename_suffix": ("STRING", {"default": "copy"},),
            }
        }

    RETURN_TYPES = ()
    RETURN_NAMES = ()

    OUTPUT_NODE = True

    FUNCTION = "copyfile"

    CATEGORY = "HJH-Tools 🎨/IO"

    def copyfile(self, image_path,filename_prefix):
        filename_prefix += self.prefix_append
        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(filename_prefix, self.output_dir)

        file = os.path.basename(image_path)
    
        temp = "\\" if filename_prefix.endswith("/") or filename_prefix.endswith("\\") else ""
        filename = filename+temp 
        file = f"{filename}_{file}"
        file_fullname = os.path.join(full_output_folder, file)
        file_fullname = file_fullname.replace("\\","/")
        file = os.path.basename(file_fullname)
        
        os.makedirs(os.path.dirname(file_fullname), exist_ok=True)

        shutil.copy2(image_path, file_fullname)

        print("copy", image_path, "to", file_fullname)
        # print("*****",subfolder,file)
        return { "ui": { "images": [{
                    "filename": file,
                    "subfolder": subfolder+"/"+filename,
                    "type": self.type
                }] 
            } 
        }


class CopyAudio:
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.prefix_append = ""
        pass
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio_path": ("STRING", {"default": "","forceInput": True},),
                "filename_prefix": ("STRING", {"default": "copy"},),
            }
        }

    RETURN_TYPES = ()
    RETURN_NAMES = ()

    OUTPUT_NODE = True

    FUNCTION = "copyfile"

    CATEGORY = "HJH-Tools 🎨/IO"

    def copyfile(self, audio_path,filename_prefix):
        filename_prefix += self.prefix_append
        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(filename_prefix, self.output_dir)

        file = os.path.basename(audio_path)
    
        temp = "\\" if filename_prefix.endswith("/") or filename_prefix.endswith("\\") else ""
        filename = filename+temp 
        file = f"{filename}_{file}"
        file_fullname = os.path.join(full_output_folder, file)
        file_fullname = file_fullname.replace("\\","/")
        file = os.path.basename(file_fullname)
        
        os.makedirs(os.path.dirname(file_fullname), exist_ok=True)

        shutil.copy2(audio_path, file_fullname)

        print("copy", audio_path, "to", file_fullname)
        return { "ui": { "audio": [{
                    "filename": file,
                    "subfolder": subfolder+"/"+filename,
                    "type": self.type
                }] 
            } 
        }


class CopyVideo:
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.prefix_append = ""
        pass
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING", {"default": "","forceInput": True},),
                "filename_prefix": ("STRING", {"default": "copy"},),
            }
        }

    RETURN_TYPES = ()
    RETURN_NAMES = ()

    OUTPUT_NODE = True

    FUNCTION = "copyfile"

    CATEGORY = "HJH-Tools 🎨/IO"

    def copyfile(self, video_path,filename_prefix):
        filename_prefix += self.prefix_append
        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(filename_prefix, self.output_dir)

        file = os.path.basename(video_path)
    
        temp = "\\" if filename_prefix.endswith("/") or filename_prefix.endswith("\\") else ""
        filename = filename+temp 
        file = f"{filename}_{file}"
        file_fullname = os.path.join(full_output_folder, file)
        file_fullname = file_fullname.replace("\\","/")
        file = os.path.basename(file_fullname)
        
        os.makedirs(os.path.dirname(file_fullname), exist_ok=True)

        shutil.copy2(video_path, file_fullname)

        print("copy", video_path, "to", file_fullname)
        return { "ui": { "images": [{
                    "filename": file,
                    "subfolder": subfolder+"/"+filename,
                    "type": self.type
                }] 
            } 
        }

__all__ = ["HjhLoadAudio", "HjhSaveAudio", "HjhLoadVideo", "HjhSaveVideo", "HjhLoadImage", "HjhSaveImage", "CopyImage", "CopyAudio", "CopyVideo"]
