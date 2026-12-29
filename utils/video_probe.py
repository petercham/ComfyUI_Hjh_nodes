"""视频容器头只读探针（AV-4，供 HjhLoadVideo 与 AV-5 复用）。

只打开容器读取首个视频/音频流的头部元数据后立即关闭，不做任何帧级处理。
本模块源码不触及帧展开相关接口：探针只读 ``streams`` 与容器属性，
真正的帧处理由下游惰性代理在执行期按需完成。

懒导入纪律同 ``utils/audio_codecs``：模块顶部不 import ``av``，
首次调用时才导入 PyAV 并缓存；缺失时抛含安装提示的 ImportError。

探针返回的是更丰富的内部字典（15 键），**不扩展** LoadVideo 节点输出的
七字段 info 闭集——节点侧只从中选取 v4 定案的七个键组装。
"""

import os

try:  # 生产包内相对导入
    from . import av_common
except ImportError:  # 测试以文件路径直接加载本模块时的回退（新增，非延伸）
    import importlib.util as _ilu

    _spec = _ilu.spec_from_file_location(
        "_video_probe_av_common",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "av_common.py"),
    )
    av_common = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(av_common)

# 视为「可作视频来源」的容器格式种子集（PyAV 容器格式枚举中）。
# 运行时以 av.formats_available ∩ 本种子集 ∩ is_input 过滤聚合扩展名；
# 最终准入仍以成功打开容器头且存在视频流为准（与音频侧同口径）。
_VIDEO_FORMAT_NAMES = (
    "mp4", "mov", "matroska", "webm", "avi", "flv",
    "mpegts", "mpeg", "nut", "asf", "rm", "3gp", "3g2",
)

# pix_fmt -> 位深兜底表（VideoFormat 查询失败时使用）。
_BIT_DEPTH_FALLBACK = {
    "yuv420p": 8, "yuv422p": 8, "yuv444p": 8, "rgb24": 8, "rgba": 8,
    "yuv420p10le": 10, "yuv422p10le": 10, "yuv444p10le": 10,
    "yuv420p12le": 12, "yuv422p12le": 12, "yuv444p12le": 12,
}

_extensions_cache = None


def _safe(getter, default=None):
    """安全取值：任何异常都回退 default，绝不因可选属性阻断探针。"""
    try:
        value = getter()
    except Exception:  # noqa: BLE001 - 可选元数据面：缺失即 None
        return default
    return default if value is None else value


def _rational_to_float(value):
    """Rational / 数值 -> float；不可换算返回 None。"""
    if value is None:
        return None
    try:
        return float(value.numerator / value.denominator)
    except Exception:  # noqa: BLE001 - 某些构建直接返回数值类型
        pass
    try:
        return float(value)
    except Exception:  # noqa: BLE001
        return None


def _bit_depth(av, pix_fmt):
    """pix_fmt 位深：优先 VideoFormat 组件位深，失败走兜底表，再失败 None。"""
    if not pix_fmt:
        return None
    try:
        return int(av.VideoFormat(str(pix_fmt)).components[0].bits)
    except Exception:  # noqa: BLE001
        return _BIT_DEPTH_FALLBACK.get(str(pix_fmt))


def _color_value(stream, attr_name):
    """色彩类可选属性：枚举取 .name、数值原样、不存在/异常返回 None。"""
    value = _safe(lambda: getattr(stream, attr_name, None))
    if value is None or isinstance(value, (int, float, str)):
        return value
    return getattr(value, "name", value)


def probe_video(path):
    """只读打开 ``path`` 的容器头，返回结构化内部字典（15 键）。

    键：``container_format`` / ``video_codec`` / ``pix_fmt`` / ``width`` /
    ``height`` / ``frame_rate`` / ``duration_seconds`` / ``has_audio`` /
    ``audio_codec`` / ``sample_rate`` / ``channels`` / ``bit_depth`` /
    ``color_space`` / ``color_primaries`` / ``color_trc``。

    无音频流不是错误（``has_audio=False``）；文件打不开或无视频流抛
    ValueError 并给出指引。色彩类属性不存在时返回 None，不得抛错。
    """
    av = av_common.import_av("video probing")
    try:
        container = av.open(str(path))
    except Exception as exc:  # noqa: BLE001 - 打不开统一转可读指引
        raise ValueError(
            f"cannot open video file {path!r}: {exc}; check the path exists "
            f"and the container format is supported by this PyAV build"
        ) from exc
    try:
        if not container.streams.video:
            raise ValueError(
                f"no video stream found in {path!r} (无视频流); "
                f"this node only accepts files containing a video stream"
            )
        stream = container.streams.video[0]
        codec_context = stream.codec_context

        frame_rate = _rational_to_float(_safe(lambda: stream.average_rate))
        if frame_rate is None:
            frame_rate = _rational_to_float(_safe(lambda: stream.base_rate))

        duration_seconds = _rational_to_float(_safe(lambda: container.duration))
        if duration_seconds is not None:
            duration_seconds /= 1_000_000.0  # 容器 duration 单位为微秒
        else:
            stream_duration = _rational_to_float(_safe(lambda: stream.duration))
            time_base = _rational_to_float(_safe(lambda: stream.time_base))
            if stream_duration is not None and time_base:
                duration_seconds = stream_duration * time_base

        audio_streams = list(container.streams.audio)
        has_audio = bool(audio_streams)
        audio_codec = sample_rate = channels = None
        if has_audio:
            audio_ctx = audio_streams[0].codec_context
            audio_codec = _safe(lambda: audio_ctx.name)
            sample_rate = _safe(lambda: audio_ctx.sample_rate)
            channels = _safe(lambda: audio_ctx.channels)

        pix_fmt = _safe(lambda: stream.pix_fmt)
        return {
            "container_format": _safe(lambda: container.format.name),
            "video_codec": _safe(lambda: codec_context.name),
            "pix_fmt": None if pix_fmt is None else str(pix_fmt),
            "width": _safe(lambda: stream.width),
            "height": _safe(lambda: stream.height),
            "frame_rate": frame_rate,
            "duration_seconds": duration_seconds,
            "has_audio": has_audio,
            "audio_codec": audio_codec,
            "sample_rate": sample_rate,
            "channels": channels,
            "bit_depth": _bit_depth(av, pix_fmt),
            "color_space": _color_value(stream, "colorspace"),
            "color_primaries": _color_value(stream, "color_primaries"),
            "color_trc": _color_value(stream, "color_transfer"),
        }
    finally:
        try:
            container.close()
        except Exception:  # noqa: BLE001 - 关闭失败不掩盖主流程结果
            pass


def video_source_extensions():
    """从 PyAV 容器格式枚举中聚合可作视频来源的扩展名（进程内缓存）。

    规则：``av.formats_available`` 中含视频容器种子集名称（含复合名如
    ``mov,mp4,...`` 按逗号分词命中）且 ``ContainerFormat(name).is_input``
    为真的格式，其 ``extensions`` 全部收录并以 ``.`` 前缀返回。
    最终准入仍以探针成功打开头为准。
    """
    global _extensions_cache
    if _extensions_cache is not None:
        return _extensions_cache
    av = av_common.import_av("video probing")
    extensions = set()
    for name in av.formats_available:
        tokens = {token.strip() for token in str(name).split(",")}
        if not tokens & set(_VIDEO_FORMAT_NAMES):
            continue
        try:
            fmt = av.ContainerFormat(name)
        except Exception:  # noqa: BLE001 - 枚举异常跳过该格式
            continue
        if not fmt.is_input:
            continue
        for ext in fmt.extensions:
            extensions.add("." + str(ext).lstrip(".").lower())
    _extensions_cache = tuple(sorted(extensions))
    return _extensions_cache
