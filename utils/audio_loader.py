"""单文件流式音频解码器（AV-1 地基）。

核心契约：单个已解析路径或 URL -> ``{"waveform": (1, C, T) torch.Tensor,
"sample_rate": int}``。首维恒 1，不堆叠多文件。

分流：HTTP(S) 经 ``path_resolver.fetch_to_temp`` 流式下载到临时文件再解码；
本地（含 UNC）先 ``wait_file_stable`` 再直开。

流式纪律（v5 裁定一）：逐帧迭代直接消费 ``container.decode(stream)``，
禁止 ``list(...)`` 物化 packet/frame 列表；中间缓存按
``container.duration x sample_rate`` 预分配并加裕量，越界时分段加倍拼接。
``vorbis`` 的容器 duration 实测严重失真（~0.25s vs 真实 3.7s），不得用其
预分配，改走累积降级（已知峰值例外，不得自称流式）。

VBR 峰值例外（已知，未量化，非保证）：VBR 文件的容器 duration 可能严重低估
真实时长，此时按 duration 预分配的中间缓存会反复越界并分段加倍拼接；加倍
拼接在极端低估下的峰值上限未定量（最坏情形随真实长度增长，未做超长文件
实测）。这只是已知例外登记，不是内存保证——调用方不应据此承诺峰值上界。
``vorbis`` 累积降级的峰值开销同样未定量化（约为最终张量加单帧列表开销）。

懒导入纪律：模块 import 时不得 import ``av``；首次解码时探测并缓存。
"""

import os

import numpy as np
import torch

try:  # 生产包内相对导入
    from .path_resolver import fetch_to_temp, wait_file_stable
except ImportError:  # 测试以文件路径直接加载本模块时的回退
    import importlib.util as _ilu

    _spec = _ilu.spec_from_file_location(
        "_audio_loader_path_resolver",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "path_resolver.py"),
    )
    _pr = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_pr)
    fetch_to_temp, wait_file_stable = _pr.fetch_to_temp, _pr.wait_file_stable

try:  # 生产包内相对导入
    from . import av_common
except ImportError:  # 测试以文件路径直接加载本模块时的回退（新增，非延伸）
    import importlib.util as _ilu

    _spec = _ilu.spec_from_file_location(
        "_audio_loader_av_common",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "av_common.py"),
    )
    av_common = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(av_common)

# 预分配裕量：+5% 或 +8192 样本取较大者（纯精确预分配不成立，有损格式带填充）。
_PREALLOC_MARGIN_FRACTION = 0.05
_PREALLOC_MARGIN_SAMPLES = 8192

# av 缺失时的静态兜底扩展名表：只用于报错提示，准入仍以成功打开头为准。
_STATIC_AUDIO_EXTENSIONS = frozenset({
    ".wav", ".flac", ".mp3", ".ogg", ".m4a", ".mp4", ".mkv", ".webm",
    ".aac", ".opus", ".vorbis", ".ape", ".wv", ".nut", ".amr", ".3gp",
})

_input_extensions_cache = None


def audio_input_extensions():
    """以实际可用 demuxer 计算输入扩展名映射（进程内缓存）。

    实时遍历 ``av.formats_available`` 并以 ``ContainerFormat(name).is_input``
    过滤，聚合各格式的 ``extensions``。PyAV 14.4.0 没有
    ``av.format.available_input_formats()``（AttributeError），故不用该 API。
    av 缺失时抛 ImportError，并附静态兜底表供报错提示。
    """
    global _input_extensions_cache
    if _input_extensions_cache is None:
        try:
            av = av_common.import_av("audio decoding")
        except ImportError:
            raise ImportError(
                "cannot enumerate audio input formats without PyAV; "
                f"known audio extensions (fallback hint only): "
                f"{sorted(_STATIC_AUDIO_EXTENSIONS)}"
            ) from None
        extensions = set()
        for name in av.formats_available:
            try:
                fmt = av.ContainerFormat(name)
            except Exception:  # noqa: BLE001 - 单个坏 demuxer 不影响全表
                continue
            if getattr(fmt, "is_input", False):
                extensions.update("." + ext for ext in fmt.extensions)
        _input_extensions_cache = frozenset(extensions)
    return _input_extensions_cache


def _is_http_url(value):
    return isinstance(value, str) and value.lower().startswith(("http://", "https://"))


def _to_float32_planar(arr, channels):
    """把 ``frame.to_ndarray()`` 结果归一为连续的 float32 ``(C, T)``。

    packed 形制 ``(1, T*C)`` 按交错重排；planar ``(C, T)`` 直接使用。
    通道数与声明 layout 不符（单行冒充 stereo 等静默陷阱）在转换前校验。
    整数格式按上游语义缩放：int16 / 2^15、int32 / 2^31；float 原样转 f32。
    """
    arr = np.asarray(arr)
    if arr.ndim == 2:
        if arr.shape[0] == channels:
            planar = arr
        elif arr.shape[0] == 1:
            flat = arr.reshape(-1)
            if flat.size % channels != 0:
                raise ValueError(
                    f"packed frame has {flat.size} samples, not divisible "
                    f"by declared channel count {channels}"
                )
            planar = flat.reshape(-1, channels).T
        else:
            raise ValueError(
                f"frame shape {arr.shape} does not match declared channel "
                f"count {channels} (possible channel/layout mismatch)"
            )
    elif arr.ndim == 1:
        if arr.size % channels != 0:
            raise ValueError(
                f"flat frame has {arr.size} samples, not divisible by "
                f"declared channel count {channels}"
            )
        planar = arr.reshape(-1, channels).T
    else:
        raise ValueError(f"unexpected frame ndarray ndim={arr.ndim}, shape={arr.shape}")

    if np.issubdtype(arr.dtype, np.floating):
        converted = planar.astype(np.float32, copy=False)
    elif arr.dtype == np.int16:
        converted = planar.astype(np.float32) / 32768.0
    elif arr.dtype == np.int32:
        converted = planar.astype(np.float32) / 2147483648.0
    elif arr.dtype == np.uint8:
        converted = (planar.astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported decoded sample dtype: {arr.dtype}")
    # 切片/视图必须物化为 C 连续拷贝，避免非连续数组被下游拒绝。
    return np.ascontiguousarray(converted)


def _preallocate_capacity(container, sample_rate):
    """duration x sample_rate 预分配容量，含裕量；duration 不可用时返回 0。"""
    duration_us = getattr(container, "duration", None)
    if not duration_us or not sample_rate:
        return 0
    base = int(duration_us * sample_rate / 1_000_000)
    margin = max(int(base * _PREALLOC_MARGIN_FRACTION), _PREALLOC_MARGIN_SAMPLES)
    return base + margin


def _collect_windowed(container, stream, channels, sample_rate,
                      start_sample, end_sample, accumulate, *, do_seek):
    """时间窗解码：流式逐帧，按 ``[start_sample, end_sample)`` 半开区间裁剪。

    ``end_sample`` 为 None 表示到文件末尾。帧起始样本优先用
    ``frame.pts * stream.time_base`` 换算（seek 落点可能早于窗口起点，
    首帧须按 pts 切掉窗口外前段）；pts 不可用时退化为累计样本计数。

    返回 ``(waveform_np, need_fallback)``：seek 抛异常、首帧无 pts 或首帧
    pts 超出窗口起点（seek 前跳过样本不可恢复）时 ``need_fallback=True``，
    调用方须重开容器从头解码并以累计计数裁剪（结果与全量解码切片逐样本
    相等）。
    """
    if do_seek and start_sample > 0:
        try:
            # offset 单位为 stream.time_base：秒数 / time_base。
            offset = int(round(
                (start_sample / sample_rate) / float(stream.time_base)))
            container.seek(offset, stream=stream)
        except Exception:  # noqa: BLE001 - seek 不支持即降级重开
            return np.zeros((channels, 0), dtype=np.float32), True

    buffer = None
    cursor = 0
    chunks = []
    seen_first_frame = False
    decoded_so_far = 0
    for frame in container.decode(stream):  # 位置参数流式迭代，禁 list(...)
        converted = _to_float32_planar(frame.to_ndarray(), channels)
        n = converted.shape[1]
        frame_start = None
        if frame.pts is not None and getattr(stream, "time_base", None):
            frame_start = int(round(
                frame.pts * float(stream.time_base) * sample_rate))
        if not seen_first_frame:
            seen_first_frame = True
            if do_seek and start_sample > 0:
                if frame_start is None or frame_start > start_sample:
                    return np.zeros((channels, 0), dtype=np.float32), True
        if frame_start is None:
            frame_start = decoded_so_far
        decoded_so_far += n
        lo = max(frame_start, start_sample)
        hi = n + frame_start if end_sample is None else min(
            n + frame_start, end_sample)
        if hi <= lo:
            continue
        clipped = converted[:, lo - frame_start:hi - frame_start]
        if accumulate:
            chunks.append(clipped)
            continue
        if buffer is None:
            capacity = _preallocate_capacity(container, sample_rate)
            if end_sample is not None:
                capacity = min(capacity, end_sample - start_sample)
            buffer = np.zeros((channels, max(capacity, 4096)), dtype=np.float32)
        need = cursor + clipped.shape[1]
        if need > buffer.shape[1]:
            # 越界：分段加倍拼接，保留已写部分。
            new_capacity = max(buffer.shape[1] * 2, need + _PREALLOC_MARGIN_SAMPLES)
            grown = np.zeros((channels, new_capacity), dtype=np.float32)
            grown[:, :cursor] = buffer[:, :cursor]
            buffer = grown
        buffer[:, cursor:need] = clipped
        cursor = need
    if accumulate:
        waveform_np = (
            np.concatenate(chunks, axis=1)
            if chunks else np.zeros((channels, 0), dtype=np.float32)
        )
    elif buffer is None:
        waveform_np = np.zeros((channels, 0), dtype=np.float32)
    else:
        waveform_np = np.ascontiguousarray(buffer[:, :cursor])
    return waveform_np, False


def _decode_file(path, *, start_seconds=0.0, duration_seconds=0.0):
    """解码单个本地文件，返回 AUDIO dict。流式逐帧消费，不物化 frame 列表。

    时间窗：``duration_seconds == 0.0`` 表示到文件末尾；两参皆 0 时行为
    与改造前逐字节一致（走原全量循环）。``start_seconds`` 超出总长返回
    形状 ``(1, channels, 0)`` 的空 waveform，不抛异常。
    """
    if start_seconds < 0:
        raise ValueError(f"start_seconds must be >= 0, got {start_seconds}")
    if duration_seconds < 0:
        raise ValueError(f"duration_seconds must be >= 0, got {duration_seconds}")
    av = av_common.import_av("audio decoding")
    container = av.open(path)
    try:
        if not container.streams.audio:
            raise ValueError(
                f"no audio stream found in {path!r}: the file contains no "
                "decodable audio track (无音频流); check that it is an audio file"
            )
        stream = container.streams.audio[0]
        codec_name = stream.codec_context.name
        sample_rate = int(stream.sample_rate or stream.codec_context.sample_rate)
        channels = int(stream.channels or stream.codec_context.channels)
        if sample_rate <= 0 or channels <= 0:
            raise ValueError(
                f"invalid audio stream metadata in {path!r}: "
                f"sample_rate={sample_rate}, channels={channels}"
            )

        accumulate = codec_name == "vorbis"  # duration 失真，累积降级
        if start_seconds == 0.0 and duration_seconds == 0.0:
            buffer = None
            cursor = 0
            chunks = []
            for frame in container.decode(stream):  # 位置参数流式迭代，禁 list(...)
                converted = _to_float32_planar(frame.to_ndarray(), channels)
                if accumulate:
                    chunks.append(converted)
                    continue
                if buffer is None:
                    capacity = _preallocate_capacity(container, sample_rate)
                    buffer = np.zeros((channels, max(capacity, 4096)), dtype=np.float32)
                need = cursor + converted.shape[1]
                if need > buffer.shape[1]:
                    # 越界：分段加倍拼接，保留已写部分。
                    new_capacity = max(buffer.shape[1] * 2, need + _PREALLOC_MARGIN_SAMPLES)
                    grown = np.zeros((channels, new_capacity), dtype=np.float32)
                    grown[:, :cursor] = buffer[:, :cursor]
                    buffer = grown
                buffer[:, cursor:need] = converted
                cursor = need
            if accumulate:
                waveform_np = (
                    np.concatenate(chunks, axis=1)
                    if chunks else np.zeros((channels, 0), dtype=np.float32)
                )
            else:
                waveform_np = np.ascontiguousarray(buffer[:, :cursor])
        else:
            start_sample = int(round(start_seconds * sample_rate))
            end_sample = (
                start_sample + int(round(duration_seconds * sample_rate))
                if duration_seconds > 0 else None
            )
            waveform_np, need_fallback = _collect_windowed(
                container, stream, channels, sample_rate,
                start_sample, end_sample, accumulate,
                do_seek=start_sample > 0,
            )
            if need_fallback:
                # seek 失败 / 首帧超调：重开容器从头解码，累计计数裁剪
                # 保证窗口内容与全量解码对应切片逐样本相等。
                container.close()
                container = av.open(path)
                stream = container.streams.audio[0]
                waveform_np, _ = _collect_windowed(
                    container, stream, channels, sample_rate,
                    start_sample, end_sample, accumulate, do_seek=False,
                )
    finally:
        container.close()

    waveform_np = np.ascontiguousarray(waveform_np)[None, :, :]
    try:
        waveform = torch.from_numpy(waveform_np)
    except RuntimeError as exc:  # torch <-> numpy 桥接失效兜底
        if "Numpy is not available" not in str(exc):
            raise
        waveform = torch.tensor(waveform_np.tolist(), dtype=torch.float32)
    return {"waveform": waveform, "sample_rate": sample_rate}


def load_audio(resolved, *, start_seconds=0.0, duration_seconds=0.0):
    """解码单个已解析路径或 HTTP(S) URL -> AUDIO dict。

    调用方应先用 ``path_resolver.resolve_single_input`` 收敛单条目；
    本函数按类型分流：URL 走 fetch_to_temp 落盘再解码，本地先等稳定。
    时间窗参数透传给 ``_decode_file``（``duration_seconds == 0.0`` 到末尾）。
    """
    if _is_http_url(resolved):
        suffix = os.path.splitext(resolved.split("?")[0].split("#")[0])[1] or ".tmp"
        with fetch_to_temp(resolved, suffix_hint=suffix) as tmp_path:
            return _decode_file(tmp_path, start_seconds=start_seconds,
                                duration_seconds=duration_seconds)
    if not wait_file_stable(resolved):
        raise IOError(f"local audio file is not accessible/stable: {resolved!r}")
    return _decode_file(resolved, start_seconds=start_seconds,
                        duration_seconds=duration_seconds)


def load_audio_from_source(source, *, start_seconds=0.0, duration_seconds=0.0):
    """单条目输入收敛（resolve_single_input + 扩展名过滤）后解码 -> AUDIO dict。"""
    try:
        from .path_resolver import resolve_single_input
    except ImportError:
        resolve_single_input = _pr.resolve_single_input  # 文件回退加载的实例

    resolved = resolve_single_input(
        source, extensions=tuple(sorted(audio_input_extensions()))
    )
    return load_audio(resolved, start_seconds=start_seconds,
                      duration_seconds=duration_seconds)
