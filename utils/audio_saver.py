"""音频编码后端（AV-3）：AUDIO dict -> 单个音频文件。

全部纪律来自 AV-S 定案分支表，不自创：

1. **预处理只查 NaN/Inf**：``audio_codecs.check_finite`` 在开文件之前硬报错，
   除此之外禁止任何 |x|>1 钳制、归一化或预缩放——直喂 float 交编码器内部
   处理，与官方 ``comfy_api/latest/_ui.py:345-349`` 一致（AV-S §3 实测各编码器
   行为互不相同，已登记）。
2. **可用性在开文件之前校验**：快照缺失即抛错文案含请求的 codec、实读可用列表
   与处置提示；禁先建文件再报错、禁静默换格式。
3. 分块：沿 T 轴按 ``AUDIO_CHUNK_SAMPLES=4096`` 切片；单声道 packed ``flt``
   shape ``(1, T)``，多声道 planar ``fltp`` shape ``(C, T)``；调用前自查
   shape[0] == layout 通道数；非 C 连续切片 ``np.ascontiguousarray`` 物化；
   每块 ``output.mux(stream.encode(frame))``，``frame.sample_rate`` 在 encode
   前赋值（默认 0 会抛错）。
4. flush：编完 -> ``stream.encode(None)`` **恰好一次** -> ``close()``；
   禁二次 flush（AV-S §2 实测二次抛 EOFError）。
5. 整数档经 ``audio_codecs.quantize_pcm`` 显式量化（rint + clip）；
   例外 ``pcm_s24le`` 只许走 flt 直喂，禁止整数直喂（AV-S §7 实测缩 256 倍）。
6. 任一异常后删除已创建的输出文件，无残留。
7. META 尽力嵌入 ``container.metadata``；失败只记 info，不整单失败。
8. 容器 muxer 经 ``muxer_for_container``（m4a -> ipod，``format='m4a'`` 非法）。

quality 映射（票内声明后钉死为常量表）：
- fidelity 档：无损整数/float 档 quality 忽略（``quality_applied=false``）；
  ``flac`` 例外走压缩等级 ``round(quality * 8)``（0..8），
  ``quality_applied=true``，info 记 ``effective_compression_level``。
- specified 档：有损编解码器走 ``QUALITY_BIT_RATE_ANCHORS`` 的 bit_rate 表
  （单调递增阶梯取不超过请求质量的最大锚点）；依据 AV-S §11（opus 的 qscale
  完全无效、aac 仅 on/off 二值，故质量映射走 bit_rate 不走 qscale）与
  §1.5 去延迟 SNR 数值（aac 32k->9.92 / 64k->10.81 / 128k->24.44 /
  192k->29.96 / 256k->29.97 dB）。未知项：纯正弦区分度有限，待多频复核。
  无损/PCM 档在 specified 下同样忽略 quality。
"""

import os

import numpy as np

try:  # 生产包内相对导入
    from . import audio_codecs, av_common
except ImportError:  # 测试以文件路径直接加载本模块时的回退
    import importlib.util as _ilu

    _spec = _ilu.spec_from_file_location(
        "_audio_saver_audio_codecs",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio_codecs.py"),
    )
    audio_codecs = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(audio_codecs)
    _spec = _ilu.spec_from_file_location(
        "_audio_saver_av_common",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "av_common.py"),
    )
    av_common = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(av_common)


# fidelity 白名单：唯一对 float32 比特级保真档为 wav:pcm_f32le；
# flac 属保真档一等成员（YuE2 / MiniMax Music3 用 flac，Ace 用 mp3 见拍板誊录）。
FIDELITY_FORMATS = (
    "wav:pcm_f32le",
    "wav:pcm_s32le",
    "wav:pcm_s24le",
    "flac:flac",
    "m4a:alac",
)

DEFAULT_FORMAT = "flac:flac"

# save_info JSON 信封闭集（顺序即输出顺序）。
INFO_FIELDS = (
    "mode",
    "format_requested",
    "format_effective",
    "sample_rate",
    "channels",
    "duration_seconds",
    "quality",
    "quality_applied",
    "effective_bit_rate",
    "effective_compression_level",
    "metadata_embedded",
    "saved_paths",
)

# 整数直喂量化位深：codec -> bits（pcm_s24le 特意不在表内——只许 flt 直喂）。
_INT_BITS = {"pcm_s16le": 16, "pcm_s32le": 32}

# 有损编解码器的 quality -> bit_rate 锚点表（单调递增，单位 Hz）。
# 取不超过请求 quality 的最大锚点；低于首锚点取首锚点。
# 出处：AV-S §11（bit_rate 而非 qscale）+ §1.5 aac 去延迟 SNR 新数
# （32k->9.92 / 64k->10.81 / 128k->24.44 / 192k->29.96 / 256k->29.97 dB）。
# 未知项：纯正弦区分度有限，待多频复核；表中数值是锚点而非实测最优。
QUALITY_BIT_RATE_ANCHORS = {
    "aac": ((0.0, 32000), (0.25, 64000), (0.5, 128000),
            (0.75, 192000), (1.0, 256000)),
    "libopus": ((0.0, 16000), (0.25, 32000), (0.5, 64000),
                (0.75, 128000), (1.0, 256000)),
    "libmp3lame": ((0.0, 32000), (0.25, 64000), (0.5, 128000),
                   (0.75, 192000), (1.0, 320000)),
    "vorbis": ((0.0, 16000), (0.25, 32000), (0.5, 96000),
               (0.75, 160000), (1.0, 256000)),
}


# audio_codecs.FORMAT_TO_CODEC 未收录的本地映射（本票禁止改 audio_codecs.py）。
# fidelity 默认档 wav:pcm_f32le 是唯一 float32 比特级保真档，缺它不可用。
_LOCAL_CODECS = {"wav:pcm_f32le": "pcm_f32le"}


def _codec_for(fmt):
    """设计格式 -> 编码器名：先查本地补表，再委托 audio_codecs。"""
    if fmt in _LOCAL_CODECS:
        return _LOCAL_CODECS[fmt]
    return audio_codecs.codec_for_format(fmt)


def _encoder_available(codec):
    """编码器可用性：优先进程内快照；快照未收录（如 pcm_f32le）直探双证。"""
    info = audio_codecs.get_encoder_snapshot().get(codec)
    if info is None:
        info = audio_codecs.probe_codec(codec)
    return bool(info["encoder_available"])


def bit_rate_for_quality(codec, quality):
    """按锚点表返回单调递增的 bit_rate；codec 不在表内抛 ValueError。"""
    try:
        anchors = QUALITY_BIT_RATE_ANCHORS[codec]
    except KeyError:
        raise ValueError(
            f"no bit_rate anchor table for codec {codec!r}; "
            f"available: {sorted(QUALITY_BIT_RATE_ANCHORS)}"
        ) from None
    chosen = anchors[0][1]
    for threshold, bit_rate in anchors:
        if quality >= threshold:
            chosen = bit_rate
    return int(chosen)


def whitelist_for_mode(mode, include_legacy_formats=False):
    """mode -> 设计格式白名单（不含可用性过滤）。"""
    if mode == "fidelity":
        return FIDELITY_FORMATS
    if mode == "specified":
        formats = list(audio_codecs.TIER1_FORMATS)
        if include_legacy_formats:
            formats.extend(audio_codecs.LEGACY_FORMATS)
        return tuple(formats)
    raise ValueError(f"unknown mode {mode!r}; expected 'fidelity' or 'specified'")


def available_formats(mode, include_legacy_formats=False):
    """白名单 ∩ 编码器快照可用集（不可用者不进枚举）。"""
    result = []
    for fmt in whitelist_for_mode(mode, include_legacy_formats):
        codec = _codec_for(fmt)
        if _encoder_available(codec):
            result.append(fmt)
    return tuple(result)


def resolve_format(mode, requested, include_legacy_formats=False):
    """校验请求格式在白名单内且编码器可用，否则硬报错并列出可用集。

    返回已确认可用的设计格式字符串。禁静默换格式。
    """
    available = available_formats(mode, include_legacy_formats)
    if requested not in whitelist_for_mode(mode, include_legacy_formats):
        raise ValueError(
            f"format {requested!r} is not allowed in mode {mode!r}"
            + (" with include_legacy_formats=False" if mode == "specified" else "")
            + f"; available: {list(available)}"
        )
    if requested not in available:
        codec = _codec_for(requested)
        raise ValueError(
            f"encoding {codec!r} for format {requested!r} is unavailable in "
            f"this PyAV build; available formats in mode {mode!r}: "
            f"{list(available)}; install a PyAV build with this encoder or "
            f"request an available format (never silently substituted)"
        )
    return requested


def save_audio(audio, output_path, fmt, *, quality=1.0, metadata=None,
               mode="fidelity", include_legacy_formats=False):
    """把 AUDIO dict 编码写入 ``output_path``，返回部分 info 字段。

    ``audio`` 形如 ``{"waveform": (1, C, T) float, "sample_rate": int}``，
    首维恒 1（非 1 硬报错，不重采样/不降声道，回显输入原样）。

    返回键：``format_effective`` / ``quality_applied`` /
    ``effective_bit_rate`` / ``effective_compression_level`` /
    ``metadata_embedded`` / ``metadata_error``。任一异常删除半成品后原样抛出。
    """
    import av

    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError("audio must be {'waveform': (1, C, T) tensor, 'sample_rate': int}")
    waveform = audio["waveform"]
    shape = tuple(waveform.shape)
    if len(shape) != 3 or shape[0] != 1:
        raise ValueError(f"waveform must be batch-1 (1, C, T), got shape {shape}")
    sample_rate = int(audio["sample_rate"])
    channels = int(shape[1])
    layout = av_common.layout_for_channels(channels)

    arr = av_common.tensor_to_numpy_float32(waveform[0])  # (C, T) float32
    # 预处理前置：开文件之前查 NaN/Inf。除此之外禁止钳制/归一化/预缩放。
    audio_codecs.check_finite(arr)

    container_name, _, _ = fmt.partition(":")
    codec = _codec_for(fmt)
    muxer = audio_codecs.muxer_for_container(container_name)

    # 解码参考门（ENV-4）：开文件之前拒绝只读参考名单中的格式
    # （ogg:vorbis 的编码器在 av 19.x 为 experimental 不可编）。
    # 后端历史契约不按 mode 限制格式（白名单校验属节点层 resolve_format），
    # 故此处只拦截该名单，不收紧其他既有调用形态；不改变编码循环行为。
    if fmt in audio_codecs.DECODE_REFERENCE_FORMATS:
        raise ValueError(
            f"format {fmt!r} is decode-reference only, not a production "
            f"save format in this PyAV build (experimental encoder); "
            f"available: {list(available_formats(mode, include_legacy_formats))}"
        )

    # Opus 只在原生采样率打开（AV-S 实测 44100/32000 报 EINVAL）：
    # 不静默重采样，硬报错列出实际速率与允许集（v1 范围外）。
    if codec == "libopus" and sample_rate not in audio_codecs.OPUS_NATIVE_RATES:
        raise ValueError(
            f"opus requires a native sample rate; got {sample_rate}, allowed "
            f"{list(audio_codecs.OPUS_NATIVE_RATES)}; resampling is out of "
            f"scope for v1 (no silent resampling)"
        )

    # 编码器可用性校验也在开文件之前。
    if not _encoder_available(codec):
        available = sorted(
            name for name, info in audio_codecs.get_encoder_snapshot().items()
            if info["encoder_available"]
        )
        raise ValueError(
            f"encoding {codec!r} for format {fmt!r} is unavailable in this "
            f"PyAV build; encoders actually available: {available}; install "
            f"a PyAV build with this encoder or request another format "
            f"(never silently substituted)"
        )

    # quality 映射（声明见模块头）。无损档忽略 quality，有损档走锚点表。
    effective_bit_rate = None
    effective_compression_level = None
    quality_applied = False
    if codec == "flac":
        effective_compression_level = int(round(float(quality) * 8))
        quality_applied = True
    elif codec in QUALITY_BIT_RATE_ANCHORS:
        effective_bit_rate = bit_rate_for_quality(codec, float(quality))
        quality_applied = True

    output_created = False
    try:
        output = av.open(output_path, mode="w", format=muxer)
        output_created = True
        try:
            # META 尽力嵌入：失败只记原因，绝不整单失败。
            metadata_embedded = False
            metadata_error = None
            if metadata:
                try:
                    for key, value in metadata.items():
                        output.metadata[str(key)] = str(value)
                    metadata_embedded = True
                except Exception as exc:  # noqa: BLE001 - 嵌入为尽力而为
                    metadata_embedded = False
                    metadata_error = f"{type(exc).__name__}: {exc}"
            stream = output.add_stream(codec, rate=sample_rate, layout=layout)
            if effective_bit_rate is not None:
                stream.bit_rate = effective_bit_rate
            if effective_compression_level is not None:
                # PyAV 14.4.0 不暴露 compression_level 属性，走 AVOptions。
                stream.codec_context.options = {
                    "compression_level": str(effective_compression_level)
                }
            bits = _INT_BITS.get(codec)
            # 分块编码合并为 av_common.encode_audio_chunks（SP-2-B）：
            # audio 域显式传全部开关——pts 不设、float64 量化经
            # quantize_pcm 注入、单声道 packed flt、每块 frame 通道自查。
            # 整数档显式量化（rint + clip）；pcm_s24le 不在 _INT_BITS 内，
            # 走 flt 直喂（quantize_pcm 对 bits=24 有 guard）。
            av_common.encode_audio_chunks(
                output, stream, arr,
                sample_rate=sample_rate, channels=channels, layout=layout,
                chunk_samples=audio_codecs.AUDIO_CHUNK_SAMPLES,
                int_bits=bits, pts_mode="none", quantize="quantize_pcm",
                packed_mono=True, check_frame_channels=True,
                quantize_pcm=audio_codecs.quantize_pcm)
            # flush 恰好一次（编码器 flush 外置），再 close。
            for packet in stream.encode(None):
                output.mux(packet)
            output.close()
        except Exception:
            try:
                output.close()
            except Exception:  # noqa: BLE001 - 清理路径不掩盖原始异常
                pass
            raise
    except BaseException:
        if output_created and os.path.exists(output_path):
            try:
                os.remove(output_path)
            except OSError:
                pass
        raise

    return {
        "format_effective": fmt,
        "quality_applied": quality_applied,
        "effective_bit_rate": effective_bit_rate,
        "effective_compression_level": effective_compression_level,
        "metadata_embedded": metadata_embedded,
        "metadata_error": metadata_error,
    }
