"""音频编解码能力探测与量化/消毒辅助（AV-1 地基，供 AV-3 SaveAudio 共用）。

懒导入纪律：本模块 import 时不得 import ``av``（启动期探测禁止）。
首次调用探测函数时才导入 PyAV 并缓存；缺编码器记一条 warning（模块级去重）。

快照方法（AV-S 实测定案）：PyAV 14.4.0 没有 ``av.audio_codecs_available``
等属性，且 ``av.library_versions()`` 是 dict 属性而非函数——可用性一律以
``av.Codec(name, 'w')`` / ``av.Codec(name, 'r')`` 双证 try/except 为准。

flush 纪律（钉死，供 AV-3 编码循环引用）：
编完所有分块 -> ``stream.encode(None)`` 恰好一次并 mux 其全部包 -> ``close()``。
不 flush 时尾部静默截断（AV-S 实测：flac 解回 41472/44100、libmp3lame 39215/44100）。
"""

import os
import warnings

import numpy as np

try:  # 生产包内相对导入
    from . import av_common
except ImportError:  # 测试以文件路径直接加载本模块时的回退（新增，非延伸）
    import importlib.util as _ilu

    _spec = _ilu.spec_from_file_location(
        "_audio_codecs_av_common",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "av_common.py"),
    )
    av_common = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(av_common)

# Tier1 精选 7 种（v2 §3；ENV-4 由八项减七项：ogg:vorbis 移出保存面）。
# 格式形制 ``容器:编解码器``。
TIER1_FORMATS = (
    "wav:pcm_s16le",
    "wav:pcm_s24le",
    "flac:flac",
    "mp3:mp3",
    "ogg:opus",
    "m4a:aac",
    "m4a:alac",
)

# 解码参考名单（非可编码承诺）：ogg:vorbis 在 av 19.x 的 vorbis 编码器
# 被标记 experimental，PyAV 公开 API 无 strict 解锁路径（ENV-2 (c) 九形态
# 实测全失败），故自 ENV-4 起从生产保存枚举（TIER1_FORMATS）移除。
# 本常量只供解码侧诊断/测试引用：HjhLoadAudio 继续可读 .ogg/vorbis
# 文件；FORMAT_TO_CODEC 与快照探测表仍收录其编码器名以支持解码诊断，
# 但不得再经由 TIER1_FORMATS 进入 audio_saver.available_formats()。
DECODE_REFERENCE_FORMATS = ("ogg:vorbis",)

# legacy 受控开关清单（默认关闭，仅 specified 生效）——20 种音频三段式表
# （FREE_AUDIO_FORMATS + COMMON_AUDIO_FORMATS）扣除 Tier1 后余下 12 种。
LEGACY_FORMATS = (
    "ape:ape",
    "gsm:gsm",
    "mp2:mp2",
    "nut:pcm_s16le",
    "nut:pcm_s24le",
    "nut:pcm_s32le",
    "wav:pcm_s32le",
    "wv:wavpack",
    "mp4:aac",
    "3gp:amr-nb",
    "3gp:amr-wb",
    "ts:aac_latm",
)

# 设计格式 -> PyAV 编码器名。mp3 统一 libmp3lame（AV-S 实测与原生 mp3 名逐字节等价，
# 且 libmp3lame 仅有 writer、reader 报 UnknownCodecError 属预期）。
# 快照收录但不属于 Tier1 / legacy 两张清单的设计格式：
# wav:pcm_f32le 是 fidelity 默认档（唯一 float32 比特级保真档），须进入快照。
SNAPSHOT_EXTRA_FORMATS = ("wav:pcm_f32le",)

FORMAT_TO_CODEC = {
    "wav:pcm_f32le": "pcm_f32le",
    "wav:pcm_s16le": "pcm_s16le",
    "wav:pcm_s24le": "pcm_s24le",
    "wav:pcm_s32le": "pcm_s32le",
    "flac:flac": "flac",
    "mp3:mp3": "libmp3lame",
    "mp2:mp2": "mp2",
    "ogg:opus": "libopus",
    "ogg:vorbis": "vorbis",
    "m4a:aac": "aac",
    "m4a:alac": "alac",
    "mp4:aac": "aac",
    "ape:ape": "ape",
    "gsm:gsm": "gsm",
    "nut:pcm_s16le": "pcm_s16le",
    "nut:pcm_s24le": "pcm_s24le",
    "nut:pcm_s32le": "pcm_s32le",
    "wv:wavpack": "wavpack",
    "3gp:amr-nb": "amr_nb",
    "3gp:amr-wb": "amr_wb",
    "ts:aac_latm": "aac_latm",
}

# 设计容器 -> PyAV muxer 名。m4a 写入必须用 ``ipod``（format='m4a' 非法，
# 报 "Could not determine output format"；.m4a 后缀推断即 ipod）。
CONTAINER_MUXERS = {"m4a": "ipod"}

# 全格式等价分块单点已迁至 av_common，此处再导出保既有消费面
# （tests/test_audio_codecs.py 断言 ac.AUDIO_CHUNK_SAMPLES == 4096）。
AUDIO_CHUNK_SAMPLES = av_common.AUDIO_CHUNK_SAMPLES

# AAC 解码事实登记（供 AV-3 解码对齐引用）：AAC 有 1024 样本前导延迟，
# 解码总长 = 输入 + 1980（延迟 + 尾填充），统计误差前必须去延迟对齐。
AAC_DECODE_DELAY_SAMPLES = 1024

# Opus 只在原生采样率打开编码器（44100/32000 报 avcodec_open2 EINVAL）。
OPUS_NATIVE_RATES = (8000, 12000, 16000, 24000, 48000)

_encoder_snapshot_cache = None
_snapshot_warning_emitted = False


def probe_codec(name):
    """以 ``av.Codec(name, 'w')`` / ``('r')`` 双证探测单个编解码器。

    返回 ``{"name", "encoder_available", "decoder_available", "errors"}``；
    任一方向 UnknownCodecError 等异常都记为不可用并保留原文，不抛错。
    双证与 type 门经 ``av_common.probe_codec_dual`` 通用原语执行；本薄
    包装只组装 audio 域形制——``errors`` dict 两方向各自保留、type 门
    文案逐字保留（``f"not an audio codec (type={codec.type})"``）。
    """
    result = {"name": name, "encoder_available": False,
              "decoder_available": False, "errors": {}}
    for mode, ok, codec_type, error in av_common.probe_codec_dual(
            name, "audio", "audio codec probing"):
        if ok:
            result["encoder_available" if mode == "w" else "decoder_available"] = True
        elif error is not None:
            result["errors"][mode] = error
        else:  # type 门失败：error 为 None、codec_type 为实测 type
            result["errors"][mode] = f"not an audio codec (type={codec_type})"
    return result


def snapshot_encoders(names):
    """对 ``names`` 逐一双证，返回 ``{name: probe_codec(...) }``。"""
    return {name: probe_codec(name) for name in names}


def get_encoder_snapshot():
    """进程内缓存的 Tier1 + legacy 编解码器快照（首次调用填充）。

    若有编码器缺失，发出一条去重 warning（含缺失清单），不抛错——
    调用时的硬报错由具体节点在开文件前校验（禁止静默换格式）。
    """
    global _encoder_snapshot_cache, _snapshot_warning_emitted
    if _encoder_snapshot_cache is None:
        codec_names = []
        for fmt in TIER1_FORMATS + LEGACY_FORMATS + SNAPSHOT_EXTRA_FORMATS \
                + DECODE_REFERENCE_FORMATS:
            codec = FORMAT_TO_CODEC.get(fmt)
            if codec and codec not in codec_names:
                codec_names.append(codec)
        _encoder_snapshot_cache = snapshot_encoders(codec_names)
        missing = [n for n, info in _encoder_snapshot_cache.items()
                   if not info["encoder_available"]]
        if missing and not _snapshot_warning_emitted:
            _snapshot_warning_emitted = True
            warnings.warn(
                "audio encoders unavailable in this PyAV build: "
                + ", ".join(missing)
                + " (formats using them must be rejected at call time, "
                  "never silently substituted)",
                stacklevel=2,
            )
    return _encoder_snapshot_cache


def codec_for_format(fmt):
    """设计格式 ``容器:编解码器`` -> PyAV 编码器名；未知格式抛 ValueError。"""
    try:
        return FORMAT_TO_CODEC[fmt]
    except KeyError:
        raise ValueError(f"unknown audio format: {fmt!r}") from None


def muxer_for_container(container):
    """设计容器 -> PyAV muxer 名（m4a -> ipod，其余同名）。"""
    return CONTAINER_MUXERS.get(container, container)


def quantize_pcm(x, bits):
    """把 float 数组量化为 ``bits`` 位有符号整数数组。

    定义：``rint(x * 2**(bits-1))`` 后 clip 至 ``[-2**(bits-1), 2**(bits-1)-1]``，
    故 -1.0 映射到最小负值（如 int16 的 -32768）、1.0 映射到最大正值。
    仅支持 16/32 位整数直喂路径；24 位拒绝——AV-S §7 钉死 pcm_s24le 只许走
    flt 输入，整数直喂会缩 256 倍，故经本函数显式 guard 拒绝（须改走 flt）。
    本函数不做 |x|>1 预缩放语义之外的处理；clip 仅是量化范围定义。
    """
    if bits == 24:
        raise ValueError(
            "pcm_s24le must be fed via flt input only (integer direct feed "
            "shrinks by 256x); quantize_pcm refuses bits=24"
        )
    if bits not in (16, 32):
        raise ValueError(f"quantize_pcm supports bits 16 or 32 only, got {bits!r}")
    scale = float(2 ** (bits - 1))
    dtype = np.int16 if bits == 16 else np.int32
    quantized = np.rint(np.asarray(x, dtype=np.float64) * scale)
    return np.clip(quantized, -scale, scale - 1).astype(dtype)


def library_versions():
    """返回结构化 FFmpeg 库版本信息，供下游版本门使用。

    注意：``av.library_versions`` 在 PyAV 14.4.0 是 **dict 属性**而非函数，
    绝不可当函数调用（``av.library_versions()`` 抛
    ``TypeError: 'dict' object is not callable``）。本访问器以属性读取并
    复制为普通 dict，键如 ``libavcodec`` / ``libavformat`` / ``libavutil``，
    值保留原始 ``(major, minor, micro)`` 元组形态。
    """
    av = av_common.import_av("audio codec probing")
    versions = getattr(av, "library_versions", None)
    if not isinstance(versions, dict):
        raise RuntimeError(
            f"unexpected av.library_versions type in this build: {type(versions)!r}"
        )
    return dict(versions)


def check_finite(x):
    """含 NaN/Inf 直接抛 ValueError；有限值原样放行（返回输入本身）。

    决策者拍板口径：预处理只做 NaN/Inf 硬报错——不替换、不裁剪、不静默清洗、
    不归一化、不预缩放 |x|>1（直喂 float 与官方 _ui.py 一致）。理由见 AV-S §3：
    除 aac 外编码器对 NaN/Inf 静默放行/清洗，无法依赖其兜底。
    """
    arr = np.asarray(x)
    if not np.issubdtype(arr.dtype, np.floating):
        return x
    if not np.isfinite(arr).all():
        bad = int((~np.isfinite(arr)).sum())
        raise ValueError(
            f"non-finite values detected ({bad} samples): NaN/Inf must be "
            "fixed upstream; encoding does not sanitize them"
        )
    return x
