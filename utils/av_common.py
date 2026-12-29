"""PyAV / 音频公共件单点（SP-2-A）。

五个 utils 文件（``audio_saver`` / ``video_saver`` / ``audio_codecs`` /
``audio_loader`` / ``video_probe``）原有的私有副本——layout 表与查表、
懒导入缓存、torch->numpy 桥接兜底、音频分块常量——迁移至此统一引用，
行为保持不变（唯一声明微差：桥接兜底捕获范围由 ``RuntimeError`` 扩至
``Exception``，见 ``tensor_to_numpy_float32``）。

SP-2-B 追加两件：单点分块编码器 ``encode_audio_chunks``（两域同构分块
循环合并，pts/packed/量化双分支参数化、flush 外置）与通用双证原语
``probe_codec_dual``（两域 ``probe_codec`` 的内层双证尝试，两域形制与
错误收集留在各自薄包装）。依赖方向单向：本模块不 import 任一域模块；
``quantize_pcm`` 经关键字参数注入（调用方传 ``audio_codecs.quantize_pcm``），
``"inline_float32"`` 分支在本模块内逐字内联。

懒导入纪律：本模块 import 时不得 import ``av``；首次 ``import_av`` 调用
时才导入并缓存。缓存为进程内单例，但路径直载下各加载器以不同模块名
载入本模块、为独立副本、各自独立缓存——单例口径只在单次直载的同一
模块实例内成立。
"""

import numpy as np

# 声道数 -> PyAV layout 名（>8 声道不在 v1 范围，硬报错而非猜测）。
LAYOUT_BY_CHANNELS = {
    1: "mono",
    2: "stereo",
    3: "2.1",
    4: "quad",
    5: "5.0",
    6: "5.1",
    7: "6.1",
    8: "7.1",
}

# 全格式等价分块（AV-S 定案：512–8192 及原生 frame_size 输出逐字节一致，
# 编码器内部缓冲拆分；分块常量取固定值，不按格式区分）。
AUDIO_CHUNK_SAMPLES = 4096

_av_module = None


def import_av(purpose):
    """首次调用时懒导入 PyAV 并缓存；缺失时抛含安装提示的 ImportError。

    ``purpose`` 为用途标识，逐字注入缺失文案（``audio codec probing`` /
    ``audio decoding`` / ``video probing`` / ``video codec probing``），
    与旧文案其余部分逐字一致；``video codec probing`` 为 SP-2-B 新增，
    供 ``video_codecs.probe_codec`` 经 ``probe_codec_dual`` 懒导入。
    """
    global _av_module
    if _av_module is None:
        try:
            import av
        except ImportError as exc:
            raise ImportError(
                "PyAV (av) is required for "
                f"{purpose} but is not installed; install the project's "
                "embedded environment (python_embeded) that bundles PyAV."
            ) from exc
        _av_module = av
    return _av_module


def layout_for_channels(channels, variant="audio"):
    """声道数 -> PyAV layout 名；非法声道数抛 ValueError。

    两版错误文案形态不同、须显式分支而非字符串拼接：
    - ``variant="audio"``：``{channels}`` 形式 + ``v1 supports 1-8 channels`` 段；
    - ``variant="video"``：``{channels!r}`` 形式 + ``for lossless audio`` 段，
      无 v1 段。
    """
    try:
        return LAYOUT_BY_CHANNELS[channels]
    except KeyError:
        layouts = sorted(LAYOUT_BY_CHANNELS)
        if variant == "audio":
            raise ValueError(
                f"unsupported channel count {channels}; v1 supports 1-8 "
                f"channels (layouts {layouts})"
            ) from None
        if variant == "video":
            raise ValueError(
                f"unsupported channel count {channels!r} for lossless audio "
                f"(layouts {layouts})"
            ) from None
        raise ValueError(f"unknown layout variant {variant!r}") from None


def tensor_to_numpy_float32(obj):
    """torch Tensor 或 ndarray -> float32 ndarray。

    有 ``detach`` 者先 ``detach().cpu()``；优先
    ``np.asarray(obj.numpy(), dtype=np.float32)``，桥接异常退
    ``np.asarray(obj.tolist(), dtype=np.float32)``；非 torch 输入直接
    ``np.asarray(obj, dtype=np.float32)`` 后 contiguous 化。返回值均为
    float32 ndarray。桥接兜底捕获 ``Exception``（由原 ``audio_saver``
    的 ``RuntimeError`` 扩宽，数据正确性保持方向，R1）。
    """
    if hasattr(obj, "detach"):  # torch Tensor
        obj = obj.detach().cpu()
        try:
            arr = np.asarray(obj.numpy(), dtype=np.float32)
        except Exception:  # noqa: BLE001 - 桥接失效退回 tolist() 保数据正确性
            arr = np.asarray(obj.tolist(), dtype=np.float32)
    else:
        arr = np.asarray(obj, dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def encode_audio_chunks(output, stream, arr, *, sample_rate, channels, layout,
                        chunk_samples=AUDIO_CHUNK_SAMPLES, int_bits=None,
                        pts_mode="none", quantize="quantize_pcm",
                        packed_mono=True, check_frame_channels=False,
                        quantize_pcm=None):
    """单点分块音频编码器（SP-2-B）：两域同构分块循环合并。

    ``arr`` 须为已剥 batch 维的 ``(C, T)`` float32 ndarray；``tensor_to_numpy_float32``
    与 ndim 校验由调用方负责（audio 域 ``save_audio`` / video 域
    ``_encode_lossless_audio`` 的既有校验原样留在调用方，函数内不重复）。
    每块 ``np.ascontiguousarray(arr[:, start:start + chunk_samples])``，
    每块 ``for packet in stream.encode(frame): output.mux(packet)``，
    每块 ``frame.sample_rate = sample_rate``。

    参数化维度（默认值逐字对齐 audio 域；两调用点须显式传全部开关，
    禁依赖默认值偷换域语义）：

    - ``pts_mode``：``"none"``（audio 域）不设 ``frame.pts``；``"start"``
      （video 域）``frame.pts = start``。
    - ``packed_mono``：``True``（audio 域）单声道 float 路径
      ``chunk.reshape(1, -1)`` + format ``flt``，多声道 ``fltp``；
      ``False``（video 域）单声道直接 chunk + ``flt``，多声道 ``fltp``。
    - ``int_bits``：``None`` 走 float 直喂；16/32 走整数量化，format 规则
      逐字保留（``s16``/``s32`` 单声道、``s16p``/``s32p`` 多声道）。
    - ``quantize``：仅在 ``int_bits is not None`` 时生效，``int_bits=None``
      时取任意值均合法、编码路径不读该开关（默认组合合法）。``"quantize_pcm"``
      调注入的 ``quantize_pcm`` 可调用对象（float64 中间，audio 域）；
      ``"inline_float32"`` 在本模块内逐字内联 float32 rint/clip（video 域，
      与旧 ``video_saver.py`` 内联路径逐值一致、32 位档 ``x >= 1.0`` 时
      上界不可表征于 float32 致回绕——此为两域量化路径真实分歧点，
      不得共用一个量化实现）。
    - ``quantize_pcm``：仅 ``quantize="quantize_pcm"`` 且
      ``int_bits is not None`` 时必填，缺失抛 ``ValueError``。本模块不
      import ``audio_codecs``（依赖单向），调用方传
      ``audio_codecs.quantize_pcm``；``"inline_float32"`` 分支不读该参数。
    - ``check_frame_channels``：``True``（audio 域）时每块 frame 构造后、
      encode 前自查 ``len(frame.layout.channels) != channels`` 硬报错
      （现行位置逐字保真）；``False``（video 域）不自查。

    flush 外置：本函数不 flush、不 close——返回后由调用方按既有位置
    ``stream.encode(None)`` 恰好一次（audio 域 ``save_audio`` 内；
    video 域 ``_lossless_encode_save`` 内先视频后音频）。签名不带 flush
    参数，函数内禁 ``encode(None)``。

    ``av`` 在本函数内惰性导入（模块 import 时不拉起 PyAV）；``int_bits``
    与 ``pts_mode`` / ``quantize`` 的非法组合抛 ``ValueError``。
    """
    if pts_mode not in ("none", "start"):
        raise ValueError(f"pts_mode must be 'none' or 'start', got {pts_mode!r}")
    if quantize not in ("quantize_pcm", "inline_float32"):
        raise ValueError(
            f"quantize must be 'quantize_pcm' or 'inline_float32', got {quantize!r}")
    if int_bits is not None and int_bits not in (16, 32):
        raise ValueError(f"int_bits must be None, 16 or 32, got {int_bits!r}")
    if int_bits is not None and quantize == "quantize_pcm" and quantize_pcm is None:
        raise ValueError(
            "quantize_pcm callable is required when quantize='quantize_pcm' "
            "and int_bits is not None (inject audio_codecs.quantize_pcm)")

    import av

    for start in range(0, arr.shape[1], chunk_samples):
        chunk = np.ascontiguousarray(arr[:, start:start + chunk_samples])
        if int_bits is not None:
            if quantize == "quantize_pcm":
                # float64 中间量化（audio 域既有 audio_codecs.quantize_pcm
                # 本体，注入后逐值一致）。
                quantized = quantize_pcm(chunk, int_bits)
            else:
                # 内联 float32 rint/clip（video 域旧 video_saver.py:665-667
                # 逐字内联，不经 float64 中间）。
                scale = float(2 ** (int_bits - 1))
                quantized = np.rint(chunk * scale)
                quantized = np.clip(quantized, -scale, scale - 1).astype(
                    np.int16 if int_bits == 16 else np.int32)
            fmt_name = "s16" if int_bits == 16 else "s32"
            frame_format = fmt_name if channels == 1 else f"{fmt_name}p"
            frame = av.AudioFrame.from_ndarray(
                quantized, format=frame_format, layout=layout)
        else:
            if packed_mono and channels == 1:
                packed = chunk.reshape(1, -1)
                frame = av.AudioFrame.from_ndarray(
                    packed, format="flt", layout=layout)
            else:
                frame = av.AudioFrame.from_ndarray(
                    chunk, format="flt" if channels == 1 else "fltp",
                    layout=layout)
        if check_frame_channels and len(frame.layout.channels) != channels:
            raise ValueError(
                f"frame channel mismatch: layout {layout!r} expects "
                f"{channels} channels, frame reports "
                f"{len(frame.layout.channels)}"
            )
        frame.sample_rate = sample_rate
        if pts_mode == "start":
            frame.pts = start
        for packet in stream.encode(frame):
            output.mux(packet)
    return None


def probe_codec_dual(name, expected_type, purpose):
    """通用双证探测原语（SP-2-B）：``av.Codec(name, 'w'|'r')`` 双证 + type 门。

    返回 ``[(mode, ok, type_or_None, error_str_or_None), ...]``，顺序
    ``w``、``r``；每次 ``av.Codec(name, mode)`` try/except。返回契约
    钉死（两域薄包装据此逐字复现各自形制与文案）：

    - type 门失败：``ok=False``、``type_or_None`` 返回实测 ``codec.type``、
      ``error_str_or_None=None``（不丢弃实测 type，薄包装自行组装文案）。
    - 异常：``ok=False``、``type_or_None=None``、
      ``error_str_or_None`` 为 ``f"{type(exc).__name__}: {exc}"``。
    - 成功且 type 命中：``ok=True``、``type_or_None`` 为实测 ``codec.type``、
      ``error_str_or_None=None``。

    经 ``import_av(purpose)`` 懒导入（purpose 逐字注入缺失文案，如
    ``"audio codec probing"`` / ``"video codec probing"``）。本原语只返
    逐方向事实，不组装结果字典、不丢弃任一方向事实——错误收集与结果
    组装留在各域薄包装（audio 域 ``errors`` dict 两方向各自保留；
    video 域单值 ``error`` 后者覆盖前者顺序须由薄包装逐字保留）。
    """
    av = import_av(purpose)
    facts = []
    for mode in ("w", "r"):
        try:
            codec = av.Codec(name, mode)
            if codec.type != expected_type:
                facts.append((mode, False, codec.type, None))
            else:
                facts.append((mode, True, codec.type, None))
        except Exception as exc:  # noqa: BLE001 - 探测面：任何失败都如实登记
            facts.append((mode, False, None, f"{type(exc).__name__}: {exc}"))
    return facts
