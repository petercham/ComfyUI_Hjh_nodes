"""视频保存薄适配（AV-5）：门禁 + 映射表 + 保存委托。

本模块是纯逻辑层：不展开帧、不做任何像素级处理，只做

1. format 矩阵声明校验（specified / fidelity 共用白名单）；
2. fidelity reuse 门：源探测比对不一致硬报错，绝不自动转码；
3. specified HDR 门：拒绝把 SDR 数据贴 HDR 元数据；
4. quality -> CRF 单调映射、preset/bit_depth/color_space 透传映射；
5. 委托 VIDEO 代理的 ``save_to``（真实宿主路径）；宿主不可用时 fidelity
   走逐包流复制直通、specified 明确报错——不许编造帧。

格式形制 ``容器:视频编解码器:音频编解码器``（如 ``mp4:h264:aac``）。
矩阵按容器限定的 codec 集生成：容器 {mp4, mkv, webm, mov} × 按容器
允许的视频编解码器（mp4: h264/av1、mkv: h264/av1/prores、webm 仅 av1、
mov 仅 prores），音频轨随容器：webm -> opus，其余 -> aac（上游
save_to 写死同款规则）。矩阵外字符串
（vp9 / hevc / flac 音轨 / pcm 音轨 / mkv:ffv1:* 等）在开文件之前硬报错，
指明归属 AV-H 或后续票，禁静默映射。

quality 映射（R2 纪律：票内先声明再实现）：线性插值 ``51 -> 16``，
``crf = round(51 - 35 * quality)``；quality 越高 CRF 越低（单调）。
仅 specified 生效；fidelity 下 quality 忽略并在 info 声明
``quality_applied=false``。依据 v6 §⑤ 字段表与 R2 口径建议值。
"""

import os

try:  # 生产包内相对导入
    from . import audio_codecs, video_codecs, video_probe, av_common
except ImportError:  # 测试以文件路径直接加载本模块时的回退
    import importlib.util as _ilu

    def _load_sibling(name, filename):
        spec = _ilu.spec_from_file_location(
            name, os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
        )
        module = _ilu.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    video_probe = _load_sibling("_video_saver_video_probe", "video_probe.py")
    video_codecs = _load_sibling("_video_saver_video_codecs", "video_codecs.py")
    audio_codecs = _load_sibling("_video_saver_audio_codecs", "audio_codecs.py")
    av_common = _load_sibling("_video_saver_av_common", "av_common.py")


# specified / fidelity 共用的格式矩阵（容器 x 视频编解码器 x 固定音频轨）。
CONTAINERS = ("mp4", "mkv", "webm", "mov")
VIDEO_CODECS = ("h264", "av1", "prores")
AUDIO_BY_CONTAINER = {"mp4": "aac", "mkv": "aac", "webm": "opus", "mov": "aac"}

# 容器 -> 显式允许的视频编解码器集（官方 v0.50.0 同款：webm 仅 av1、
# mov 仅 prores）；FORMAT_MATRIX 由此生成，禁笛卡尔积放行非法配对。
_CODECS_BY_CONTAINER = {
    "mp4": ("h264", "av1"),
    "mkv": ("h264", "av1", "prores"),
    "webm": ("av1",),
    "mov": ("prores",),
}

FORMAT_MATRIX = tuple(
    f"{container}:{codec}:{AUDIO_BY_CONTAINER[container]}"
    for container in CONTAINERS
    for codec in _CODECS_BY_CONTAINER[container]
)

DEFAULT_FORMAT = "mp4:h264:aac"

# 无损格式矩阵（AV-H，钉版 av==14.4.0 首道门逐项复验通过，无收缩）：
# 只在 mode="fidelity" 合法；第三段音轨由编码循环自管（上游 aac/opus
# 硬编码不适用），样本率/声道原样保持。pix_fmt 不入矩阵，由输入创建期
# bit_depth/alpha 派生（见 _lossless_encode_save）。avi 全排除（首道门坐实
# rgb24->bgr24 通道偷换、10-bit->rgb555le 有损改写）；utvideo 排除
# （matroska 不支持，avi/nut 仅建流未验往返）。
LOSSLESS_AUDIO_TRACKS = ("flac", "pcm_s16le", "pcm_s24le", "pcm_s32le", "none")
LOSSLESS_FORMAT_MATRIX = tuple(
    f"{container}:{codec}:{track}"
    for container in ("mkv", "nut")
    for codec in ("ffv1", "rawvideo")
    for track in LOSSLESS_AUDIO_TRACKS
)

# quality -> CRF 线性锚点（quality 0 -> 51，quality 1 -> 16，round 取整）。
QUALITY_CRF_ANCHORS = ((0.0, 51), (1.0, 16))

# 请求容器 -> PyAV 写入 muxer 名（mkv 的 muxer 名为 matroska，
# 直接传 'mkv' 报 "no container format 'mkv'"）。
_MUXER_BY_CONTAINER = {"mp4": "mp4", "mkv": "matroska", "webm": "webm", "mov": "mov"}

# 请求容器 -> 探针 container_format 中可接受的 demuxer 名称 token。
# FFmpeg 探针返回的是 demuxer 名（如 matroska,webm），非文件扩展名。
_CONTAINER_PROBE_TOKENS = {
    "mp4": {"mp4", "mov"},
    "mkv": {"matroska"},
    "webm": {"webm", "matroska,webm"},
    # iso 家族共名：mp4 与 mov 文件回读同一 demuxer token 集，无法仅凭
    # 容器 token 区分；正确性由 codec 别名兜底（mov 只许 prores、mp4 不许
    # prores，见 D4）。
    "mov": {"mov", "mp4"},
}

# 请求视频编解码器 -> 源探测可能出现的编码器名集合（reuse 比对用）。
_PROBE_CODEC_ALIASES = {
    "h264": {"h264", "libx264"},
    "av1": {"av1", "libsvtav1", "av1_nvenc", "av1_qsv"},
    "prores": {"prores", "prores_ks"},
}

HDR_COLOR_SPACES = ("HDR", "HDR PQ")


def crf_for_quality(quality):
    """quality(float 0..1) -> CRF(int)，线性插值 round 取整，单调递减。"""
    q = min(1.0, max(0.0, float(quality)))
    return int(round(QUALITY_CRF_ANCHORS[0][1]
                     + (QUALITY_CRF_ANCHORS[1][1] - QUALITY_CRF_ANCHORS[0][1]) * q))


def parse_format(fmt):
    """``容器:视频编解码器:音频编解码器`` 解析 + **委托**矩阵校验。

    返回 ``(container, video_codec, audio_codec)``。无损格式不在本函数
    射程内（用 ``classify_format`` 路由）；hevc/vp9 硬报错并注明双重定案：
    专利池授权成本 + 本构建无软件编码器（hevc 仅 d3d12va 硬件、libx265
    缺失，AV-S §8 实测）。
    """
    parts = str(fmt).split(":")
    if len(parts) != 3:
        raise ValueError(
            f"invalid video format {fmt!r}: expected 'container:video:audio' "
            f"e.g. 'mp4:h264:aac'; delegate matrix: {list(FORMAT_MATRIX)}; "
            f"lossless matrix (fidelity only): {list(LOSSLESS_FORMAT_MATRIX)}"
        )
    container, video_codec, audio_codec = (part.strip() for part in parts)
    if container not in CONTAINERS:
        raise ValueError(
            f"unsupported video container {container!r} in format {fmt!r}; "
            f"delegate containers: {list(CONTAINERS)}; lossless containers: "
            f"mkv/nut ({list(LOSSLESS_FORMAT_MATRIX)}); avi is excluded "
            f"(lossy pix_fmt rewriting proven in AV-H gate)"
        )
    if video_codec in ("ffv1", "rawvideo"):
        raise ValueError(
            f"lossless format {fmt!r} belongs to the fidelity-only lossless "
            f"encoding loop, not the save_to delegation path; allowed "
            f"lossless matrix: {list(LOSSLESS_FORMAT_MATRIX)}"
        )
    if video_codec not in VIDEO_CODECS:
        raise ValueError(
            f"unsupported video codec {video_codec!r} in format {fmt!r}; "
            f"delegate codecs: {list(VIDEO_CODECS)}; hevc/vp9 are rejected "
            f"on dual grounds: patent-pool licensing cost and no software "
            f"encoder in this build (hevc only d3d12va hardware, libx265 "
            f"absent — AV-S item 8)"
        )
    expected_audio = AUDIO_BY_CONTAINER[container]
    if audio_codec != expected_audio:
        raise ValueError(
            f"format {fmt!r} has audio codec {audio_codec!r}, but container "
            f"{container!r} requires {expected_audio!r} (webm->opus, "
            f"mp4/mkv/mov->aac); flac/pcm audio tracks belong to the lossless "
            f"matrix (fidelity only): {list(LOSSLESS_FORMAT_MATRIX)}"
        )
    # 配对校验（音频归属先行，避免 webm:h264:aac 误报为配对问题）：
    # 音轨合法后仍须确认该容器允许此视频编解码器（如 mp4:prores:aac、
    # webm:prores:opus、webm:h264:opus）。
    if video_codec not in _CODECS_BY_CONTAINER[container]:
        raise ValueError(
            f"unsupported video codec {video_codec!r} for container "
            f"{container!r} in format {fmt!r}; container {container!r} "
            f"allows codecs: {list(_CODECS_BY_CONTAINER[container])}"
        )
    return container, video_codec, audio_codec


def classify_format(fmt):
    """格式路由：返回 ``("delegate", (container, video_codec, audio_codec))``
    或 ``("lossless", (container, video_codec, audio_track))``。

    无损矩阵优先命中；其余走委托矩阵校验。两者互斥——无损格式结构上
    不可能落入 ``save_to`` 委托分支。
    """
    if str(fmt) in LOSSLESS_FORMAT_MATRIX:
        container, video_codec, audio_track = (part.strip()
                                               for part in str(fmt).split(":"))
        return "lossless", (container, video_codec, audio_track)
    return "delegate", parse_format(fmt)


def validate_mode_fields(mode, bit_depth, color_space, preset):
    """mode 合法性 + fidelity 专属字段非 auto 硬报错。"""
    if mode not in ("fidelity", "specified"):
        raise ValueError(f"unknown mode {mode!r}; expected 'fidelity' or 'specified'")
    if mode == "fidelity":
        offenders = [
            name for name, value in (
                ("bit_depth", bit_depth), ("color_space", color_space),
                ("preset", preset),
            ) if value != "auto"
        ]
        if offenders:
            raise ValueError(
                f"fidelity mode is reuse-only: {', '.join(offenders)} must be "
                f"'auto' (requested values would force transcoding); use "
                f"specified mode for explicit bit_depth/color_space/preset"
            )


def extract_source_path(video):
    """从 VIDEO 代理取出源路径：有 get_stream_source 时调用它；
    否则取代理的 source_path 属性。返回 str 路径或 None（非文件型）。"""
    getter = getattr(video, "get_stream_source", None)
    if callable(getter):
        try:
            source = getter()
        except Exception:  # noqa: BLE001 - 取源失败按非文件型处理
            return None
        return source if isinstance(source, str) else None
    attr = getattr(video, "source_path", None)
    return attr if isinstance(attr, str) else None


def check_reuse_gate(source_path, fmt):
    """fidelity reuse 门：探源并比对请求容器 + 视频编解码器。

    一致返回 probe 字典；不一致抛 ValueError，文案含源端
    （容器/codec/bit_depth）与请求端两套值并指示改走 specified。
    非文件型输入（source_path 为 None）硬报错指明须文件型输入。
    """
    if not isinstance(source_path, str):
        raise ValueError(
            "fidelity mode requires a file-backed video input (reuse-only); "
            "the given input has no local file source; use specified mode "
            "for non-file inputs"
        )
    container, video_codec, _ = parse_format(fmt)
    probe = video_probe.probe_video(source_path)
    source_tokens = {
        token.strip() for token in str(probe["container_format"] or "").split(",")
    }
    container_ok = bool(source_tokens & _CONTAINER_PROBE_TOKENS.get(container, set()))
    codec_ok = probe["video_codec"] in _PROBE_CODEC_ALIASES.get(video_codec, set())
    if not container_ok or not codec_ok:
        raise ValueError(
            f"fidelity reuse gate rejected: source is "
            f"container={probe['container_format']!r}, "
            f"codec={probe['video_codec']!r}, bit_depth={probe['bit_depth']!r} "
            f"but requested format {fmt!r} requires container={container!r}, "
            f"video_codec={video_codec!r}; fidelity never transcodes — "
            f"switch to specified mode to re-encode"
        )
    return probe


def check_hdr_gate(probe, color_space):
    """specified HDR 门：请求 HDR/HDR PQ 时源必须 bit_depth==10。

    返回 hdr_gate 声明：None（门未触发）、``"full"``（位深 10 且
    color_trc 可读）、``"bit_depth_only"``（位深 10 但 color_trc 缺失，
    如实降级放行）。bit_depth != 10 一律硬报错拒绝贴 HDR 元数据。
    """
    if color_space not in HDR_COLOR_SPACES:
        return None
    bit_depth = probe.get("bit_depth") if probe else None
    if bit_depth != 10:
        raise ValueError(
            f"HDR gate rejected: requested color_space={color_space!r} but "
            f"source bit_depth={bit_depth!r} (must be 10); refusing to stamp "
            f"HDR metadata onto SDR data"
        )
    if probe.get("color_trc") is None:
        return "bit_depth_only"
    return "full"


def _verify_first_frame_decodable(path):
    """保存后回探（VID-A2）：打开容器并实际解码视频流第一帧。

    判据必须是解码成功——不得以头标签（pix_fmt/profile/bit_depth）或
    ``probe_video`` 字段为准：本构建外来包 mux 损坏 SPS 时头参数仍全部
    透传正确而内容不可解。打开失败、无视频流、首帧解码异常（或解码器
    未产出任何帧）任一情形均判失败，返回 ``False``；仅一次首帧解码，
    不全量解码。本函数不抛异常，失败一律收敛为 ``False``，由调用方
    删件并抛 ``RuntimeError``。只读打开，不写文件。
    """
    try:
        import av

        with av.open(path) as container:
            video_streams = [s for s in container.streams
                             if isinstance(s, av.VideoStream)]
            if not video_streams:
                return False
            for _frame in container.decode(video=video_streams[0].index):
                return True  # 首帧解码成功即通过
            return False  # 解码器未产出任何帧
    except Exception:  # noqa: BLE001 - 回探失败统一收敛为 False
        return False


def _stream_copy_save(source_path, output_path, container, *, metadata):
    """降级宿主下的 fidelity 直通：逐包流复制 mux，不做帧级处理。

    仅在代理无 save_to 方法时使用；reuse 门已确认源含请求容器，
    输出以请求容器名开 muxer（源容器名可能是复合名如 mov,mp4...，
    不能直接作写入格式；mkv 的 muxer 名为 matroska）。建出流手动
    透传头参数：视频 ``rate=<源 average_rate 的 Rational>`` +
    width/height/pix_fmt/time_base/extradata 赋值，音频
    ``rate+layout`` 建流 + sample_rate 赋值；mux 前重指
    ``packet.stream`` 到出流。字幕等其余流仅按编解码器名建流。

    已知限制（PyAV 14.4.0 十余种形态实证）：外来包 mux 时其
    extradata 转换会损坏 SPS 首字节（NAL 类型 7->6，avcC 字节级
    对比取证），重探时 pix_fmt/profile/bit_depth 读回为 None，
    且 ``add_stream_from_template`` 在 matroska 上还会把帧率写成
    1000，故不用模板法；width/height/frame_rate/sample_rate/
    channels 等头参数经手动透传不受影响。真实宿主 save_to 复用
    路径走 ComfyUI 原生复制不受此限。
    写出完成后执行保存后回探（``_verify_first_frame_decodable``）：
    首帧不可解即删半成品并抛 ``RuntimeError``（VID-A2），宁可显式
    失败，不交付不可解文件。返回 (metadata_embedded, metadata_error)。
    """
    import av

    with av.open(source_path) as input_container:
        embedded, error = False, None
        with av.open(output_path, mode="w",
                     format=_MUXER_BY_CONTAINER.get(container, container)) as output:
            if metadata:
                try:
                    for key, value in metadata.items():
                        output.metadata[str(key)] = str(value)
                    embedded = True
                except Exception as exc:  # noqa: BLE001 - 尽力嵌入
                    embedded, error = False, f"{type(exc).__name__}: {exc}"
            stream_map = {}
            for stream in input_container.streams:
                # 手动建流并透传头参数（实测形态见 docstring）：
                # 视频 rate 传源 average_rate 的 Rational 对象（float 会报错，
                # 整型与 Rational 可用）；音频 rate+layout 建流。
                if isinstance(stream, av.VideoStream):
                    kwargs = {}
                    if stream.average_rate:
                        kwargs["rate"] = stream.average_rate
                    out_stream = output.add_stream(
                        stream.codec_context.name, **kwargs)
                    out_stream.width = stream.width
                    out_stream.height = stream.height
                    out_stream.pix_fmt = stream.pix_fmt
                    try:
                        out_stream.time_base = stream.time_base
                    except Exception:  # noqa: BLE001 - 本构建可复制源对象
                        pass
                    try:
                        out_stream.codec_context.extradata = (
                            stream.codec_context.extradata)
                    except Exception:  # noqa: BLE001 - 无 extradata 则跳过
                        pass
                elif isinstance(stream, av.AudioStream):
                    kwargs = {"rate": stream.sample_rate}
                    try:
                        kwargs["layout"] = stream.layout
                    except Exception:  # noqa: BLE001 - layout 不可读则省略
                        pass
                    out_stream = output.add_stream(
                        stream.codec_context.name, **kwargs)
                    out_stream.sample_rate = stream.sample_rate
                else:  # 字幕等其余流类型保持现有行为：仅按编解码器名建流
                    out_stream = output.add_stream(stream.codec_context.name)
                stream_map[stream.index] = out_stream
            for packet in input_container.demux():
                out_stream = stream_map.get(packet.stream.index)
                if out_stream is not None and packet.size:
                    packet.stream = out_stream
                    output.mux(packet)
    # 保存后回探（VID-A2）：写出块正常退出后、返回之前实际解码首帧
    # 验证产物可解性；回探失败删半成品并硬报错。回探通过时行为与
    # 返回值完全不变。回探内部异常亦收敛为同一硬失败，不泄漏原始
    # 异常类型给上层。
    try:
        verified = _verify_first_frame_decodable(output_path)
    except Exception:  # noqa: BLE001 - 回探异常收敛为统一硬失败
        verified = False
    if not verified:
        try:
            os.remove(output_path)
        except OSError:
            pass
        raise RuntimeError(
            "流复制产物回探失败（疑似 PyAV 外来包 mux extradata 损坏）、"
            "已删除半成品、建议走宿主 save_to 路径或 specified 重编码"
        )
    return embedded, error


def _lossless_encode_save(video, output_path, parsed, *, metadata=None):
    """无损编码循环（AV-H）：逐帧取自 tensor-backed 代理的
    ``get_components()``，PyAV 直接编码写入，不经任何中间缓冲格式。

    安全门（击穿流式分界防护）：调用 ``get_components()`` 前先验代理
    暴露 ``get_bit_depth`` / ``get_color_space`` 访问器——仅 tensor-backed
    代理（如 CreateVideo 产出）才允许；文件型输入的文件级全量解码物化
    路径不在此分支，访问器缺失直接硬报错且绝不调用 ``get_components``。
    8-bit 走 *255 byte 路径、10-bit 走 rgb48le *65535 路径，reformat 到
    目标 pix_fmt 后顺序 pts 编码；音轨分块 AudioFrame 喂入、样本率/布局
    原样。异常时关闭并删半成品再抛。
    """
    from fractions import Fraction

    import av
    import numpy as np

    container, video_codec, audio_track = parsed

    # --- 安全门：访问器先验，缺失即拒且不取帧 ---
    for accessor in ("get_bit_depth", "get_color_space", "get_components"):
        if not callable(getattr(video, accessor, None)):
            raise ValueError(
                f"lossless encoding requires a tensor-backed input exposing "
                f"{accessor}(); got proxy without it — file-backed inputs "
                f"must go through the delegate/reuse paths, never full "
                f"decode materialization"
            )
    bit_depth = int(video.get_bit_depth())
    try:
        source_color_space = str(video.get_color_space())
    except Exception:  # noqa: BLE001 - 色彩声明读不到不阻断无损编码
        source_color_space = None

    components = video.get_components()
    images = components.images
    alpha = getattr(components, "alpha", None)
    audio = getattr(components, "audio", None)
    frame_rate = getattr(components, "frame_rate", None)
    fps_float = float(frame_rate) if frame_rate else 30.0

    # --- pix_fmt 由创建期 bit_depth / alpha 派生，不设新字段 ---
    if alpha is not None:
        if container == "mkv" and video_codec == "rawvideo":
            pix_fmt = "rgba"
        elif video_codec == "ffv1":
            raise ValueError(
                "ffv1 with alpha input is rejected: yuva pix_fmts were not "
                "verified in the pinned build (AV-H gate); use mkv:rawvideo "
                "with rgba instead"
            )
        else:
            raise ValueError(
                "alpha input is only allowed for mkv:rawvideo (rgba); "
                f"requested format {container}:{video_codec}:{audio_track}"
            )
    elif bit_depth >= 10:
        if container == "mkv" and video_codec == "rawvideo":
            raise ValueError(
                "rawvideo 10-bit is only supported by nut in this build "
                "(matroska rejects yuv420p10le at stream open — AV-H gate); "
                "use nut:rawvideo or ffv1"
            )
        pix_fmt = "yuv420p10le"
    else:
        pix_fmt = "yuv420p"

    # --- none 双向硬门：源有音频才许写音轨，源无音频才许 none ---
    has_audio = audio is not None
    if audio_track == "none" and has_audio:
        raise ValueError(
            "source has an audio track but format requests 'none'; refuse "
            "to silently drop audio — pick a flac/pcm audio track instead"
        )
    if audio_track != "none" and not has_audio:
        raise ValueError(
            f"source has no audio track but format requests "
            f"{audio_track!r}; refusing to fabricate a silent track — "
            f"use ':none' instead"
        )

    # --- 编码器可用性校验在开文件之前 ---
    snapshot = video_codecs.get_encoder_snapshot()
    probe = snapshot.get(video_codec)
    if not probe or not probe["encoder_available"]:
        available = sorted(
            name for name, info in snapshot.items() if info["encoder_available"]
        )
        raise ValueError(
            f"video encoder {video_codec!r} unavailable in this build "
            f"({probe['error'] if probe else 'not probed'}); available: "
            f"{available}; switch to a delegated format instead of "
            f"silently substituting"
        )

    waveform = None
    sample_rate = None
    channels = None
    if has_audio:
        waveform = audio["waveform"]
        sample_rate = int(audio["sample_rate"])
        if waveform.ndim != 3 or waveform.shape[0] != 1:
            raise ValueError(
                f"lossless audio expects waveform shape (1, C, T), got "
                f"{tuple(waveform.shape)}"
            )
        channels = int(waveform.shape[1])
        # --- 有限性硬门（VID-A1）：开文件之前对整个 waveform 全量检查 ---
        # 复用 audio_codecs.check_finite 口径（0012/AV-S §3）：NaN/Inf 硬报错、
        # 有限值原样放行，|x|>1 不钳制、不归一化、不预缩放，编码不清洗。
        # torch 张量先转 numpy，桥接失效退回 tolist()（与 _encode_lossless_audio
        # 现有兜底同款）；检查覆盖全长，不得只查首个分块。
        # 本站不走 av_common.tensor_to_numpy_float32：有限性门须按原生 dtype
        # 判定，强制 float32 会把 float64 有限大值（如 1e40）溢出成 inf 而误报。
        _wave_data = waveform.detach().cpu() if hasattr(waveform, "detach") \
            else waveform
        try:
            _wave_arr = _wave_data.numpy()
        except Exception:  # noqa: BLE001 - torch/numpy 桥接失效退回 tolist()
            _wave_arr = _wave_data.tolist()
        audio_codecs.check_finite(_wave_arr)

    time_base = Fraction(frame_rate.denominator, frame_rate.numerator) \
        if hasattr(frame_rate, "numerator") else Fraction(1, max(1, round(fps_float)))
    pts_step = max(1, int(round((time_base.denominator / time_base.numerator)
                                / fps_float)))

    metadata_embedded, metadata_error = False, None
    output = None
    frames_encoded = 0
    first_shape = None
    try:
        output = av.open(output_path, mode="w",
                         format=_MUXER_BY_CONTAINER.get(container, container))
        # 元数据建流前写入（失败只降级记账，不整单失败）。
        if metadata:
            try:
                for key, value in metadata.items():
                    output.metadata[str(key)] = str(value)
                metadata_embedded = True
            except Exception as exc:  # noqa: BLE001 - 尽力嵌入
                metadata_embedded, metadata_error = False, (
                    f"{type(exc).__name__}: {exc}")
        video_stream = output.add_stream(video_codec, rate=round(fps_float))
        # 显式钉住派生 pix_fmt：不设时 matroska/nut 会把 rawvideo 默认
        # 协商为 yuv420p 并转帧——alpha 被丢弃、10-bit 头标签降级
        # （AV-H alpha/10-bit 退修实证）。
        video_stream.pix_fmt = pix_fmt
        video_stream.time_base = time_base
        audio_stream = None
        if has_audio:
            audio_stream = output.add_stream(
                audio_track, rate=sample_rate,
                layout=av_common.layout_for_channels(channels, variant="video"))
            audio_stream.time_base = Fraction(1, sample_rate)

        for idx, row in enumerate(images):
            arr = av_common.tensor_to_numpy_float32(row)
            if first_shape is None:
                first_shape = arr.shape
                video_stream.width = arr.shape[1]
                video_stream.height = arr.shape[0]
            elif arr.shape != first_shape:
                raise ValueError(
                    f"frame geometry changed mid-stream at frame {idx}: "
                    f"{first_shape} -> {arr.shape}; lossless loop requires "
                    f"a fixed-size source"
                )
            if pix_fmt == "yuv420p10le":
                scaled = np_rint_clip(arr * 65535.0, 65535).astype(np.uint16)
                frame = av.VideoFrame.from_ndarray(scaled, format="rgb48le")
                frame = frame.reformat(format=pix_fmt)
            elif pix_fmt == "rgba":
                rgb = np_rint_clip(arr[..., :3] * 255.0, 255).astype(np.uint8)
                # alpha 按 ndim 分支取平面：(H, W, 1) 取 [..., 0]；
                # 二维 (H, W) 直接用；更高秩硬报错（预期 (H,W) 或 (H,W,1)）。
                alpha_plane = av_common.tensor_to_numpy_float32(alpha[idx])
                if alpha_plane.ndim == 3:
                    if alpha_plane.shape[2] != 1:
                        raise ValueError(
                            f"alpha mask expected (H, W, 1), got "
                            f"{alpha_plane.shape}")
                    alpha_plane = alpha_plane[..., 0]
                elif alpha_plane.ndim != 2:
                    raise ValueError(
                        f"alpha mask expected shape (H, W) or (H, W, 1), "
                        f"got {alpha_plane.shape}")
                if alpha_plane.shape != arr.shape[:2]:
                    raise ValueError(
                        f"alpha plane shape {alpha_plane.shape} does not "
                        f"match frame shape {arr.shape[:2]}; refusing to "
                        f"broadcast or truncate")
                alpha_byte = np_rint_clip(alpha_plane * 255.0, 255).astype(np.uint8)
                rgba = np.concatenate(
                    [rgb, alpha_byte[..., None]], axis=-1)
                frame = av.VideoFrame.from_ndarray(rgba, format="rgba")
            else:
                scaled = np_rint_clip(arr[..., :3] * 255.0, 255).astype(np.uint8)
                frame = av.VideoFrame.from_ndarray(scaled, format="rgb24")
                frame = frame.reformat(format=pix_fmt)
            frame.pts = idx * pts_step
            for packet in video_stream.encode(frame):
                output.mux(packet)
            frames_encoded += 1

        if has_audio:
            _encode_lossless_audio(
                output, audio_stream, waveform, sample_rate, channels, audio_track)

        for packet in video_stream.encode(None):
            output.mux(packet)
        if audio_stream is not None:
            for packet in audio_stream.encode(None):
                output.mux(packet)
        output.close()
        output = None
    except Exception:
        if output is not None:
            try:
                output.close()
            except Exception:  # noqa: BLE001 - 关闭失败仍删半成品
                pass
        try:
            os.remove(output_path)
        except OSError:
            pass
        raise

    return {
        "format_effective": f"{container}:{video_codec}:{audio_track}",
        "quality_applied": False,
        "effective_crf": None,
        "preset": None,
        "bit_depth": None,
        "color_space": source_color_space,
        "hdr_gate": None,
        "metadata_embedded": metadata_embedded,
        "metadata_error": metadata_error,
        "source_has_audio": has_audio,
        "source_audio_codec": audio_track if has_audio else None,
        "pix_fmt": pix_fmt,
        "encode_path": "lossless_loop",
        "frames_encoded": frames_encoded,
    }


def _encode_lossless_audio(output, audio_stream, waveform, sample_rate,
                           channels, audio_track):
    """音轨分块编码：4096 样本一块，pts/time_base 递进，布局原样。

    flac 与 pcm_s24le 走 float 直喂（planar 多声道 / packed 单声道）；
    pcm_s16le/pcm_s32le 经显式量化（rint + clip，-1.0 -> 最小负值）。
    分块循环合并为 ``av_common.encode_audio_chunks``（SP-2-B）薄包装：
    video 域显式传全部开关——pts=start、内联 float32 量化、单声道不
    reshape、不做 frame 通道自查；flush 由 ``_lossless_encode_save``
    先视频后音频顺序外置（本函数不 flush）。
    """
    layout = av_common.layout_for_channels(channels, variant="video")
    # 首维 [0] 索引语义保持：helper 返回 (1, C, T)，此处取 batch 首元素。
    arr = av_common.tensor_to_numpy_float32(waveform)[0]
    if arr.ndim != 2:
        raise ValueError(f"lossless audio expects (C, T) waveform, got {arr.shape}")

    int_bits = 16 if audio_track == "pcm_s16le" else (
        32 if audio_track == "pcm_s32le" else None)
    av_common.encode_audio_chunks(
        output, audio_stream, arr,
        sample_rate=sample_rate, channels=channels, layout=layout,
        chunk_samples=av_common.AUDIO_CHUNK_SAMPLES,
        int_bits=int_bits, pts_mode="start", quantize="inline_float32",
        packed_mono=False, check_frame_channels=False)
    return None


def np_rint_clip(values, maximum):
    """四舍五入到最近整数并钳制到 [0, maximum]（8/16-bit 缩放共用）。"""
    import numpy as np

    return np.clip(np.rint(values), 0, float(maximum))


def save_video(video, output_path, fmt, *, mode, quality=1.0, metadata=None,
               bit_depth="auto", color_space="auto", preset="auto"):
    """保存委托入口：门禁全部在开文件之前完成，再委托保存。

    返回部分 info 字段：``format_effective`` / ``quality_applied`` /
    ``effective_crf`` / ``preset`` / ``bit_depth`` / ``color_space`` /
    ``hdr_gate`` / ``metadata_embedded`` / ``metadata_error`` /
    ``source_has_audio`` / ``source_audio_codec`` / ``pix_fmt`` /
    ``encode_path`` / ``frames_encoded``。无损格式经 ``classify_format``
    分流到无损编码循环，结构上不进入委托分支。
    """
    validate_mode_fields(mode, bit_depth, color_space, preset)
    kind, parsed = classify_format(fmt)
    if kind == "lossless":
        if mode != "fidelity":
            raise ValueError(
                f"lossless format {fmt!r} is only legal in fidelity mode; "
                f"supported lossless matrix: {list(LOSSLESS_FORMAT_MATRIX)}"
            )
        return _lossless_encode_save(
            video, output_path, parsed,
            metadata=dict(metadata) if metadata else None,
        )
    container, video_codec, _audio_codec = parsed
    source_path = extract_source_path(video)

    probe = None
    if mode == "fidelity":
        probe = check_reuse_gate(source_path, fmt)
    elif isinstance(source_path, str):
        try:
            probe = video_probe.probe_video(source_path)
        except Exception:  # noqa: BLE001 - specified 探针失败不阻断委托
            probe = None
    hdr_gate = check_hdr_gate(probe, color_space) if mode == "specified" else None

    if mode == "specified" and video_codec != "prores":
        effective_crf = crf_for_quality(quality)
        quality_applied = True
    else:
        # prores 上游忽略 crf 与 preset（按 pix_fmt 选 profile），
        # 故 specified + prores 时如实声明 quality 未应用。
        effective_crf = None
        quality_applied = False

    delegation = {
        "format": container,
        "codec": video_codec,
        "metadata": dict(metadata) if metadata else None,
        "bit_depth": None if bit_depth == "auto" else int(bit_depth),
        "crf": effective_crf,
        "color_space": None if color_space == "auto" else color_space,
        "preset": None if video_codec == "prores"
                  else (None if preset == "auto" else preset),
    }

    metadata_embedded, metadata_error = False, None
    save_to = getattr(video, "save_to", None)
    if callable(save_to):
        try:
            save_to(output_path, **delegation)
            metadata_embedded = bool(delegation["metadata"])
        except Exception as exc:  # noqa: BLE001 - META 失败重试一次降级
            if delegation["metadata"]:
                try:
                    os.remove(output_path)
                except OSError:
                    pass
                metadata_embedded, metadata_error = False, f"{type(exc).__name__}: {exc}"
                delegation["metadata"] = None
                save_to(output_path, **delegation)
            else:
                if os.path.exists(output_path):
                    try:
                        os.remove(output_path)
                    except OSError:
                        pass
                raise
    elif mode == "fidelity" and isinstance(source_path, str):
        metadata_embedded, metadata_error = _stream_copy_save(
            source_path, output_path, container,
            metadata=delegation["metadata"] or {},
        )
    else:
        raise RuntimeError(
            "video proxy has no save_to method and non-file or specified "
            "inputs cannot be saved without the host VideoFromFile binding; "
            "refusing to fabricate frames"
        )

    return {
        "format_effective": fmt,
        "quality_applied": quality_applied,
        "effective_crf": effective_crf,
        "preset": delegation["preset"],
        "bit_depth": delegation["bit_depth"],
        "color_space": delegation["color_space"],
        "hdr_gate": hdr_gate,
        "metadata_embedded": metadata_embedded,
        "metadata_error": metadata_error,
        "source_has_audio": bool(probe["has_audio"]) if probe else None,
        "source_audio_codec": probe["audio_codec"] if probe else None,
        "pix_fmt": None,
        "encode_path": "delegate",
        "frames_encoded": None,
    }
