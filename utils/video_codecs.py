"""视频侧能力探测（AV-H）：编码器双证快照 + 无损白名单常量。

与 ``utils/audio_codecs`` 同口径：``av`` 懒导入（模块 import 时不加载 av，
首次调用探测一次并缓存）；``probe_codec`` 以 ``av.Codec(name, 'w'|'r')``
try/except 双证，并校验 ``codec.type == "video"``——音频同名编解码器
（如 ``aac``）不得混入视频快照。

本模块只管「能否编码」，不含任何保存逻辑；无损编码循环在
``utils/video_saver``。快照缺失的编码器由调用方开文件前硬报错，不静默换码。
"""

import os
import warnings

try:  # 生产包内相对导入
    from . import av_common
except ImportError:  # 测试以文件路径直接加载本模块时的回退（与 audio_codecs.py 同形）
    import importlib.util as _ilu

    _spec = _ilu.spec_from_file_location(
        "_video_codecs_av_common",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "av_common.py"),
    )
    av_common = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(av_common)

LOSSLESS_VIDEO_CODECS = ("ffv1", "rawvideo")

# 快照收录集合：无损矩阵涉及的视频编解码器（委托矩阵 h264/av1 不在此列，
# 其可用性由上游 save_to 宿主路径负责，本仓不作快照门）。
SNAPSHOT_CODECS = LOSSLESS_VIDEO_CODECS

_encoder_snapshot_cache = None
_warned_missing = set()


def probe_codec(name):
    """双证探测单个编解码器：返回 ``{"encoder_available": bool,
    "decoder_available": bool, "type": str | None, "error": str | None}``。

    双证与 type 门经 ``av_common.probe_codec_dual`` 通用原语执行；本薄
    包装只组装 video 域形制——单值 ``error`` 后者覆盖前者顺序逐字
    保留（``r`` 方向事实后写覆盖 ``w``），type 门文案与成功方向
    ``type`` 赋值逐字保留。
    """
    result = {
        "encoder_available": False,
        "decoder_available": False,
        "type": None,
        "error": None,
    }
    for mode, ok, codec_type, error in av_common.probe_codec_dual(
            name, "video", "video codec probing"):
        key = "encoder_available" if mode == "w" else "decoder_available"
        if ok:
            result[key] = True
            result["type"] = codec_type
        elif error is not None:
            result[key] = False
            result["error"] = error
        else:  # type 门失败：error 为 None、codec_type 为实测 type
            result[key] = False
            result["error"] = f"codec {name!r} is type {codec_type!r}, not video"
    return result


def snapshot_encoders(names):
    """批量探测：返回 ``{name: probe_codec 结果}``。"""
    return {name: probe_codec(name) for name in names}


def get_encoder_snapshot():
    """进程内缓存的编码器快照（收录 SNAPSHOT_CODECS）；缺失时记一条去重
    warning，同一编码器只提示一次。"""
    global _encoder_snapshot_cache
    if _encoder_snapshot_cache is None:
        _encoder_snapshot_cache = snapshot_encoders(SNAPSHOT_CODECS)
        for name, info in _encoder_snapshot_cache.items():
            if not info["encoder_available"] and name not in _warned_missing:
                _warned_missing.add(name)
                warnings.warn(
                    f"video encoder {name!r} unavailable in this build "
                    f"({info['error']}); lossless formats using it will be "
                    f"rejected before file creation",
                    RuntimeWarning,
                    stacklevel=2,
                )
    return _encoder_snapshot_cache
