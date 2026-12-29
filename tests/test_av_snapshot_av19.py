"""ENV-3：av 19.x 区间快照复验门（只读验证，不改生产代码）。

AV-S/AV-H 的 ffv1/rawvideo pix_fmt 面与 Tier1 音频编码器结论出自
av 14.4.0；本文件在当前实装（av 19.1.0）下逐项复验：

* 视频：``utils/video_codecs.probe_codec`` 双证 + 真实单帧编码后重开
  容器头标签 == 请求 pix_fmt（比 AV-S 时代仅建流更强一档）。
  注意 av 19.1.0 下 ``yuv420p10le`` 的 ``from_ndarray`` 要求堆叠平面
  ``(H*3//2, W)`` uint16（14.4.0 时代 (3,H,W) 形态在本构建抛 ndim
  ValueError），本测试按 19.x 形态取证。
* 音频：``utils/audio_codecs`` 双证断言 Tier1 七种 encoder 可用
  （ENV-4 起 ogg:vorbis 移出保存枚举，单独在
  ``DECODE_REFERENCE_FORMATS`` 列示为解码参考，非可编码承诺）。
  双证只证 ``Codec(name,'w')`` 存在性，不证可实际编码——vorbis 在
  19.1.0 已确认为 experimental 门不可编（ENV-2 (c)，见
  test_audio_loader 的条件 skip），本门不以存在性冒充可编码证据。

无 PyAV 环境整体 skip，不假绿。运行：
  python_embeded/python.exe -m unittest discover -s tests -p "test_av_snapshot_av19.py"
"""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.modules.setdefault(
    "folder_paths",
    SimpleNamespace(
        get_annotated_filepath=lambda name, default_dir=None: name,
        get_full_path=lambda folder_name, filename=None: filename if filename is not None else folder_name,
    ),
)

_UTILS_DIR = Path(__file__).resolve().parent.parent / "utils"


def _load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, _UTILS_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


audio_codecs = _load_module("av19_audio_codecs", "audio_codecs.py")
video_codecs = _load_module("av19_video_codecs", "video_codecs.py")


def _has_av():
    try:
        import av  # noqa: F401

        return True
    except ImportError:
        return False


_H, _W = 48, 64

# (muxer format, file ext, codec, pix_fmt) —— AV-H 白名单面在 19.1.0 复验。
_VIDEO_CASES = [
    ("matroska", "mkv", "ffv1", "yuv420p"),
    ("matroska", "mkv", "ffv1", "yuv420p10le"),
    ("matroska", "mkv", "rawvideo", "yuv420p"),
    ("matroska", "mkv", "rawvideo", "rgba"),
    ("nut", "nut", "rawvideo", "yuv420p"),
    ("nut", "nut", "rawvideo", "yuv420p10le"),
    ("nut", "nut", "rawvideo", "rgb24"),
    ("nut", "nut", "rawvideo", "gbrp"),
]


def _make_frame_array(pix_fmt):
    import numpy as np

    if pix_fmt == "yuv420p":
        return np.full((_H * 3 // 2, _W), 100, dtype=np.uint8)
    if pix_fmt == "yuv420p10le":
        # av 19.1.0: from_ndarray 要求堆叠平面 ndim==2，uint16。
        return np.full((_H * 3 // 2, _W), 256, dtype=np.uint16)
    if pix_fmt == "rgba":
        return np.zeros((_H, _W, 4), dtype=np.uint8)
    return np.zeros((_H, _W, 3), dtype=np.uint8)  # rgb24 / gbrp


@unittest.skipUnless(_has_av(), "PyAV not available in this environment")
class VideoLosslessSnapshotAv19Tests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_video_codecs_dual_certified(self):
        for codec in video_codecs.LOSSLESS_VIDEO_CODECS:
            with self.subTest(codec=codec):
                result = video_codecs.probe_codec(codec)
                self.assertTrue(result["encoder_available"], result)
                self.assertTrue(result["decoder_available"], result)
                self.assertEqual(result["type"], "video")

    def test_pix_fmt_one_frame_encode_header_label(self):
        import av

        for muxer, ext, codec, pix_fmt in _VIDEO_CASES:
            with self.subTest(muxer=muxer, codec=codec, pix_fmt=pix_fmt):
                path = self.dir / f"case_{codec}_{pix_fmt}.{ext}"
                out = av.open(str(path), mode="w", format=muxer)
                stream = out.add_stream(codec, rate=10)
                stream.width = _W
                stream.height = _H
                stream.pix_fmt = pix_fmt
                frame = av.VideoFrame.from_ndarray(
                    _make_frame_array(pix_fmt), format=pix_fmt)
                for pkt in stream.encode(frame):
                    out.mux(pkt)
                for pkt in stream.encode(None):
                    out.mux(pkt)
                out.close()
                self.assertGreater(path.stat().st_size, 0)
                with av.open(str(path)) as container:
                    self.assertEqual(container.streams.video[0].pix_fmt,
                                     pix_fmt)


@unittest.skipUnless(_has_av(), "PyAV not available in this environment")
class AudioTier1SnapshotAv19Tests(unittest.TestCase):
    def test_tier1_encoders_dual_certified(self):
        snapshot = audio_codecs.get_encoder_snapshot()
        for fmt in audio_codecs.TIER1_FORMATS:
            codec = audio_codecs.codec_for_format(fmt)
            with self.subTest(format=fmt, codec=codec):
                self.assertIn(codec, snapshot)
                self.assertTrue(snapshot[codec]["encoder_available"],
                                snapshot[codec])

    def test_vorbis_is_decode_reference_only(self):
        # ENV-4 锁定：vorbis 不在 Tier1 保存枚举，只在解码参考名单；
        # 编码器双证仍可查（解码诊断需要），但不得据此放回保存面。
        self.assertNotIn("ogg:vorbis", audio_codecs.TIER1_FORMATS)
        self.assertIn("ogg:vorbis", audio_codecs.DECODE_REFERENCE_FORMATS)
        probe = audio_codecs.probe_codec("vorbis")
        self.assertTrue(probe["decoder_available"], probe)


if __name__ == "__main__":
    unittest.main()
