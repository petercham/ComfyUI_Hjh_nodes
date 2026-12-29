"""video_probe 只读容器头探针测试（AV-4）。

用 PyAV 现场合成最小 h264 mp4 再探针断言；纯音频 wav 应报无视频流。
源码禁词自检：拆分拼接构造针，避免本测试自身命中禁词。
"""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent


def _load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


probe = _load_by_path("video_probe_under_test", _ROOT / "utils" / "video_probe.py")


def _encode_mp4(path, width=32, height=24, rate=10, frames=5):
    import av

    out = av.open(str(path), mode="w", format="mp4")
    stream = out.add_stream("libx264", rate=rate)
    stream.pix_fmt = "yuv420p"
    stream.width, stream.height = width, height
    for i in range(frames):
        frame = av.VideoFrame.from_ndarray(
            np.full((height, width, 3), i * 40, dtype=np.uint8), format="rgb24")
        for packet in stream.encode(frame):
            out.mux(packet)
    for packet in stream.encode(None):
        out.mux(packet)
    out.close()


def _encode_wav(path, samples=4096, rate=44100):
    import av

    out = av.open(str(path), mode="w", format="wav")
    stream = out.add_stream("pcm_s16le", rate=rate, layout="mono")
    frame = av.AudioFrame.from_ndarray(
        np.zeros((1, samples), dtype=np.float32), format="flt", layout="mono")
    frame.sample_rate = rate
    for packet in stream.encode(frame):
        out.mux(packet)
    for packet in stream.encode(None):
        out.mux(packet)
    out.close()


class ProbeVideoTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_probe_h264_mp4_header(self):
        path = self.dir / "clip.mp4"
        _encode_mp4(path)
        result = probe.probe_video(str(path))
        self.assertIn("mp4", result["container_format"])
        self.assertEqual(result["video_codec"], "h264")
        self.assertEqual(result["pix_fmt"], "yuv420p")
        self.assertEqual(result["width"], 32)
        self.assertEqual(result["height"], 24)
        self.assertAlmostEqual(result["frame_rate"], 10.0)
        self.assertAlmostEqual(result["duration_seconds"], 0.5, places=3)
        self.assertFalse(result["has_audio"])
        self.assertIsNone(result["audio_codec"])
        self.assertEqual(result["bit_depth"], 8)
        self.assertIsNone(result["color_trc"])  # 本构建流不暴露 color_transfer

    def test_pure_audio_reports_no_video_stream(self):
        path = self.dir / "tone.wav"
        _encode_wav(path)
        with self.assertRaises(ValueError) as ctx:
            probe.probe_video(str(path))
        self.assertIn("无视频流", str(ctx.exception))

    def test_missing_file_raises_with_guidance(self):
        with self.assertRaises(ValueError) as ctx:
            probe.probe_video(str(self.dir / "absent.mp4"))
        self.assertIn("absent.mp4", str(ctx.exception))

    def test_probe_source_has_no_frame_expansion_calls(self):
        source = (_ROOT / "utils" / "video_probe.py").read_text(encoding="utf-8")
        for needle in ("dem" + "ux", "de" + "code", "get_" + "components"):
            self.assertNotIn(needle, source,
                             f"video_probe.py 源码不得出现 {needle!r}")

    def test_video_source_extensions_include_common_containers(self):
        exts = probe.video_source_extensions()
        for expected in (".mp4", ".mkv", ".webm", ".avi", ".mov"):
            self.assertIn(expected, exts)


if __name__ == "__main__":
    unittest.main()
