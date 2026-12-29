"""视频编码器快照门测试（AV-H）：utils/video_codecs 双证与缓存。

仅 embedded python 下运行；av 不可用时跳过而非假绿。
"""

import importlib.util
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def _load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


vc = _load_by_path("video_codecs_under_test", _ROOT / "utils" / "video_codecs.py")

def _has_av():
    try:
        import av  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(_has_av(), "PyAV not available in this environment")
class ProbeCodecTests(unittest.TestCase):
    def test_lossless_codecs_dual_certified(self):
        for name in ("ffv1", "rawvideo"):
            info = vc.probe_codec(name)
            self.assertTrue(info["encoder_available"], f"{name}: {info}")
            self.assertTrue(info["decoder_available"], f"{name}: {info}")
            self.assertEqual(info["type"], "video")

    def test_audio_codec_rejected_by_type_check(self):
        # aac 是音频编解码器：双证即使通过也要因 type != video 被拒。
        # SP-2-B 必改点 4：type 门两方向均拒，decoder_available 亦须 False。
        info = vc.probe_codec("aac")
        self.assertFalse(info["encoder_available"])
        self.assertFalse(info["decoder_available"])
        self.assertIn("not video", str(info["error"]))

    def test_unknown_codec_reports_unavailable(self):
        info = vc.probe_codec("no_such_codec_xyz")
        self.assertFalse(info["encoder_available"])
        self.assertFalse(info["decoder_available"])
        self.assertIsNotNone(info["error"])

    def test_snapshot_cached_same_object(self):
        first = vc.get_encoder_snapshot()
        second = vc.get_encoder_snapshot()
        self.assertIs(first, second)
        self.assertEqual(set(first), set(vc.SNAPSHOT_CODECS))
        for name in vc.LOSSLESS_VIDEO_CODECS:
            self.assertTrue(first[name]["encoder_available"], name)

    def test_snapshot_encoders_batch_shape(self):
        snap = vc.snapshot_encoders(("ffv1", "utvideo"))
        self.assertEqual(set(snap), {"ffv1", "utvideo"})
        self.assertTrue(snap["ffv1"]["encoder_available"])


if __name__ == "__main__":
    unittest.main()
