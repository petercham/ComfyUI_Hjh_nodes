"""audio_codecs 快照门与量化/消毒辅助测试。

沿用 test_path_resolver 的 sys.modules 注入 + 文件路径加载模式，避免拉起父包。
快照门实读 ``av.Codec(name, 'w')``：门失败处置是收缩枚举，不是放宽断言。
仅在装有 PyAV 的 embedded python 下完整运行：
  python_embeded/python.exe -m unittest tests.test_audio_codecs -v
"""

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.modules.setdefault(
    "folder_paths",
    SimpleNamespace(
        get_annotated_filepath=lambda name, default_dir=None: name,
        get_full_path=lambda folder_name, filename=None: filename if filename is not None else folder_name,
    ),
)

_MODULE_PATH = Path(__file__).resolve().parent.parent / "utils" / "audio_codecs.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("audio_codecs_under_test", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ac = _load_module()

# Tier1 七种（ENV-4 起 ogg:vorbis 移出保存枚举，见 DECODE_REFERENCE_FORMATS）
# 的设计格式 -> 期望编码器名（mp3 统一 libmp3lame）。
_TIER1_CODEC_NAMES = [
    "pcm_s16le", "pcm_s24le", "flac", "libmp3lame",
    "libopus", "aac", "alac",
]


class SnapshotGateTests(unittest.TestCase):
    def test_tier1_seven_all_encodable(self):
        snapshot = ac.snapshot_encoders(_TIER1_CODEC_NAMES)
        unavailable = [
            name for name, info in snapshot.items() if not info["encoder_available"]
        ]
        self.assertEqual(unavailable, [],
                         f"Tier1 encoders missing in this build: {unavailable} "
                         f"(shrink the enum; do not relax the gate)")

    def test_probe_codec_dual_proof_shape(self):
        info = ac.probe_codec("flac")
        self.assertEqual(info["name"], "flac")
        self.assertTrue(info["encoder_available"])
        self.assertTrue(info["decoder_available"])
        self.assertEqual(info["errors"], {})

    def test_probe_codec_unknown_name_reports_unavailable(self):
        info = ac.probe_codec("this-codec-does-not-exist-av1")
        self.assertFalse(info["encoder_available"])
        self.assertFalse(info["decoder_available"])
        self.assertIn("w", info["errors"])

    def test_format_to_codec_mp3_is_libmp3lame(self):
        self.assertEqual(ac.codec_for_format("mp3:mp3"), "libmp3lame")
        self.assertEqual(ac.codec_for_format("ogg:opus"), "libopus")
        with self.assertRaises(ValueError):
            ac.codec_for_format("nope:nope")

    def test_muxer_m4a_maps_to_ipod(self):
        self.assertEqual(ac.muxer_for_container("m4a"), "ipod")
        self.assertEqual(ac.muxer_for_container("wav"), "wav")

    def test_tier1_and_legacy_counts(self):
        self.assertEqual(len(ac.TIER1_FORMATS), 7)
        self.assertEqual(len(ac.LEGACY_FORMATS), 12)
        # ENV-4：vorbis 只在解码参考名单，不再进入保存枚举。
        self.assertNotIn("ogg:vorbis", ac.TIER1_FORMATS)
        self.assertEqual(ac.DECODE_REFERENCE_FORMATS, ("ogg:vorbis",))
        self.assertTrue(set(ac.TIER1_FORMATS).isdisjoint(ac.LEGACY_FORMATS))
        self.assertTrue(set(ac.TIER1_FORMATS).isdisjoint(
            ac.DECODE_REFERENCE_FORMATS))

    def test_get_encoder_snapshot_cached(self):
        first = ac.get_encoder_snapshot()
        second = ac.get_encoder_snapshot()
        self.assertIs(first, second)
        self.assertEqual(set(first), set(dict.fromkeys(
            ac.FORMAT_TO_CODEC[f]
            for f in ac.TIER1_FORMATS + ac.LEGACY_FORMATS
            + ac.SNAPSHOT_EXTRA_FORMATS + ac.DECODE_REFERENCE_FORMATS)))


class QuantizePcmTests(unittest.TestCase):
    def test_minus_one_maps_to_minimum_negative(self):
        self.assertEqual(ac.quantize_pcm(np.array([-1.0]), 16)[0], -32768)
        self.assertEqual(ac.quantize_pcm(np.array([-1.0]), 32)[0], -2147483648)

    def test_full_scale_positive_clips_to_max(self):
        self.assertEqual(ac.quantize_pcm(np.array([1.0]), 16)[0], 32767)
        self.assertEqual(ac.quantize_pcm(np.array([1.0]), 32)[0], 2147483647)

    def test_half_rounding_direction(self):
        # rint 半偶规则：0.5*scale 落偶数；验证 scale=32768 时 0.5 -> 16384、
        # 2.5 个 LSB 的情形取最近整数（16385 的一半即 8192.5 -> 8192 偶数）。
        result = ac.quantize_pcm(np.array([0.5, 8192.5 / 32768.0]), 16)
        self.assertEqual(result.tolist(), [16384, 8192])

    def test_dtype_and_zero(self):
        result = ac.quantize_pcm(np.array([0.0, 0.25]), 16)
        self.assertEqual(result.dtype, np.int16)
        self.assertEqual(result.tolist(), [0, 8192])
        self.assertEqual(ac.quantize_pcm(np.array([0.25]), 32).dtype, np.int32)

    def test_bits_24_refused_by_guard(self):
        with self.assertRaises(ValueError):
            ac.quantize_pcm(np.array([0.1]), 24)

    def test_other_bits_rejected(self):
        for bits in (8, 20, 64):
            with self.assertRaises(ValueError):
                ac.quantize_pcm(np.array([0.1]), bits)


class CheckFiniteTests(unittest.TestCase):
    def test_nan_raises(self):
        with self.assertRaises(ValueError):
            ac.check_finite(np.array([0.0, float("nan")]))

    def test_inf_raises(self):
        with self.assertRaises(ValueError):
            ac.check_finite(np.array([float("inf")]))
        with self.assertRaises(ValueError):
            ac.check_finite(np.array([float("-inf")]))

    def test_finite_values_pass_through_including_over_range(self):
        arr = np.array([-2.0, 0.5, 2.0])  # |x|>1 不钳制、不报错
        self.assertIs(ac.check_finite(arr), arr)

    def test_integer_input_passes(self):
        arr = np.array([1, 2, 3])
        self.assertIs(ac.check_finite(arr), arr)


class LibraryVersionsTests(unittest.TestCase):
    def test_library_versions_is_dict_with_libavcodec(self):
        # 属性而非函数：直接调用会 TypeError；访问器须返回 dict 且含 libavcodec 等键。
        versions = ac.library_versions()
        self.assertIsInstance(versions, dict)
        for key in ("libavcodec", "libavformat", "libavutil"):
            self.assertIn(key, versions)
            self.assertIsInstance(versions[key], tuple)
            self.assertEqual(len(versions[key]), 3)


class ConstantTests(unittest.TestCase):
    def test_audio_chunk_samples_is_4096(self):
        self.assertEqual(ac.AUDIO_CHUNK_SAMPLES, 4096)


class PcmF32leSnapshotTests(unittest.TestCase):
    """黄项补齐锁定：fidelity 默认档 wav:pcm_f32le 并入映射与快照。"""

    def test_format_to_codec_contains_pcm_f32le(self):
        self.assertEqual(ac.FORMAT_TO_CODEC["wav:pcm_f32le"], "pcm_f32le")
        self.assertEqual(ac.codec_for_format("wav:pcm_f32le"), "pcm_f32le")

    def test_snapshot_includes_pcm_f32le_encoder(self):
        snapshot = ac.get_encoder_snapshot()
        self.assertIn("pcm_f32le", snapshot)
        self.assertTrue(snapshot["pcm_f32le"]["encoder_available"])


if __name__ == "__main__":
    unittest.main()
