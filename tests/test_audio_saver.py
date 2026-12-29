"""audio_saver 编码后端测试（AV-3）。

合成正弦现场生成 -> save_audio -> audio_loader 解回断言。沿用现有
sys.modules 注入 + 文件路径加载模式，避免拉起父包。
仅在装有 PyAV + torch 的 embedded python 下运行。
"""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

sys.modules.setdefault(
    "folder_paths",
    SimpleNamespace(
        get_annotated_filepath=lambda name, default_dir=None: name,
        get_full_path=lambda folder_name, filename=None: filename if filename is not None else folder_name,
    ),
)

_ROOT = Path(__file__).resolve().parent.parent


def _load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


saver = _load_by_path("audio_saver_under_test", _ROOT / "utils" / "audio_saver.py")
loader = _load_by_path("audio_loader_for_saver_test", _ROOT / "utils" / "audio_loader.py")


def _sine(amp=0.5, freq=440.0, rate=44100, samples=8192, channels=2):
    t = np.arange(samples, dtype=np.float32) / rate
    return np.stack(
        [np.sin(2 * np.pi * freq * (1 + 0.1 * c) * t) * amp for c in range(channels)]
    ).astype(np.float32)


def _audio(arr, rate=44100):
    """(C, T) float32 numpy -> AUDIO dict；本构建 torch/numpy 桥接失效，走 tolist。"""
    return {
        "waveform": torch.tensor(arr.tolist(), dtype=torch.float32)[None],
        "sample_rate": int(rate),
    }


def _decode_np(path):
    result = loader.load_audio(str(path))
    arr = np.asarray(result["waveform"].detach().cpu().tolist(), dtype=np.float32)
    return arr[0], result["sample_rate"]


class SaveRoundTripTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_pcm_f32le_bit_equal_roundtrip(self):
        src = _sine(channels=2)
        out = self.dir / "tone.wav"
        info = saver.save_audio(_audio(src), str(out), "wav:pcm_f32le")
        self.assertEqual(info["format_effective"], "wav:pcm_f32le")
        self.assertFalse(info["quality_applied"])
        decoded, rate = _decode_np(out)
        self.assertEqual(rate, 44100)
        self.assertEqual(decoded.shape, src.shape)
        self.assertTrue((decoded == src).all(), "pcm_f32le 往返须逐样本比特相等")

    def test_flac_lossless_within_s16_bound(self):
        src = _sine(freq=330.0, channels=1)
        out = self.dir / "tone.flac"
        info = saver.save_audio(_audio(src), str(out), "flac:flac", quality=1.0)
        self.assertTrue(info["quality_applied"])
        self.assertEqual(info["effective_compression_level"], 8)
        decoded, rate = _decode_np(out)
        self.assertEqual(rate, 44100)
        self.assertEqual(decoded.shape, src.shape)
        self.assertLessEqual(float(np.max(np.abs(decoded - src))), 2 ** -14)

    def test_peak_two_not_clamped(self):
        src = _sine(amp=2.0, channels=1)
        out = self.dir / "peak.wav"
        saver.save_audio(_audio(src), str(out), "wav:pcm_f32le")
        decoded, _ = _decode_np(out)
        self.assertAlmostEqual(float(np.max(np.abs(decoded))), 2.0, places=6)

    def test_chunk_boundary_length_conserved(self):
        # 8192 = 恰好 2 块；12289 = 3 块（含尾部不满块）
        for samples in (8192, 12289):
            with self.subTest(samples=samples):
                src = _sine(channels=2, samples=samples)
                out = self.dir / f"chunk_{samples}.wav"
                saver.save_audio(_audio(src), str(out), "wav:pcm_f32le")
                decoded, _ = _decode_np(out)
                self.assertEqual(decoded.shape, (2, samples))

    def test_m4a_alac_via_ipod_muxer_decodes(self):
        src = _sine(channels=1)
        out = self.dir / "tone.m4a"
        info = saver.save_audio(_audio(src), str(out), "m4a:alac")
        self.assertEqual(info["format_effective"], "m4a:alac")
        self.assertTrue(out.exists() and out.stat().st_size > 0)
        decoded, rate = _decode_np(out)
        self.assertEqual(rate, 44100)
        self.assertEqual(decoded.shape, src.shape)


class PreflightAndCleanupTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_nan_and_inf_rejected_before_file_creation(self):
        for bad_value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad_value):
                arr = _sine(channels=1)
                arr[0, 100] = bad_value
                out = self.dir / "bad.wav"
                with self.assertRaises(ValueError):
                    saver.save_audio(_audio(arr), str(out), "wav:pcm_f32le")
                self.assertFalse(out.exists(), "NaN/Inf 须在开文件之前硬报错")

    def test_unavailable_codec_reports_before_file_creation(self):
        out = self.dir / "unavail.wav"
        with mock.patch.object(saver, "_encoder_available", return_value=False):
            with self.assertRaises(ValueError) as ctx:
                saver.save_audio(_audio(_sine(channels=1)), str(out), "wav:pcm_f32le")
        self.assertIn("pcm_f32le", str(ctx.exception))
        self.assertIn("encoders actually available", str(ctx.exception))
        self.assertFalse(out.exists())

    def test_opus_non_native_rate_rejected_without_resampling(self):
        out = self.dir / "rate.ogg"
        with self.assertRaises(ValueError) as ctx:
            saver.save_audio(_audio(_sine(channels=2), rate=44100), str(out), "ogg:opus")
        self.assertIn("44100", str(ctx.exception))
        self.assertIn("48000", str(ctx.exception))
        self.assertFalse(out.exists())

    def test_midstream_exception_removes_partial_file(self):
        # 注入 quantize_pcm 异常：文件已打开、首块编码前抛出，须删半成品。
        out = self.dir / "partial.wav"
        with mock.patch.object(
            saver.audio_codecs, "quantize_pcm",
            side_effect=RuntimeError("injected mid-stream failure"),
        ):
            with self.assertRaises(RuntimeError):
                saver.save_audio(_audio(_sine(channels=1)), str(out), "wav:pcm_s16le")
        self.assertFalse(out.exists())


class QualityMappingTests(unittest.TestCase):
    def test_bit_rate_anchors_monotonic(self):
        for codec in saver.QUALITY_BIT_RATE_ANCHORS:
            values = [saver.bit_rate_for_quality(codec, q / 20.0) for q in range(21)]
            self.assertEqual(values, sorted(values), f"{codec} bit_rate 表须单调递增")
            self.assertGreater(values[-1], values[0])

    def test_aac_anchor_endpoints_match_avs_snr_basis(self):
        # AV-S §1.5 去延迟 SNR：32k->9.92 / 256k->29.97 dB 为端点依据。
        self.assertEqual(saver.bit_rate_for_quality("aac", 0.0), 32000)
        self.assertEqual(saver.bit_rate_for_quality("aac", 1.0), 256000)
        self.assertEqual(saver.bit_rate_for_quality("libopus", 1.0), 256000)

    def test_unknown_codec_has_no_anchor_table(self):
        with self.assertRaises(ValueError):
            saver.bit_rate_for_quality("pcm_f32le", 0.5)

    def test_format_gates(self):
        self.assertEqual(saver.DEFAULT_FORMAT, "flac:flac")
        self.assertEqual(saver.FIDELITY_FORMATS[0], "wav:pcm_f32le")
        with self.assertRaises(ValueError):
            saver.resolve_format("specified", "ape:ape", include_legacy_formats=False)
        with self.assertRaises(ValueError):
            saver.resolve_format("fidelity", "mp3:mp3")  # mp3 不在 fidelity 白名单
        # specified + legacy 开关：仅当编码器可用时才断言通过；不可用时仍须硬报错
        try:
            resolved = saver.resolve_format(
                "specified", "ape:ape", include_legacy_formats=True)
            self.assertEqual(resolved, "ape:ape")
        except ValueError as exc:
            self.assertIn("ape", str(exc))

    def test_info_fields_constant(self):
        self.assertEqual(
            tuple(saver.INFO_FIELDS),
            (
                "mode", "format_requested", "format_effective", "sample_rate",
                "channels", "duration_seconds", "quality", "quality_applied",
                "effective_bit_rate", "effective_compression_level",
                "metadata_embedded", "saved_paths",
            ),
        )


class MetadataEmbeddingTests(unittest.TestCase):
    """黄项补齐：META 成功嵌入读回 / 写入失败降级不整单失败。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_meta_embedded_and_readable_on_flac(self):
        import av

        out = self.dir / "meta.flac"
        info = saver.save_audio(
            _audio(_sine(channels=1)), str(out), "flac:flac",
            metadata={"prompt": '{"nodes": {}}'},
        )
        self.assertTrue(info["metadata_embedded"])
        self.assertIsNone(info["metadata_error"])
        self.assertTrue(out.exists() and out.stat().st_size > 0)
        container = av.open(str(out))
        try:
            self.assertEqual(container.metadata.get("prompt"), '{"nodes": {}}')
        finally:
            container.close()

    def test_meta_write_failure_degrades_without_failing_save(self):
        import av

        real_open = av.open

        class _RaisingMetadata(dict):
            def __setitem__(self, key, value):
                raise KeyError("container does not support metadata")

        class _MetaFailContainer:
            def __init__(self, real):
                object.__setattr__(self, "_real", real)
                self.metadata = _RaisingMetadata()

            def __getattr__(self, name):
                return getattr(object.__getattribute__(self, "_real"), name)

        out = self.dir / "degraded.wav"
        with mock.patch(
            "av.open",
            side_effect=lambda *args, **kwargs: _MetaFailContainer(
                real_open(*args, **kwargs)),
        ):
            info = saver.save_audio(
                _audio(_sine(channels=1)), str(out), "wav:pcm_s16le",
                metadata={"prompt": '{"nodes": {}}'},
            )
        self.assertFalse(info["metadata_embedded"])
        self.assertIsNotNone(info["metadata_error"])
        self.assertTrue(out.exists() and out.stat().st_size > 0,
                        "元数据写入失败不得整单失败，音频文件仍须产出")


class VorbisRemovedFromSaveEnumTests(unittest.TestCase):
    """ENV-4 锁定：ogg:vorbis 不再是生产保存枚举成员（av 19 experimental）。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_available_formats_excludes_vorbis_all_modes(self):
        for mode, legacy in (("fidelity", False), ("specified", False),
                             ("specified", True)):
            with self.subTest(mode=mode, legacy=legacy):
                self.assertNotIn("ogg:vorbis",
                                 saver.available_formats(mode, legacy))

    def test_format_options_excludes_vorbis(self):
        nodes = _load_by_path("io_nodes_env4", _ROOT / "io_nodes.py")
        options = nodes._format_options()
        self.assertTrue(options)
        self.assertNotIn("ogg:vorbis", options)

    def test_explicit_specified_vorbis_hard_error_no_residue(self):
        out = self.dir / "explicit.ogg"
        with self.assertRaises(ValueError) as ctx:
            saver.save_audio(_audio(_sine()), str(out), "ogg:vorbis",
                             mode="specified")
        self.assertIn("ogg:vorbis", str(ctx.exception))
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
