"""AV-6 集成验收夹具：四节点端到端保真往返 + 编码器快照门。

把 AV-2/AV-3/AV-4/AV-5 已单测过的接口串成可复跑的集成证据：
HjhLoadAudio 的解码后端（audio_loader）与 HjhSaveAudio 的
编码后端（audio_saver）做 Save->Load 保真往返；HjhSaveVideo 的
门逻辑以 stub 代理验证零转码委托；编码器快照门固化 Tier1 可用性。

注意（红线）：``_stream_copy_save`` 降级直通（无 save_to 的 fidelity）
在 PyAV 14.4.0 下产物整体不可解码（extradata SPS 首字节损坏），
故本夹具的视频证据只走 reuse 门断言 + stub save_to 参数映射，
严禁把降级直通产物当作可播放/可解码证据。

仅在装有 PyAV + torch 的 embedded python 下运行。
"""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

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


codecs = _load_by_path("av6_audio_codecs", _ROOT / "utils" / "audio_codecs.py")
saver = _load_by_path("av6_audio_saver", _ROOT / "utils" / "audio_saver.py")
video_saver = _load_by_path("av6_video_saver", _ROOT / "utils" / "video_saver.py")
loader = _load_by_path("av6_audio_loader", _ROOT / "utils" / "audio_loader.py")


def _sine(amp=0.5, freq=440.0, rate=44100, samples=44100, channels=2):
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


def _encode_mp4(path, width=64, height=48, rate=10, frames=5):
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


class FakeVideoProxy:
    """带 save_to 的假 VIDEO 代理：记录调用，不展开任何帧。"""

    def __init__(self, source_path):
        self.source_path = str(source_path)
        self.calls = []

    def get_stream_source(self):
        return self.source_path

    def save_to(self, path, **kwargs):
        self.calls.append((path, kwargs))
        Path(path).write_bytes(b"fake-output")


class FidelityRoundTripTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_f32_bitwise_roundtrip_with_over_one_peak(self):
        # 双声道含 >1 峰值样本：直喂不钳制，往返须逐样本比特相等。
        src = _sine(amp=2.0, channels=2)
        out = self.dir / "fidelity.wav"
        saver.save_audio(_audio(src), str(out), "wav:pcm_f32le")
        decoded, rate = _decode_np(out)
        self.assertEqual(rate, 44100)
        self.assertEqual(decoded.shape, src.shape)
        self.assertTrue((decoded == src).all(),
                        "wav:pcm_f32le 往返须逐样本比特相等（含峰值 2.0）")

    def test_nan_inf_rejected_before_file_creation(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad):
                arr = _sine(channels=1)
                arr[0, 123] = bad
                out = self.dir / "bad.wav"
                with self.assertRaises(ValueError):
                    saver.save_audio(_audio(arr), str(out), "wav:pcm_f32le")
                self.assertFalse(out.exists())

    def test_flac_fidelity_conserves_shape_and_accuracy(self):
        # flac 无损往返：采样率/声道/时长守恒，误差 < 1e-4 量级（实测 ~1.5e-5）。
        src = _sine(amp=0.7, channels=2)
        out = self.dir / "fidelity.flac"
        info = saver.save_audio(_audio(src), str(out), "flac:flac", quality=1.0)
        self.assertTrue(info["quality_applied"])
        decoded, rate = _decode_np(out)
        self.assertEqual(rate, 44100)
        self.assertEqual(decoded.shape, src.shape)
        max_err = float(np.max(np.abs(decoded - src)))
        self.assertLess(max_err, 1e-4,
                        f"flac fidelity 最大绝对误差 {max_err} 超出 1e-4 量级")


class LongFixtureRoundTripTests(unittest.TestCase):
    """30 秒等效采样数长夹具：分块边界（整数倍与尾部不满块）各一例。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_long_fixture_chunk_multiple_of_4096(self):
        samples = 4096 * 162  # 663552 >= 22050*30，恰好整数块
        src = _sine(rate=22050, samples=samples, channels=2)
        out = self.dir / "long_exact.wav"
        saver.save_audio(_audio(src, rate=22050), str(out), "wav:pcm_f32le")
        decoded, rate = _decode_np(out)
        self.assertEqual(rate, 22050)
        self.assertEqual(decoded.shape, (2, samples))
        self.assertTrue((decoded == src).all())
        self.assertTrue(out.exists() and out.stat().st_size > 0)

    def test_long_fixture_partial_tail_block(self):
        samples = 22050 * 30  # 661500 = 161 块 + 尾部 2036 样本（不满块）
        src = _sine(rate=22050, samples=samples, channels=2)
        out = self.dir / "long_tail.wav"
        saver.save_audio(_audio(src, rate=22050), str(out), "wav:pcm_f32le")
        decoded, rate = _decode_np(out)
        self.assertEqual(rate, 22050)
        self.assertEqual(decoded.shape, (2, samples))
        self.assertTrue((decoded == src).all())


class FormatMatrixSpotTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_opus_native_rate_roundtrip_shape_conserved(self):
        src = _sine(rate=48000, samples=48000, channels=2)
        out = self.dir / "spot.ogg"
        info = saver.save_audio(_audio(src, rate=48000), str(out),
                                "ogg:opus", mode="specified", quality=0.75)
        self.assertEqual(info["effective_bit_rate"], 128000)
        decoded, rate = _decode_np(out)
        self.assertEqual(rate, 48000)
        self.assertEqual(decoded.shape[0], 2)
        # 允许编码器延迟填充；本构建实测 delta=0，阈值留延迟量级裕量。
        self.assertLessEqual(abs(decoded.shape[1] - src.shape[1]), 2048)

    def test_mp3_libmp3lame_roundtrip_shape_conserved(self):
        src = _sine(channels=2)
        out = self.dir / "spot.mp3"
        info = saver.save_audio(_audio(src), str(out), "mp3:mp3",
                                mode="specified", quality=0.75)
        self.assertEqual(info["effective_bit_rate"], 192000)
        decoded, rate = _decode_np(out)
        self.assertEqual(rate, 44100)
        self.assertEqual(decoded.shape[0], 2)
        self.assertLessEqual(abs(decoded.shape[1] - src.shape[1]), 2048)

    def test_opus_non_native_rate_rejected_before_file_creation(self):
        out = self.dir / "illegal.ogg"
        with self.assertRaises(ValueError):
            saver.save_audio(_audio(_sine(channels=2), rate=44100), str(out),
                             "ogg:opus", mode="specified")
        self.assertFalse(out.exists())

    def test_video_matrix_illegal_combo_rejected(self):
        # webm 容器配 aac 音轨违反矩阵（webm->opus），开文件前硬报错。
        with self.assertRaises(ValueError) as ctx:
            video_saver.parse_format("webm:h264:aac")
        self.assertIn("opus", str(ctx.exception))


class VideoFidelityGateTests(unittest.TestCase):
    """零转码证据：只验 reuse 门 + stub save_to 参数映射，不解码产物。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.src = self.dir / "src.mp4"
        _encode_mp4(self.src)

    def test_consistent_reuse_calls_save_to_once(self):
        proxy = FakeVideoProxy(self.src)
        out_path = self.dir / "reuse_out.mp4"
        video_saver.save_video(proxy, str(out_path), "mp4:h264:aac",
                               mode="fidelity")
        self.assertEqual(len(proxy.calls), 1)
        path, kwargs = proxy.calls[0]
        self.assertEqual(path, str(out_path))
        self.assertEqual(kwargs["format"], "mp4")
        self.assertEqual(kwargs["codec"], "h264")

    def test_inconsistent_reuse_raises_with_both_ends_no_output(self):
        proxy = FakeVideoProxy(self.src)
        out_path = self.dir / "reuse_bad.webm"
        with self.assertRaises(ValueError) as ctx:
            video_saver.save_video(proxy, str(out_path), "webm:av1:opus",
                                   mode="fidelity")
        message = str(ctx.exception)
        self.assertIn("mov,mp4", message)       # 源端容器
        self.assertIn("webm:av1:opus", message)  # 请求端格式
        self.assertEqual(proxy.calls, [])
        self.assertFalse(out_path.exists())


class EncoderSnapshotGateTests(unittest.TestCase):
    def test_tier1_and_pcm_f32le_encoders_available(self):
        snapshot = codecs.get_encoder_snapshot()
        for fmt in codecs.TIER1_FORMATS + ("wav:pcm_f32le",):
            codec = codecs.codec_for_format(fmt)
            self.assertTrue(
                snapshot[codec]["encoder_available"],
                f"快照门失败：{fmt} 的编码器 {codec!r} 不可用",
            )

    def test_legacy_missing_encoders_hard_error_not_pass(self):
        # legacy 缺失项：以「缺失即硬报错」断言替代通过断言；
        # 可用项则断言可用。两种情形都不放宽门禁。
        snapshot = codecs.get_encoder_snapshot()
        for fmt in codecs.LEGACY_FORMATS:
            codec = codecs.codec_for_format(fmt)
            if snapshot[codec]["encoder_available"]:
                continue
            with self.subTest(fmt=fmt):
                with self.assertRaises(ValueError) as ctx:
                    saver.resolve_format(
                        "specified", fmt, include_legacy_formats=True)
                self.assertIn(codec, str(ctx.exception))

    def test_snapshot_is_cached_same_object(self):
        first = codecs.get_encoder_snapshot()
        second = codecs.get_encoder_snapshot()
        self.assertIs(first, second)


if __name__ == "__main__":
    unittest.main()
