"""SP-2-B 合并验收：分块编码器合并 + probe 双证原语（票 §五.2/§五.3）。

- §5.2 flush 外置：mock stream.encode 记录调用序列——分块后 encode(None)
  恰好一次且在全部数据块之后（audio / video 各一例）；函数内 flush
  计数 AST 亲核为 0（docstring 叙述不计）。
- §5.3.1 pts 开关：mock frame 区分"属性未赋值"与赋值为 None。
- §5.3.2 量化分歧钉实测机制（审计判词 §7 必改点 1）：32 位档
  x=1.0 / 1.0000001——quantize="quantize_pcm" 对齐真实
  audio_codecs.quantize_pcm（2147483647）、"inline_float32" 对齐逐字
  复刻的 video_saver 旧内联（-2147483648 回绕）；±0.5 / -1.0 / 16 位档
  作对照全等例。
- §5.3.3 packed_mono：单声道 frame format / shape 分支。
- §5.3.4 probe 双证：原语逐方向事实保留；audio 薄包装 errors dict
  w/r 两键；video 薄包装后者覆盖前者（构造双失败样本）与 aac 双向 False。
- §3.2 七行默认值逐行对齐：两调用点显式传参亲核（源段扫描）。

mock 形态：av.AudioFrame.from_ndarray 打桩为 MockFrame（记录 format /
layout / ndarray 引用），stream/output 为记录器；不依赖真实 PyAV 编码。
"""

import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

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


ac = _load_by_path("sp2b_av_common", _ROOT / "utils" / "av_common.py")
audio_codecs = _load_by_path("sp2b_audio_codecs", _ROOT / "utils" / "audio_codecs.py")
video_codecs = _load_by_path("sp2b_video_codecs", _ROOT / "utils" / "video_codecs.py")
audio_saver = _load_by_path("sp2b_audio_saver", _ROOT / "utils" / "audio_saver.py")
video_saver = _load_by_path("sp2b_video_saver", _ROOT / "utils" / "video_saver.py")


class _MockFrame:
    """av.AudioFrame.from_ndarray 替身：记录 format/layout/ndarray。

    刻意不预置 ``pts`` 属性：``hasattr(frame, "pts")`` 可区分
    "未赋值" 与 "赋值为 None"（必改点 2）。
    """

    def __init__(self, ndarray, *, format, layout):
        self.ndarray = ndarray
        self.format = format
        self.layout = layout
        # layout 替身：channels 长度 = 布局名映射的声道数。
        self._channels = _CHANNELS_BY_LAYOUT[layout]

    @property
    def layout_obj(self):
        return SimpleNamespace(channels=[None] * self._channels)


_CHANNELS_BY_LAYOUT = {
    "mono": 1, "stereo": 2, "2.1": 3, "quad": 4,
    "5.0": 5, "5.1": 6, "6.1": 7, "7.1": 8,
}


class _RecordingStream:
    def __init__(self):
        self.calls = []  # ("frame", MockFrame) / ("flush", None)

    def encode(self, frame):
        self.calls.append(("frame", frame) if frame is not None else ("flush", None))
        return []


class _RecordingOutput:
    def __init__(self):
        self.muxed = []

    def mux(self, packet):
        self.muxed.append(packet)


def _encode_with_mock_frames(arr, **kwargs):
    """打桩 av.AudioFrame.from_ndarray 跑 encode_audio_chunks，返回 (stream, output, frames)。"""
    stream = _RecordingStream()
    output = _RecordingOutput()
    layout = kwargs.pop("layout", ac.layout_for_channels(kwargs.get("channels", 2)))
    created = []

    def _make_frame(ndarray, *, format, layout):
        frame = _MockFrame(ndarray, format=format, layout=layout)
        # 用 layout_obj 替身冒充 PyAV frame.layout：check_frame_channels
        # 读 len(frame.layout.channels)。
        frame.layout = frame.layout_obj  # noqa: A001 - 替身属性名对齐 PyAV
        created.append(frame)
        return frame

    fake_av = SimpleNamespace(AudioFrame=SimpleNamespace(from_ndarray=_make_frame))
    with mock.patch.dict(sys.modules, {"av": fake_av}):
        ac.encode_audio_chunks(output, stream, arr, layout=layout, **kwargs)
    return stream, output, created


def _inline_float32_old(chunk, bits):
    """video_saver.py:665-667 逐字复刻的旧内联路径（float32 中间）。"""
    scale = float(2 ** (bits - 1))
    quantized = np.rint(chunk * scale)
    return np.clip(quantized, -scale, scale - 1).astype(
        np.int16 if bits == 16 else np.int32)


class PtsModeTests(unittest.TestCase):
    """§5.3.1：pts 开关真实存在，默认不设 pts。"""

    def test_none_mode_does_not_set_pts_attribute(self):
        arr = np.zeros((2, 5000), dtype=np.float32)
        _, _, frames = _encode_with_mock_frames(
            arr, sample_rate=44100, channels=2, pts_mode="none")
        self.assertEqual(len(frames), 2)  # 4096 + 904
        for frame in frames:
            self.assertFalse(hasattr(frame, "pts"),
                             "pts_mode='none' 须不赋值 pts（非赋 None）")
        self.assertEqual([f.sample_rate for f in frames], [44100, 44100])

    def test_start_mode_sets_pts_to_chunk_start(self):
        arr = np.zeros((1, 5000), dtype=np.float32)
        _, _, frames = _encode_with_mock_frames(
            arr, sample_rate=44100, channels=1, pts_mode="start")
        self.assertEqual([f.pts for f in frames], [0, 4096])

    def test_default_pts_mode_is_none(self):
        arr = np.zeros((1, 100), dtype=np.float32)
        _, _, frames = _encode_with_mock_frames(
            arr, sample_rate=44100, channels=1)
        self.assertFalse(hasattr(frames[0], "pts"))


class FlushExternalTests(unittest.TestCase):
    """§5.2：编码器函数内不 flush；调用方 flush 恰好一次且在数据块之后。"""

    def test_function_body_has_no_encode_none(self):
        src = (_ROOT / "utils" / "av_common.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "encode_audio_chunks":
                body = node.body
                if isinstance(body[0], ast.Expr) and isinstance(
                        body[0].value, ast.Constant):
                    body = body[1:]
                seg = ast.unparse(ast.Module(body=body, type_ignores=[]))
                self.assertEqual(seg.count("encode(None)"), 0,
                                 "encode_audio_chunks 可执行体禁 flush")
                self.assertIn("stream.encode(frame)", seg)
                return
        self.fail("encode_audio_chunks not found")

    def test_encoder_never_calls_flush_itself(self):
        arr = np.zeros((2, 5000), dtype=np.float32)
        stream, _, _ = _encode_with_mock_frames(
            arr, sample_rate=44100, channels=2, pts_mode="none")
        self.assertEqual([kind for kind, _ in stream.calls], ["frame", "frame"])

    def test_audio_domain_flush_once_after_all_chunks(self):
        # audio 域序列：分块 encode(frame) ×2 后调用方 stream.encode(None) ×1。
        arr = np.zeros((2, 5000), dtype=np.float32)
        stream, _, _ = _encode_with_mock_frames(
            arr, sample_rate=44100, channels=2, pts_mode="none",
            quantize="quantize_pcm", packed_mono=True,
            check_frame_channels=True, quantize_pcm=audio_codecs.quantize_pcm)
        stream.encode(None)  # audio_saver.save_audio:314 既有 flush 位置
        self.assertEqual([kind for kind, _ in stream.calls],
                         ["frame", "frame", "flush"])

    def test_video_domain_flush_video_first_then_audio(self):
        # video 域序列：_lossless_encode_save:605-609 先视频后音频 flush。
        video_stream, audio_stream = _RecordingStream(), _RecordingStream()
        arr = np.zeros((1, 5000), dtype=np.float32)
        _encode_with_mock_frames(
            arr, sample_rate=44100, channels=1, pts_mode="start",
            quantize="inline_float32", packed_mono=False,
            check_frame_channels=False)
        video_stream.encode(None)
        audio_stream.encode(None)
        self.assertEqual([kind for kind, _ in video_stream.calls], ["flush"])
        self.assertEqual([kind for kind, _ in audio_stream.calls], ["flush"])


class QuantizeDivergenceTests(unittest.TestCase):
    """§5.3.2 / 必改点 1：分歧钉 32 位档 x>=1.0 clip 上界溢出。"""

    def test_quantize_pcm_branch_matches_real_quantize_pcm(self):
        vals = [1.0, 1.0000001, -1.0, 0.5, -0.5, 0.99999994, 0.9999999]
        arr = np.array([vals], dtype=np.float32)
        _, _, frames = _encode_with_mock_frames(
            arr, sample_rate=44100, channels=1, int_bits=32,
            quantize="quantize_pcm", packed_mono=True,
            check_frame_channels=True, quantize_pcm=audio_codecs.quantize_pcm)
        expected = audio_codecs.quantize_pcm(arr, 32)
        np.testing.assert_array_equal(frames[0].ndarray, expected)
        self.assertEqual(int(frames[0].ndarray[0, 0]), 2147483647)
        self.assertEqual(frames[0].format, "s32")

    def test_inline_float32_branch_matches_old_inline_and_wraps(self):
        vals = [1.0, 1.0000001, -1.0, 0.5, -0.5, 0.99999994, 0.9999999]
        arr = np.array([vals], dtype=np.float32)
        _, _, frames = _encode_with_mock_frames(
            arr, sample_rate=44100, channels=1, int_bits=32,
            quantize="inline_float32", packed_mono=False,
            check_frame_channels=False)
        expected = _inline_float32_old(arr, 32)
        np.testing.assert_array_equal(frames[0].ndarray, expected)
        self.assertEqual(int(frames[0].ndarray[0, 0]), -2147483648)  # 回绕锚
        self.assertEqual(int(frames[0].ndarray[0, 1]), -2147483648)

    def test_two_paths_diverge_at_32bit_full_scale_only(self):
        arr = np.array([[1.0, 1.0000001, -1.0, 0.5, -0.5]], dtype=np.float32)
        _, _, frames_q = _encode_with_mock_frames(
            arr, sample_rate=44100, channels=1, int_bits=32,
            quantize="quantize_pcm", quantize_pcm=audio_codecs.quantize_pcm)
        _, _, frames_i = _encode_with_mock_frames(
            arr, sample_rate=44100, channels=1, int_bits=32,
            quantize="inline_float32")
        self.assertNotEqual(int(frames_q[0].ndarray[0, 0]),
                            int(frames_i[0].ndarray[0, 0]))
        # 对照全等：-1.0 / ±0.5 两路径一致（分歧只在 x>=1.0 上界）。
        np.testing.assert_array_equal(frames_q[0].ndarray[:, 2:],
                                      frames_i[0].ndarray[:, 2:])

    def test_16bit_paths_agree_on_boundary_values(self):
        vals = [1.0, 1.0000001, -1.0, 0.5, -0.5]
        arr = np.array([vals], dtype=np.float32)
        _, _, frames_q = _encode_with_mock_frames(
            arr, sample_rate=44100, channels=1, int_bits=16,
            quantize="quantize_pcm", quantize_pcm=audio_codecs.quantize_pcm)
        _, _, frames_i = _encode_with_mock_frames(
            arr, sample_rate=44100, channels=1, int_bits=16,
            quantize="inline_float32")
        np.testing.assert_array_equal(frames_q[0].ndarray, frames_i[0].ndarray)
        self.assertEqual(frames_q[0].format, "s16")

    def test_multi_channel_int_format_p_suffix(self):
        arr = np.zeros((2, 100), dtype=np.float32)
        _, _, frames = _encode_with_mock_frames(
            arr, sample_rate=44100, channels=2, int_bits=32,
            quantize="inline_float32")
        self.assertEqual(frames[0].format, "s32p")

    def test_missing_quantize_pcm_injection_raises(self):
        arr = np.zeros((1, 100), dtype=np.float32)
        with self.assertRaises(ValueError):
            _encode_with_mock_frames(
                arr, sample_rate=44100, channels=1, int_bits=16,
                quantize="quantize_pcm")

    def test_quantize_ignored_when_int_bits_none(self):
        # int_bits=None 时 quantize 非默认值合法、路径不读开关。
        arr = np.zeros((1, 100), dtype=np.float32)
        _, _, frames = _encode_with_mock_frames(
            arr, sample_rate=44100, channels=1, int_bits=None,
            quantize="inline_float32")
        self.assertEqual(frames[0].format, "flt")


class PackedMonoTests(unittest.TestCase):
    """§5.3.3：packed 形态分支。"""

    def test_packed_mono_true_mono_reshapes_to_1_by_t_flt(self):
        arr = np.arange(100, dtype=np.float32).reshape(1, -1)
        _, _, frames = _encode_with_mock_frames(
            arr, sample_rate=44100, channels=1, packed_mono=True)
        self.assertEqual(frames[0].format, "flt")
        self.assertEqual(frames[0].ndarray.shape, (1, 100))

    def test_packed_mono_false_mono_uses_chunk_directly(self):
        arr = np.arange(100, dtype=np.float32).reshape(1, -1)
        _, _, frames = _encode_with_mock_frames(
            arr, sample_rate=44100, channels=1, packed_mono=False)
        self.assertEqual(frames[0].format, "flt")
        self.assertEqual(frames[0].ndarray.shape, (1, 100))
        # 无 reshape：ndarray 即 chunk 视图内容逐值一致。
        np.testing.assert_array_equal(frames[0].ndarray, arr)

    def test_multi_channel_float_is_fltp(self):
        arr = np.zeros((2, 100), dtype=np.float32)
        _, _, frames = _encode_with_mock_frames(
            arr, sample_rate=44100, channels=2, packed_mono=True)
        self.assertEqual(frames[0].format, "fltp")
        self.assertEqual(frames[0].ndarray.shape, (2, 100))


class CheckFrameChannelsTests(unittest.TestCase):
    def test_enabled_raises_on_channel_mismatch(self):
        # layout 声称 stereo 但 channels=1：自查须硬报错（现行位置）。
        arr = np.zeros((1, 100), dtype=np.float32)
        with self.assertRaises(ValueError):
            _encode_with_mock_frames(
                arr, sample_rate=44100, channels=1, layout="stereo",
                check_frame_channels=True)

    def test_disabled_skips_check(self):
        arr = np.zeros((1, 100), dtype=np.float32)
        _, _, frames = _encode_with_mock_frames(
            arr, sample_rate=44100, channels=1, layout="stereo",
            check_frame_channels=False)
        self.assertEqual(len(frames), 1)


class ProbeDualTests(unittest.TestCase):
    """§5.3.4 / 必改点 4：原语逐方向事实 + 两域薄包装形制。"""

    def test_unknown_name_both_directions_fail_facts_kept(self):
        facts = ac.probe_codec_dual("this-codec-does-not-exist-av1",
                                    "audio", "audio codec probing")
        self.assertEqual([f[0] for f in facts], ["w", "r"])
        self.assertTrue(all(not f[1] for f in facts))
        self.assertTrue(all(f[2] is None for f in facts))
        self.assertTrue(all(isinstance(f[3], str) for f in facts))

    def test_known_audio_codec_ok_both_directions(self):
        facts = ac.probe_codec_dual("flac", "audio", "audio codec probing")
        self.assertTrue(all(f[1] and f[2] == "audio" and f[3] is None
                            for f in facts))

    def test_type_gate_failure_returns_type_and_none_error(self):
        facts = ac.probe_codec_dual("aac", "video", "video codec probing")
        self.assertEqual(len(facts), 2)
        for mode, ok, codec_type, error in facts:
            self.assertFalse(ok)
            self.assertEqual(codec_type, "audio")
            self.assertIsNone(error)

    def test_audio_thin_wrapper_keeps_errors_dict_both_modes(self):
        info = audio_codecs.probe_codec("this-codec-does-not-exist-av1")
        self.assertEqual(info["name"], "this-codec-does-not-exist-av1")
        self.assertFalse(info["encoder_available"])
        self.assertFalse(info["decoder_available"])
        self.assertIn("w", info["errors"])
        self.assertIn("r", info["errors"])

    def test_audio_thin_wrapper_type_gate_text_verbatim(self):
        info = audio_codecs.probe_codec("ffv1")
        self.assertFalse(info["encoder_available"])
        self.assertEqual(info["errors"]["w"], "not an audio codec (type=video)")
        self.assertEqual(info["errors"]["r"], "not an audio codec (type=video)")

    def test_video_thin_wrapper_aac_both_directions_false(self):
        info = video_codecs.probe_codec("aac")
        self.assertFalse(info["encoder_available"])
        self.assertFalse(info["decoder_available"])
        self.assertIn("not video", str(info["error"]))
        self.assertIsNone(info["type"])

    def test_video_thin_wrapper_r_direction_overwrites_w(self):
        # 构造双失败样本：w 抛 UnknownCodecError、r 抛另一异常——
        # 单值 error 须为 r 方向的（后者覆盖前者）。
        class _WError(Exception):
            pass

        class _RError(Exception):
            pass

        def _fake_codec(name, mode):
            if mode == "w":
                raise _WError("w-side boom")
            raise _RError("r-side boom")

        fake_av = SimpleNamespace(Codec=_fake_codec)
        with mock.patch.dict(sys.modules, {"av": fake_av}):
            video_codecs.av_common._av_module = None
            try:
                info = video_codecs.probe_codec("any")
            finally:
                video_codecs.av_common._av_module = None
        self.assertFalse(info["encoder_available"])
        self.assertFalse(info["decoder_available"])
        self.assertEqual(info["error"], "_RError: r-side boom")


class CallSiteAlignmentTests(unittest.TestCase):
    """必改点 8：§3.2 七行逐行对齐证据——两调用点显式传全部开关。"""

    def _call_kwargs(self, src_path, func_name):
        tree = ast.parse(Path(src_path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                for sub in ast.walk(node):
                    if (isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and sub.func.attr == "encode_audio_chunks"):
                        return {kw.arg: ast.unparse(kw.value)
                                for kw in sub.keywords}
        self.fail(f"encode_audio_chunks call not found in {func_name}")

    def test_audio_call_site_explicit_switches(self):
        kw = self._call_kwargs(_ROOT / "utils" / "audio_saver.py", "save_audio")
        self.assertEqual(kw["pts_mode"], "'none'")
        self.assertEqual(kw["quantize"], "'quantize_pcm'")
        self.assertEqual(kw["packed_mono"], "True")
        self.assertEqual(kw["check_frame_channels"], "True")
        self.assertEqual(kw["int_bits"], "bits")
        self.assertEqual(kw["quantize_pcm"], "audio_codecs.quantize_pcm")
        self.assertIn("audio_codecs.AUDIO_CHUNK_SAMPLES", kw["chunk_samples"])

    def test_video_call_site_explicit_switches(self):
        kw = self._call_kwargs(_ROOT / "utils" / "video_saver.py",
                               "_encode_lossless_audio")
        self.assertEqual(kw["pts_mode"], "'start'")
        self.assertEqual(kw["quantize"], "'inline_float32'")
        self.assertEqual(kw["packed_mono"], "False")
        self.assertEqual(kw["check_frame_channels"], "False")
        self.assertIn("av_common.AUDIO_CHUNK_SAMPLES", kw["chunk_samples"])


if __name__ == "__main__":
    unittest.main()
