"""audio_loader 流式解码测试。

合成正弦现场生成 wav/flac/mp3/vorbis 文件再往返断言。沿用
test_path_resolver 的 sys.modules 注入 + 文件路径加载模式，避免拉起父包。
仅在装有 PyAV + torch 的 embedded python 下运行：
  python_embeded/python.exe -m unittest tests.test_audio_loader -v
"""

import http.server
import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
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

_UTILS_DIR = Path(__file__).resolve().parent.parent / "utils"


def _load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, _UTILS_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


loader = _load_module("audio_loader_under_test", "audio_loader.py")


def _sine(amp=0.5, freq=440.0, rate=44100, seconds=0.5, channels=2):
    t = np.arange(int(rate * seconds), dtype=np.float64) / rate
    return np.stack(
        [np.sin(2 * np.pi * freq * (1 + 0.1 * c) * t) * amp for c in range(channels)]
    ).astype(np.float32)


def _encode(path, codec, fmt, arr, rate=44100, layout="stereo"):
    import av

    out = av.open(str(path), mode="w", format=fmt)
    stream = out.add_stream(codec, rate=rate, layout=layout)
    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(arr),
                                       format="fltp", layout=layout)
    frame.sample_rate = rate
    for pkt in stream.encode(frame):
        out.mux(pkt)
    for pkt in stream.encode(None):
        out.mux(pkt)
    out.close()


def _to_np(tensor):
    """torch -> numpy 兼容转换（本构建 Tensor.numpy() 桥接失效，走 tolist）。"""
    if hasattr(tensor, "detach"):
        tensor = tensor.detach().cpu()
    try:
        return tensor.numpy()
    except RuntimeError:
        return np.asarray(tensor.tolist(), dtype=np.float32)


class LoaderRoundTripTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def _decode_and_check_shape(self, result, expected_channels, rate=44100):
        waveform = result["waveform"]
        self.assertEqual(tuple(waveform.shape)[:2], (1, expected_channels))
        self.assertGreater(waveform.shape[2], 0)
        self.assertEqual(result["sample_rate"], rate)
        self.assertIn(str(waveform.dtype), ("torch.float32", "float32"))

    def test_wav_stereo_roundtrip_within_lossless_bound(self):
        src = _sine(channels=2)
        path = self.dir / "tone.wav"
        _encode(path, "pcm_s16le", "wav", src)
        result = loader.load_audio(str(path))
        self._decode_and_check_shape(result, 2)
        decoded = _to_np(result["waveform"])[0]
        n = min(src.shape[1], decoded.shape[1])
        self.assertLessEqual(float(np.max(np.abs(decoded[:, :n] - src[:, :n]))), 2 ** -14)

    def test_flac_mono_roundtrip(self):
        src = _sine(freq=330.0, channels=1)
        path = self.dir / "tone.flac"
        _encode(path, "flac", "flac", src, layout="mono")
        result = loader.load_audio(str(path))
        self._decode_and_check_shape(result, 1)
        decoded = _to_np(result["waveform"])[0]
        n = min(src.shape[1], decoded.shape[1])
        self.assertLessEqual(float(np.max(np.abs(decoded[:, :n] - src[:, :n]))), 2 ** -14)

    def test_mp3_lossy_shape_and_duration_tolerance(self):
        src = _sine(channels=2)
        path = self.dir / "tone.mp3"
        _encode(path, "libmp3lame", "mp3", src)
        result = loader.load_audio(str(path))
        self._decode_and_check_shape(result, 2)
        # 有损格式样本数不守恒：只断形状/采样率/时长容差（±10%）。
        self.assertAlmostEqual(result["waveform"].shape[2], src.shape[1], delta=src.shape[1] * 0.10)

    def test_vorbis_accumulate_path_decodes(self):
        import av

        src = _sine(channels=2)
        path = self.dir / "tone.ogg"
        try:
            _encode(path, "vorbis", "ogg", src)
        except av.error.ExperimentalError as exc:
            # ENV-2 (c) 构建限制：PyAV 19.1.0 的 vorbis 编码器被标记
            # experimental，公开 API（add_stream/cc.options/直接属性）
            # 均无法解锁 strict 门，探针证据见
            # .scratch/ENV-2/probe_vorbis.py 与 env2 回流件。本环境无
            # fixture 生成路径时跳过，解码断言在可编码构建下原样保留。
            self.skipTest(
                f"vorbis encoder experimental in this PyAV build: {exc}")
        result = loader.load_audio(str(path))
        self._decode_and_check_shape(result, 2)
        self.assertAlmostEqual(result["waveform"].shape[2], src.shape[1], delta=src.shape[1] * 0.10)

    def test_corrupt_file_raises(self):
        path = self.dir / "bad.wav"
        path.write_bytes(b"this is not a media file at all")
        with self.assertRaises(Exception):
            loader.load_audio(str(path))

    def test_no_audio_stream_error_mentions_guidance(self):
        # 以纯视频文件触发无音频流分支。
        import av

        path = self.dir / "video_only.mp4"
        out = av.open(str(path), mode="w", format="mp4")
        stream = out.add_stream("h264", width=64, height=48)
        frame = av.VideoFrame(width=64, height=48, format="yuv420p")
        for pkt in stream.encode(frame):
            out.mux(pkt)
        for pkt in stream.encode(None):
            out.mux(pkt)
        out.close()
        with self.assertRaises(ValueError) as ctx:
            loader.load_audio(str(path))
        self.assertIn("无音频流", str(ctx.exception))


class TimeWindowTests(unittest.TestCase):
    """T7 时间窗：seek/duration 样本级裁剪、边界与负值校验。"""

    RATE = 44100

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def _write_wav(self, seconds=1.0, channels=2):
        src = _sine(channels=channels, seconds=seconds)
        path = self.dir / f"tone_{seconds}s_{channels}ch.wav"
        _encode(path, "pcm_s16le", "wav", src)
        return str(path), src

    def _full(self, path):
        return _to_np(loader.load_audio(path)["waveform"])[0]

    def test_default_and_explicit_zero_window_identical(self):
        path, _src = self._write_wav()
        default = loader.load_audio(path)
        explicit = loader.load_audio(path, start_seconds=0.0, duration_seconds=0.0)
        self.assertEqual(tuple(default["waveform"].shape),
                         tuple(explicit["waveform"].shape))
        self.assertTrue(np.array_equal(
            _to_np(default["waveform"]), _to_np(explicit["waveform"])))

    def test_seek_midpoint_returns_second_half_bit_exact(self):
        path, _src = self._write_wav(seconds=1.0)
        full = self._full(path)
        result = loader.load_audio(path, start_seconds=0.5)
        windowed = _to_np(result["waveform"])[0]
        self.assertEqual(windowed.shape[1], full.shape[1] - self.RATE // 2)
        self.assertTrue(np.array_equal(windowed, full[:, self.RATE // 2:]))

    def test_duration_truncates_exactly(self):
        path, _src = self._write_wav(seconds=1.0)
        result = loader.load_audio(path, duration_seconds=0.25)
        self.assertEqual(result["waveform"].shape[2], self.RATE // 4)
        self.assertEqual(result["sample_rate"], self.RATE)

    def test_seek_and_duration_matches_full_slice(self):
        path, _src = self._write_wav(seconds=1.0)
        full = self._full(path)
        result = loader.load_audio(path, start_seconds=0.25, duration_seconds=0.25)
        windowed = _to_np(result["waveform"])[0]
        self.assertTrue(np.array_equal(
            windowed, full[:, self.RATE // 4:self.RATE // 2]))

    def test_flac_window_matches_full_slice(self):
        src = _sine(freq=330.0, channels=1, seconds=1.0)
        path = self.dir / "tone.flac"
        _encode(path, "flac", "flac", src, layout="mono")
        full = self._full(str(path))
        result = loader.load_audio(str(path), start_seconds=0.5,
                                   duration_seconds=0.25)
        windowed = _to_np(result["waveform"])[0]
        self.assertTrue(np.array_equal(
            windowed, full[:, self.RATE // 2:3 * self.RATE // 4]))

    def test_seek_beyond_end_returns_empty_waveform(self):
        path, _src = self._write_wav(seconds=1.0)
        result = loader.load_audio(path, start_seconds=999.0)
        self.assertEqual(tuple(result["waveform"].shape), (1, 2, 0))
        self.assertEqual(result["sample_rate"], self.RATE)

    def test_negative_start_and_duration_raise_value_error(self):
        path, _src = self._write_wav()
        with self.assertRaises(ValueError) as ctx:
            loader.load_audio(path, start_seconds=-1.0)
        self.assertIn("start_seconds", str(ctx.exception))
        self.assertIn("-1", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            loader.load_audio(path, duration_seconds=-0.5)
        self.assertIn("duration_seconds", str(ctx.exception))
        self.assertIn("-0.5", str(ctx.exception))
        with self.assertRaises(ValueError):
            loader._decode_file(path, start_seconds=-2.0)

    def test_duration_beyond_remaining_returns_remainder(self):
        path, _src = self._write_wav(seconds=1.0)
        full = self._full(path)
        result = loader.load_audio(path, start_seconds=0.75, duration_seconds=10.0)
        windowed = _to_np(result["waveform"])[0]
        self.assertEqual(windowed.shape[1], self.RATE // 4)
        self.assertTrue(np.array_equal(windowed, full[:, 3 * self.RATE // 4:]))

    def test_vorbis_window_shape_tolerance(self):
        import av

        src = _sine(channels=2, seconds=1.0)
        path = self.dir / "tone.ogg"
        try:
            _encode(path, "vorbis", "ogg", src)
        except av.error.ExperimentalError as exc:
            self.skipTest(f"vorbis encoder experimental in this PyAV build: {exc}")
        result = loader.load_audio(str(path), start_seconds=0.25,
                                   duration_seconds=0.25)
        # 有损 + accumulate 分支：只断样本数落在期望 ±10% 内且非空。
        self.assertAlmostEqual(result["waveform"].shape[2], self.RATE // 4,
                               delta=self.RATE // 4 * 0.10)
        self.assertGreater(result["waveform"].shape[2], 0)


class ExtensionDiscoveryTests(unittest.TestCase):
    def test_input_extensions_include_common_audio_formats(self):
        exts = loader.audio_input_extensions()
        for expected in (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".mkv"):
            self.assertIn(expected, exts)
        # 缓存：第二次调用返回同一对象。
        self.assertIs(loader.audio_input_extensions(), exts)


class LoadAudioFromSourceTests(unittest.TestCase):
    """组合层：resolve_single_input + 扩展名过滤 + load_audio 的端到端路径。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def _write_wav(self, name="tone.wav", channels=2):
        src = _sine(channels=channels)
        path = self.dir / name
        _encode(path, "pcm_s16le", "wav", src)
        return str(path), src

    def test_local_single_file_decodes_via_source(self):
        path, _src = self._write_wav()
        result = loader.load_audio_from_source(path)
        self.assertEqual(tuple(result["waveform"].shape)[:2], (1, 2))
        self.assertGreater(result["waveform"].shape[2], 0)
        self.assertEqual(result["sample_rate"], 44100)

    def test_json_array_length_not_one_raises_and_lists_entries(self):
        entries = ["a.wav", "b.flac"]
        with self.assertRaises(ValueError) as ctx:
            loader.load_audio_from_source(json.dumps(entries))
        message = str(ctx.exception)
        for entry in entries:
            self.assertIn(entry, message)
        with self.assertRaises(ValueError):
            loader.load_audio_from_source("[]")

    def test_extension_filter_rejects_unknown_extension(self):
        # .xyz 不在任何 demuxer 扩展名映射内：resolve 阶段即硬报错。
        with self.assertRaises(ValueError):
            loader.load_audio_from_source(str(self.dir / "mystery.xyz"))

    def test_non_audio_files_rejected_at_open_head(self):
        # .txt/.png 被字幕/图像 demuxer 认领，故扩展名层放行；最终准入以
        # 成功打开且含音频流为准：纯文本报无音频流/不可解码，PNG 同理。
        txt = self.dir / "note.txt"
        txt.write_text("not audio", encoding="utf-8")
        with self.assertRaises(Exception):
            loader.load_audio_from_source(str(txt))

    def test_http_fetch_to_temp_branch_decodes_and_cleans_up(self):
        path, _src = self._write_wav("http_tone.wav")
        body = Path(path).read_bytes()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args, **kwargs):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}/tone.wav"

        captured = {}
        original = loader.fetch_to_temp

        @contextmanager
        def recording(url_, *, suffix_hint="", timeout=10):
            with original(url_, suffix_hint=suffix_hint, timeout=timeout) as tmp:
                captured["path"] = tmp
                yield tmp

        with mock.patch.object(loader, "fetch_to_temp", recording):
            result = loader.load_audio(url)

        self.assertEqual(tuple(result["waveform"].shape)[:2], (1, 2))
        self.assertEqual(result["sample_rate"], 44100)
        # 走下载临时文件路径，且上下文退出后临时文件已不存在。
        self.assertIn("path", captured)
        self.assertFalse(os.path.exists(captured["path"]))


if __name__ == "__main__":
    unittest.main()
