"""HjhLoadAudio 节点测试（AV-2 第二部分）。

以文件路径加载 ``io_nodes.py``（其回退分支按文件加载 utils/audio_loader 与
utils/path_resolver），sys.modules 注入 folder_paths 桩，绕开父包重依赖链；
``comfy_api`` 在本机 embedded 环境因 PyAV 版本冲突不可导入时，节点自动回退
到最小鸭子类型 IO 桩，define_schema 形态与执行逻辑不变。
仅在装有 PyAV + torch 的 embedded python 下运行：
  python_embeded/python.exe -m unittest discover -s tests -p "test_load_audio_node.py"
"""

import binascii
import hashlib
import http.server
import importlib.util
import json
import math
import os
import struct
import sys
import tempfile
import threading
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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


io_nodes = _load_by_path("io_nodes_under_test", _ROOT / "io_nodes.py")
HjhLoadAudio = io_nodes.HjhLoadAudio


def _input_id(inp):
    """真实 IO 用 .id，桩 IO 用 .name。"""
    return getattr(inp, "id", None) or getattr(inp, "name", None)


def _output_id(out):
    """真实 IO 用 .id；桩 Output 首个位置参数为 id，无参则 None。"""
    out_id = getattr(out, "id", None)
    if out_id is not None:
        return out_id
    args = getattr(out, "args", ())
    return args[0] if args else None


def _input_field(inp, key, default=None):
    """真实 IO 字段在 vars() 里，桩 IO 在 .kwargs 里。"""
    if hasattr(inp, "kwargs"):
        return inp.kwargs.get(key, default)
    return vars(inp).get(key, default)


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


def _encode_video_only(path):
    """仅含 rawvideo 流的 mkv，用于「无音频流」预检用例。"""
    import av

    out = av.open(str(path), mode="w", format="matroska")
    stream = out.add_stream("rawvideo", rate=10)
    frame = av.VideoFrame.from_ndarray(
        np.zeros((10, 10, 3), dtype=np.uint8), format="rgb24")
    for pkt in stream.encode(frame):
        out.mux(pkt)
    for pkt in stream.encode(None):
        out.mux(pkt)
    out.close()


class SchemaTests(unittest.TestCase):
    def test_define_schema_shape(self):
        schema = HjhLoadAudio.define_schema()
        self.assertEqual(schema.node_id, "HjhLoadAudio")
        self.assertEqual(schema.display_name, "Load Audio")
        self.assertEqual(schema.category, "HJH-Tools 🎨/IO")
        # 真实 IO + 可枚举 input 目录：双入口 Combo("audio") + String("audio_path")；
        # 桩 IO / 枚举降级时退回旧形态单 String("audio")。
        self.assertGreaterEqual(len(schema.inputs), 1)
        self.assertEqual(_input_id(schema.inputs[0]), "audio")
        if len(schema.inputs) == 2:
            self.assertEqual(_input_id(schema.inputs[1]), "audio_path")
            self.assertEqual(_input_field(schema.inputs[1], "default"), "")
        # 输出：AUDIO + info 字符串（命名 "info"）
        self.assertEqual(len(schema.outputs), 2)
        self.assertEqual(_output_id(schema.outputs[1]), "info")

    def test_info_fields_constant(self):
        self.assertEqual(
            tuple(HjhLoadAudio.INFO_FIELDS) if hasattr(HjhLoadAudio, "INFO_FIELDS")
            else tuple(io_nodes.AUDIO_INFO_FIELDS),
            (
                "source_path", "sample_rate", "channels", "duration_seconds",
                "waveform_shape", "format", "codec",
            ),
        )


class ExecuteTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def _run_and_parse(self, path, expected_channels, expected_format, expected_codec):
        out = HjhLoadAudio.execute(str(path))
        self.assertEqual(len(out.args), 2)
        audio_dict, info_json = out.args
        waveform = audio_dict["waveform"]
        self.assertEqual(tuple(waveform.shape)[:2], (1, expected_channels))
        self.assertGreater(waveform.shape[2], 0)
        self.assertEqual(audio_dict["sample_rate"], 44100)
        info = json.loads(info_json)
        # 七字段闭集且顺序与常量相等
        self.assertEqual(list(info.keys()), list(io_nodes.AUDIO_INFO_FIELDS))
        self.assertEqual(info["source_path"], str(path))
        self.assertEqual(info["sample_rate"], 44100)
        self.assertEqual(info["channels"], expected_channels)
        self.assertAlmostEqual(
            info["duration_seconds"], waveform.shape[2] / 44100, places=9)
        self.assertEqual(info["waveform_shape"], list(waveform.shape))
        self.assertEqual(info["format"], expected_format)
        self.assertEqual(info["codec"], expected_codec)
        return audio_dict, info

    def test_execute_wav_stereo(self):
        path = self.dir / "tone.wav"
        _encode(path, "pcm_s16le", "wav", _sine(channels=2))
        self._run_and_parse(path, 2, "wav", "pcm_s16le")

    def test_execute_flac_mono(self):
        path = self.dir / "tone.flac"
        _encode(path, "flac", "flac", _sine(freq=330.0, channels=1), layout="mono")
        self._run_and_parse(path, 1, "flac", "flac")

    def test_execute_json_single_element_array(self):
        path = self.dir / "tone.wav"
        _encode(path, "pcm_s16le", "wav", _sine(channels=2))
        out = HjhLoadAudio.execute(json.dumps([str(path)]))
        self.assertEqual(len(out.args), 2)
        self.assertEqual(tuple(out.args[0]["waveform"].shape)[:2], (1, 2))

    def test_execute_json_length_two_raises(self):
        with self.assertRaises(RuntimeError):
            HjhLoadAudio.execute(json.dumps(["a.wav", "b.wav"]))

    def test_execute_directory_raises(self):
        with self.assertRaises(RuntimeError):
            HjhLoadAudio.execute(str(self.dir))

    def test_execute_missing_file_raises(self):
        with self.assertRaises(RuntimeError):
            HjhLoadAudio.execute(str(self.dir / "nope.wav"))


class ValidateInputsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_empty_string_returns_error(self):
        result = HjhLoadAudio.validate_inputs("")
        self.assertIsInstance(result, str)
        self.assertTrue(result.strip())

    def test_missing_file_returns_error_string(self):
        missing = str(self.dir / "absent.wav")
        result = HjhLoadAudio.validate_inputs(missing)
        self.assertIsInstance(result, str)
        self.assertIn("absent.wav", result)

    def test_directory_returns_error_string(self):
        result = HjhLoadAudio.validate_inputs(str(self.dir))
        self.assertIsInstance(result, str)
        self.assertTrue(result.strip())

    def test_video_only_file_reports_no_audio_stream(self):
        path = self.dir / "video_only.mkv"
        _encode_video_only(path)
        result = HjhLoadAudio.validate_inputs(str(path))
        self.assertIsInstance(result, str)
        self.assertIn("无音频流", result)

    def test_existing_wav_passes(self):
        path = self.dir / "tone.wav"
        _encode(path, "pcm_s16le", "wav", _sine(channels=2))
        self.assertIs(HjhLoadAudio.validate_inputs(str(path)), True)

    def test_http_url_deferred_to_execution(self):
        self.assertIs(
            HjhLoadAudio.validate_inputs("https://example.invalid/tone.wav"), True)

    def test_png_demuxer_claimed_extension_layer_passes_header_rejects(self):
        """双层断言：.png 被 image2 demuxer 认领，扩展名层放行；
        打开头后无音频流，validate_inputs 返回可读错误串。"""
        loader_mod = io_nodes.audio_loader
        self.assertIn(".png", loader_mod.audio_input_extensions())
        png_bytes = _minimal_png_bytes()
        path = self.dir / "image.png"
        path.write_bytes(png_bytes)
        result = HjhLoadAudio.validate_inputs(str(path))
        self.assertIsInstance(result, str)
        self.assertIn("无音频流", result)

    def test_http_execute_via_fetch_to_temp(self):
        # 本地 HTTP 服务 serve 合成 wav，节点级 execute 走 fetch_to_temp 下载解回。
        src_path = self.dir / "tone.wav"
        _encode(src_path, "pcm_s16le", "wav", _sine(channels=2))
        handler = lambda *a, **kw: http.server.SimpleHTTPRequestHandler(
            *a, directory=str(self.dir), **kw)
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        url = f"http://127.0.0.1:{server.server_address[1]}/tone.wav"
        out = HjhLoadAudio.execute(url)
        self.assertEqual(tuple(out.args[0]["waveform"].shape)[:2], (1, 2))
        self.assertEqual(out.args[0]["sample_rate"], 44100)
        info = json.loads(out.args[1])
        self.assertEqual(info["source_path"], url)
        self.assertIsNone(info["format"])
        self.assertIsNone(info["codec"])


def _minimal_png_bytes():
    """手工构造最小合法 1x1 RGB PNG（PIL 不可用，故不依赖它）。"""

    def chunk(kind, data):
        return (
            struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", binascii.crc32(kind + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\xff\x00\x00")
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    )


class ComboSchemaTests(unittest.TestCase):
    """T1 L-A1：Combo 选择器 schema 期枚举 input 目录并过滤。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    @staticmethod
    def _fake_filter(files, types):
        exts = {".wav", ".mp3", ".flac", ".ogg", ".mp4", ".mkv"}
        return [f for f in files if os.path.splitext(f)[1].lower() in exts]

    def _patch_input_dir(self):
        fake = SimpleNamespace(
            get_input_directory=lambda: str(self.dir),
            filter_files_content_types=self._fake_filter,
        )
        return patch.object(io_nodes, "folder_paths", fake)

    def test_combo_options_enumerate_filtered_sorted(self):
        if not hasattr(io_nodes.IO, "UploadType"):
            self.skipTest("stub IO 无 UploadType，Combo 入口降级")
        (self.dir / "tone.wav").write_bytes(b"x")
        (self.dir / "clip.mp4").write_bytes(b"x")
        (self.dir / "note.txt").write_bytes(b"x")
        with self._patch_input_dir():
            schema = HjhLoadAudio.define_schema()
        # T7：双入口后追加 seek_seconds / duration，输入数 2 -> 4。
        self.assertEqual(len(schema.inputs), 4)
        first = schema.inputs[0]
        self.assertEqual(_input_id(first), "audio")
        self.assertEqual(_input_field(first, "options"), ["clip.mp4", "tone.wav"])
        self.assertIs(_input_field(first, "upload"),
                      io_nodes.IO.UploadType.audio)
        self.assertEqual(_input_id(schema.inputs[1]), "audio_path")
        self.assertIs(_input_field(schema.inputs[1], "optional"), True)

    def test_enum_failure_falls_back_without_raising(self):
        def _raise():
            raise PermissionError("denied")

        fake = SimpleNamespace(
            get_input_directory=_raise,
            filter_files_content_types=self._fake_filter,
        )
        with patch.object(io_nodes, "folder_paths", fake):
            schema = HjhLoadAudio.define_schema()  # 不得抛异常
        self.assertEqual(len(schema.inputs), 1)
        self.assertEqual(_input_id(schema.inputs[0]), "audio")


class FingerprintTests(unittest.TestCase):
    """T1 L-A2：fingerprint_inputs sha256 hex / NaN 语义 / audio_path 优先。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def _write_tone(self, name, freq=440.0):
        path = self.dir / name
        _encode(path, "pcm_s16le", "wav", _sine(freq=freq, channels=2))
        return path

    def test_sha256_hex_and_changes_with_content(self):
        path = self._write_tone("tone.wav")
        fp1 = HjhLoadAudio.fingerprint_inputs(str(path))
        self.assertIsInstance(fp1, str)
        self.assertEqual(len(fp1), 64)
        int(fp1, 16)
        self.assertEqual(fp1, hashlib.sha256(path.read_bytes()).hexdigest())
        self._write_tone("tone.wav", freq=880.0)  # 同路径改内容
        fp2 = HjhLoadAudio.fingerprint_inputs(str(path))
        self.assertNotEqual(fp1, fp2)

    def test_audio_path_priority_over_audio(self):
        a = self._write_tone("a.wav", freq=440.0)
        b = self._write_tone("b.wav", freq=660.0)
        expected_b = hashlib.sha256(b.read_bytes()).hexdigest()
        self.assertEqual(
            HjhLoadAudio.fingerprint_inputs(audio=str(a), audio_path=str(b)),
            expected_b)
        self.assertEqual(
            HjhLoadAudio.fingerprint_inputs(
                audio=str(self.dir / "missing.wav"), audio_path=str(b)),
            expected_b)

    def test_nan_for_http_missing_empty_and_bad_json(self):
        for bad in ("https://example.invalid/tone.wav",
                    str(self.dir / "absent.wav"), "", "   ",
                    json.dumps(["a.wav", "b.wav"])):
            result = HjhLoadAudio.fingerprint_inputs(bad)
            self.assertTrue(isinstance(result, float) and math.isnan(result),
                            f"{bad!r} 应返回 NaN，实际 {result!r}")

    def test_keyword_form(self):
        path = self._write_tone("tone.wav")
        self.assertEqual(
            HjhLoadAudio.fingerprint_inputs(audio=str(path)),
            hashlib.sha256(path.read_bytes()).hexdigest())


class DualEntryExecuteTests(unittest.TestCase):
    """双入口：audio_path 优先、execute/validate_inputs 适配新签名。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_execute_via_audio_path_kwarg(self):
        path = self.dir / "tone.wav"
        _encode(path, "pcm_s16le", "wav", _sine(channels=2))
        out = HjhLoadAudio.execute(audio="", audio_path=str(path))
        self.assertEqual(tuple(out.args[0]["waveform"].shape)[:2], (1, 2))
        info = json.loads(out.args[1])
        self.assertEqual(info["source_path"], str(path))
        self.assertEqual(list(info.keys()), list(io_nodes.AUDIO_INFO_FIELDS))

    def test_audio_path_priority_over_audio(self):
        path = self.dir / "tone.wav"
        _encode(path, "pcm_s16le", "wav", _sine(channels=2))
        out = HjhLoadAudio.execute(
            audio=str(self.dir / "missing.wav"), audio_path=str(path))
        self.assertEqual(tuple(out.args[0]["waveform"].shape)[:2], (1, 2))

    def test_validate_inputs_dual_entry(self):
        path = self.dir / "tone.wav"
        _encode(path, "pcm_s16le", "wav", _sine(channels=2))
        self.assertIs(HjhLoadAudio.validate_inputs(
            audio="", audio_path=str(path)), True)
        self.assertIs(HjhLoadAudio.validate_inputs(
            audio=str(self.dir / "missing.wav"), audio_path=str(path)), True)
        result = HjhLoadAudio.validate_inputs(audio="", audio_path="")
        self.assertIsInstance(result, str)
        self.assertTrue(result.strip())


class SeekDurationTests(unittest.TestCase):
    """T7：schema 窗口输入、execute 透传、validate 非负、指纹结论 (b)。"""

    RATE = 44100

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def _write_tone(self, name="tone.wav"):
        path = self.dir / name
        _encode(path, "pcm_s16le", "wav", _sine(channels=2, seconds=1.0))
        return path

    def test_schema_dual_entry_has_window_float_inputs(self):
        if not hasattr(io_nodes.IO, "UploadType"):
            self.skipTest("stub IO 无 UploadType，Combo 入口降级")
        fake = SimpleNamespace(
            get_input_directory=lambda: str(self.dir),
            filter_files_content_types=lambda files, types: sorted(files),
        )
        with patch.object(io_nodes, "folder_paths", fake):
            schema = HjhLoadAudio.define_schema()
        self.assertEqual(len(schema.inputs), 4)
        self.assertEqual(_input_id(schema.inputs[2]), "seek_seconds")
        self.assertEqual(_input_id(schema.inputs[3]), "duration")
        for inp in schema.inputs[2:]:
            self.assertEqual(_input_field(inp, "default"), 0.0)
            self.assertIs(_input_field(inp, "optional"), True)
            self.assertEqual(_input_field(inp, "min"), 0.0)

    def test_execute_window_passthrough_and_info_duration(self):
        path = self._write_tone()
        full = HjhLoadAudio.execute(str(path))
        full_np = np.array(full.args[0]["waveform"].tolist(), dtype=np.float32)
        out = HjhLoadAudio.execute(
            audio="", audio_path=str(path), seek_seconds=0.25, duration=0.25)
        waveform = out.args[0]["waveform"]
        self.assertEqual(waveform.shape[2], self.RATE // 4)
        info = json.loads(out.args[1])
        self.assertAlmostEqual(info["duration_seconds"], 0.25, places=9)
        windowed = np.array(waveform.tolist(), dtype=np.float32)
        self.assertTrue(np.array_equal(
            windowed, full_np[:, :, self.RATE // 4:self.RATE // 2]))

    def test_execute_negative_window_raises_runtime_error(self):
        path = self._write_tone()
        with self.assertRaises(RuntimeError):
            HjhLoadAudio.execute(str(path), seek_seconds=-1.0)
        with self.assertRaises(RuntimeError):
            HjhLoadAudio.execute(str(path), duration=-0.5)

    def test_validate_negative_window_returns_error_strings(self):
        path = self._write_tone()
        self.assertEqual(
            HjhLoadAudio.validate_inputs(str(path), seek_seconds=-1.0),
            "seek_seconds must be >= 0")
        self.assertEqual(
            HjhLoadAudio.validate_inputs(str(path), duration=-0.5),
            "duration must be >= 0")
        self.assertIs(HjhLoadAudio.validate_inputs(
            str(path), seek_seconds=0.25, duration=0.25), True)

    def test_fingerprint_ignores_window_params_conclusion_b(self):
        # 结论 (b)：宿主 CacheKeySetInputSignature 除指纹外逐项拼入全部
        # 字面输入（caching.py get_immediate_node_signature），窗口变化
        # 必改缓存签名，故指纹保持纯 sha256 hex、不拼窗口参数。
        path = self._write_tone()
        expected = hashlib.sha256(path.read_bytes()).hexdigest()
        base = HjhLoadAudio.fingerprint_inputs(str(path))
        self.assertEqual(base, expected)
        self.assertEqual(
            HjhLoadAudio.fingerprint_inputs(
                str(path), seek_seconds=0.5, duration=0.25), expected)
        self.assertTrue(math.isnan(HjhLoadAudio.fingerprint_inputs(
            "https://example.invalid/tone.wav", seek_seconds=0.5)))


if __name__ == "__main__":
    unittest.main()
