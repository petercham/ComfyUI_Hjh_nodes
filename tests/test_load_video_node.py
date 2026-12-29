"""HjhLoadVideo 节点测试（AV-4）。

以文件路径加载 ``io_nodes.py``（回退分支按文件加载 video_probe 与
path_resolver），sys.modules 注入 folder_paths 桩，绕开父包；
comfy_api 不可用时节点回退鸭子类型 IO 桩 + 降级惰性代理。
断言 execute 返回惰性代理且未物化帧：只检查代理类型与源路径属性，
绝不调用任何帧展开接口。
"""

import importlib.util
import json
import os
import sys
import tempfile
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


io_nodes = _load_by_path("io_nodes_under_test", _ROOT / "io_nodes.py")
HjhLoadVideo = io_nodes.HjhLoadVideo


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


def _schema_flag(schema, key):
    """真实 Schema 旗标为属性，桩 _Schema 收进 .kwargs。"""
    value = getattr(schema, key, None)
    if value is not None:
        return value
    return getattr(schema, "kwargs", {}).get(key)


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


class SchemaTests(unittest.TestCase):
    def test_define_schema_shape(self):
        schema = HjhLoadVideo.define_schema()
        self.assertEqual(schema.node_id, "HjhLoadVideo")
        self.assertEqual(schema.display_name, "Load Video")
        # T2 双入口：真实 IO + 可枚举 input 目录时 Combo("file") + String("video_path")；
        # 桩 IO / 枚举降级时退回旧形态单 String("video")。
        self.assertGreaterEqual(len(schema.inputs), 1)
        self.assertIn(_input_id(schema.inputs[0]), ("file", "video"))
        if len(schema.inputs) == 2:
            self.assertEqual(_input_id(schema.inputs[0]), "file")
            self.assertEqual(_input_id(schema.inputs[1]), "video_path")
            self.assertEqual(_input_field(schema.inputs[1], "default"), "")
            self.assertIs(_input_field(schema.inputs[1], "optional"), True)
        self.assertEqual(len(schema.outputs), 2)
        self.assertEqual(_output_id(schema.outputs[1]), "info")
        # L-V4：ui 预览跨刷新持久化旗标恒声明。
        self.assertIs(_schema_flag(schema, "has_intermediate_output"), True)

    def test_info_fields_are_v4_seven(self):
        self.assertEqual(
            tuple(io_nodes.VIDEO_INFO_FIELDS),
            ("source_path", "width", "height", "fps", "duration",
             "frame_count", "estimated"),
        )


class ValidateInputsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_empty_string_returns_error(self):
        result = HjhLoadVideo.validate_inputs("")
        self.assertIsInstance(result, str)
        self.assertTrue(result.strip())

    def test_http_url_rejected_in_v1(self):
        result = HjhLoadVideo.validate_inputs(
            "https://example.invalid/clip.mp4")
        self.assertIsInstance(result, str)
        self.assertIn("v1", result)

    def test_missing_file_returns_error_string(self):
        result = HjhLoadVideo.validate_inputs(str(self.dir / "absent.mp4"))
        self.assertIsInstance(result, str)
        self.assertIn("absent.mp4", result)

    def test_audio_only_file_returns_error_string(self):
        path = self.dir / "tone.wav"
        _encode_wav(path)
        result = HjhLoadVideo.validate_inputs(str(path))
        self.assertIsInstance(result, str)

    def test_valid_mp4_passes(self):
        path = self.dir / "clip.mp4"
        _encode_mp4(path)
        self.assertIs(HjhLoadVideo.validate_inputs(str(path)), True)


class ExecuteTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_execute_returns_lazy_proxy_and_seven_field_info(self):
        path = self.dir / "clip.mp4"
        _encode_mp4(path)
        with mock.patch.dict(os.environ, {"FILE_STABLE_CHECK": "false"}):
            out = HjhLoadVideo.execute(str(path))
        proxy, info_json = out.args
        # 惰性代理：类型为节点选定的代理类，仅带源路径属性，未物化帧。
        # 真实 VideoFromFile 内部以 name-mangled __file 持有路径（经
        # get_stream_source() 读出）；降级代理暴露 source_path 属性。
        self.assertIsInstance(proxy, io_nodes._VideoProxy)
        self.assertEqual(type(proxy).__name__ in ("VideoFromFile", "_LazyVideoProxy"), True)
        if hasattr(proxy, "source_path"):
            self.assertEqual(proxy.source_path, str(path))
        else:
            self.assertEqual(proxy.get_stream_source(), str(path))
        self.assertNotIn("images", vars(proxy))
        self.assertNotIn("frames", vars(proxy))
        info = json.loads(info_json)
        self.assertEqual(list(info.keys()), list(io_nodes.VIDEO_INFO_FIELDS))
        self.assertEqual(info["source_path"], str(path))
        self.assertEqual(info["width"], 32)
        self.assertEqual(info["height"], 24)
        self.assertAlmostEqual(info["fps"], 10.0)
        self.assertAlmostEqual(info["duration"], 0.5, places=3)
        self.assertEqual(info["frame_count"], 5)
        self.assertFalse(info["estimated"])

    def test_execute_http_raises_without_fetching(self):
        with self.assertRaises(RuntimeError) as ctx:
            HjhLoadVideo.execute("http://127.0.0.1:9/clip.mp4")
        self.assertIn("v1", str(ctx.exception))


class ComboSchemaTests(unittest.TestCase):
    """T2 L-V1：Combo 选择器 schema 期枚举 input 目录并过滤。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    @staticmethod
    def _fake_filter(files, types):
        exts = {".mp4", ".mkv", ".webm", ".mov"}
        return [f for f in files if os.path.splitext(f)[1].lower() in exts]

    def _patch_input_dir(self):
        fake = SimpleNamespace(
            get_input_directory=lambda: str(self.dir),
            filter_files_content_types=self._fake_filter,
        )
        return mock.patch.object(io_nodes, "folder_paths", fake)

    def test_combo_options_enumerate_filtered_sorted(self):
        if not hasattr(io_nodes.IO, "UploadType"):
            self.skipTest("stub IO 无 UploadType，Combo 入口降级")
        (self.dir / "clip.mp4").write_bytes(b"x")
        (self.dir / "zeta.mkv").write_bytes(b"x")
        (self.dir / "tone.wav").write_bytes(b"x")
        (self.dir / "note.txt").write_bytes(b"x")
        with self._patch_input_dir():
            schema = HjhLoadVideo.define_schema()
        self.assertEqual(len(schema.inputs), 2)
        first = schema.inputs[0]
        self.assertEqual(_input_id(first), "file")
        self.assertEqual(_input_field(first, "options"), ["clip.mp4", "zeta.mkv"])
        self.assertIs(_input_field(first, "upload"), io_nodes.IO.UploadType.video)
        self.assertEqual(_input_id(schema.inputs[1]), "video_path")
        self.assertIs(_input_field(schema.inputs[1], "optional"), True)

    def test_enum_failure_falls_back_without_raising(self):
        def _raise():
            raise PermissionError("denied")

        fake = SimpleNamespace(
            get_input_directory=_raise,
            filter_files_content_types=self._fake_filter,
        )
        with mock.patch.object(io_nodes, "folder_paths", fake):
            schema = HjhLoadVideo.define_schema()  # 不得抛异常
        self.assertEqual(len(schema.inputs), 1)
        self.assertEqual(_input_id(schema.inputs[0]), "video")


class FingerprintTests(unittest.TestCase):
    """T2 L-V2：fingerprint_inputs mtime float / NaN 语义 / video_path 优先。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_mtime_float_and_changes_with_touch(self):
        path = self.dir / "clip.mp4"
        _encode_mp4(path)
        fp1 = HjhLoadVideo.fingerprint_inputs(str(path))
        self.assertIsInstance(fp1, float)
        self.assertEqual(fp1, float(os.path.getmtime(str(path))))
        os.utime(str(path), (fp1 + 10.0, fp1 + 10.0))
        fp2 = HjhLoadVideo.fingerprint_inputs(str(path))
        self.assertIsInstance(fp2, float)
        self.assertNotEqual(fp1, fp2)
        self.assertAlmostEqual(fp2, fp1 + 10.0, places=3)

    def test_video_path_priority_over_file(self):
        a = self.dir / "a.mp4"
        b = self.dir / "b.mp4"
        _encode_mp4(a)
        _encode_mp4(b)
        os.utime(str(a), (1_600_000_000.0, 1_600_000_000.0))
        os.utime(str(b), (1_700_000_000.0, 1_700_000_000.0))
        self.assertEqual(
            HjhLoadVideo.fingerprint_inputs(file=str(a), video_path=str(b)),
            1_700_000_000.0)
        self.assertEqual(
            HjhLoadVideo.fingerprint_inputs(
                file=str(self.dir / "missing.mp4"), video_path=str(b)),
            1_700_000_000.0)

    def test_nan_for_http_missing_empty_and_bad_json(self):
        import math

        for bad in ("https://example.invalid/clip.mp4",
                    str(self.dir / "absent.mp4"), "", "   ",
                    json.dumps(["a.mp4", "b.mp4"])):
            result = HjhLoadVideo.fingerprint_inputs(bad)
            self.assertTrue(isinstance(result, float) and math.isnan(result),
                            f"{bad!r} 应返回 NaN，实际 {result!r}")

    def test_keyword_form(self):
        path = self.dir / "clip.mp4"
        _encode_mp4(path)
        self.assertEqual(
            HjhLoadVideo.fingerprint_inputs(file=str(path)),
            float(os.path.getmtime(str(path))))


class DualEntryExecuteTests(unittest.TestCase):
    """双入口：video_path 优先、execute/validate_inputs 适配新签名。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_execute_via_video_path_kwarg(self):
        path = self.dir / "clip.mp4"
        _encode_mp4(path)
        with mock.patch.dict(os.environ, {"FILE_STABLE_CHECK": "false"}):
            out = HjhLoadVideo.execute(file="", video_path=str(path))
        info = json.loads(out.args[1])
        self.assertEqual(info["source_path"], str(path))
        self.assertEqual(list(info.keys()), list(io_nodes.VIDEO_INFO_FIELDS))

    def test_video_path_priority_over_file(self):
        path = self.dir / "clip.mp4"
        _encode_mp4(path)
        with mock.patch.dict(os.environ, {"FILE_STABLE_CHECK": "false"}):
            out = HjhLoadVideo.execute(
                file=str(self.dir / "missing.mp4"), video_path=str(path))
        self.assertEqual(json.loads(out.args[1])["source_path"], str(path))

    def test_validate_inputs_dual_entry(self):
        path = self.dir / "clip.mp4"
        _encode_mp4(path)
        self.assertIs(HjhLoadVideo.validate_inputs(
            file="", video_path=str(path)), True)
        self.assertIs(HjhLoadVideo.validate_inputs(
            file=str(self.dir / "missing.mp4"), video_path=str(path)), True)
        result = HjhLoadVideo.validate_inputs(file="", video_path="")
        self.assertIsInstance(result, str)
        self.assertTrue(result.strip())

    def test_http_rejected_on_secondary_entry_too(self):
        # 次输入也不得放宽 v1 HTTP 拒绝。
        result = HjhLoadVideo.validate_inputs(
            file="", video_path="https://example.invalid/clip.mp4")
        self.assertIsInstance(result, str)
        self.assertIn("v1", result)
        with self.assertRaises(RuntimeError) as ctx:
            HjhLoadVideo.execute(
                file="", video_path="http://127.0.0.1:9/clip.mp4")
        self.assertIn("v1", str(ctx.exception))


def _preview_entries(ui_obj):
    """归一化 PreviewVideo 载荷为 [(filename, subfolder, type_str), ...]。"""
    values = getattr(ui_obj, "values", None)
    if values is None:
        values = getattr(ui_obj, "results", None)
    entries = []
    for item in values or []:
        if isinstance(item, dict):
            filename, subfolder, raw_type = item["filename"], item["subfolder"], item["type"]
        else:
            filename, subfolder, raw_type = item.filename, item.subfolder, item.type
        entries.append((filename, subfolder, getattr(raw_type, "value", raw_type)))
    return entries


class PreviewUiTests(unittest.TestCase):
    """T2 L-V3：execute 成功后 ui 预览载荷形态；构造失败降级不中断主流程。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_execute_includes_preview_payload(self):
        path = self.dir / "clip.mp4"
        _encode_mp4(path)
        with mock.patch.dict(os.environ, {"FILE_STABLE_CHECK": "false"}):
            out = HjhLoadVideo.execute(str(path))
        self.assertIsNotNone(getattr(out, "ui", None))
        entries = _preview_entries(out.ui)
        self.assertEqual(len(entries), 1)
        filename, subfolder, type_str = entries[0]
        self.assertEqual(filename, "clip.mp4")
        self.assertEqual(subfolder, os.path.dirname(str(path)).replace("\\", "/"))
        self.assertEqual(type_str, "input")

    def test_preview_as_dict_is_json_serializable(self):
        path = self.dir / "clip.mp4"
        _encode_mp4(path)
        with mock.patch.dict(os.environ, {"FILE_STABLE_CHECK": "false"}):
            out = HjhLoadVideo.execute(str(path))
        self.assertTrue(hasattr(out.ui, "as_dict"))
        data = out.ui.as_dict()
        self.assertIn("images", data)
        self.assertEqual(len(data["images"]), 1)
        json.dumps(data, default=str)  # 不抛即视为可序列化

    def test_ui_build_failure_degrades_without_raising(self):
        path = self.dir / "clip.mp4"
        _encode_mp4(path)
        with mock.patch.dict(os.environ, {"FILE_STABLE_CHECK": "false"}), \
                mock.patch.object(io_nodes, "_build_preview_ui",
                                  side_effect=RuntimeError("boom")):
            out = HjhLoadVideo.execute(str(path))
        self.assertEqual(len(out.args), 2)
        self.assertIsNone(getattr(out, "ui", None))
        self.assertEqual(json.loads(out.args[1])["source_path"], str(path))


if __name__ == "__main__":
    unittest.main()
