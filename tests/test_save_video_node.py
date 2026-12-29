"""HjhSaveVideo 节点与 video_saver 门禁测试（AV-5）。

以文件路径加载 ``io_nodes.py``（回退分支按文件加载 video_probe /
video_saver / path_resolver），sys.modules 注入 folder_paths 桩；
假代理记录 save_to 调用并可模拟元数据写入失败，验证委托参数映射与
门逻辑，不展开任何帧。仅 embedded python 下运行。
"""

import importlib.util
import inspect
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent


def _make_folder_paths_stub(save_dir):
    """五元组宿主签名桩：(prefix, output_dir, width, height) -> 五元组。

    仿宿主 ``get_save_image_path``：filename 取规范化 prefix 的 basename，
    subfolder 取 dirname，第五返回规范化 prefix；调用记录经 ``calls``
    暴露供 T3 dimensions / output_dir 断言。
    """
    class _FolderType:
        output = "output"

    state = {"counter": 100, "calls": []}

    def get_save_image_path(filename_prefix, output_dir, width=0, height=0):
        state["calls"].append((filename_prefix, output_dir, width, height))
        counter = state["counter"]
        state["counter"] += 1
        normalized = os.path.normpath(filename_prefix)
        return (str(save_dir), os.path.basename(normalized), counter,
                os.path.dirname(normalized), normalized)

    return SimpleNamespace(
        FolderType=_FolderType,
        get_save_image_path=get_save_image_path,
        get_output_directory=lambda: str(save_dir),
        get_annotated_filepath=lambda name, default_dir=None: name,
        get_full_path=lambda folder_name, filename=None: filename if filename is not None else folder_name,
        calls=state["calls"],
    )


def _has_av():
    try:
        import av  # noqa: F401
        return True
    except ImportError:
        return False


# 加载期 path_resolver 需要 folder_paths 存在；setUp 中替换为临时目录桩。
sys.modules.setdefault("folder_paths", _make_folder_paths_stub(Path.cwd()))


def _load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


io_nodes = _load_by_path("io_nodes_save_under_test", _ROOT / "io_nodes.py")
HjhSaveVideo = io_nodes.HjhSaveVideo
saver = io_nodes.video_saver
probe = io_nodes.video_probe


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


def _encode_dual_mk(path, width=64, height=48, rate=10, frames=5):
    """双流 mkv（h264 + 立体声 pcm_s16le@22050）夹具。"""
    import av

    out = av.open(str(path), mode="w", format="matroska")
    vs = out.add_stream("libx264", rate=rate)
    vs.pix_fmt = "yuv420p"
    vs.width, vs.height = width, height
    t = np.arange(2205, dtype=np.float32) / 22050
    af = np.stack([np.sin(2 * np.pi * 440 * t),
                   np.sin(2 * np.pi * 440 * t) * 0.5]).astype(np.float32)
    as_ = out.add_stream("pcm_s16le", rate=22050, layout="stereo")
    for i in range(frames):
        frame = av.VideoFrame.from_ndarray(
            np.full((height, width, 3), i * 40, dtype=np.uint8), format="rgb24")
        for packet in vs.encode(frame):
            out.mux(packet)
    audio_frame = av.AudioFrame.from_ndarray(
        np.ascontiguousarray(af), format="fltp", layout="stereo")
    audio_frame.sample_rate = 22050
    for packet in as_.encode(audio_frame):
        out.mux(packet)
    for packet in vs.encode(None):
        out.mux(packet)
    for packet in as_.encode(None):
        out.mux(packet)
    out.close()


def _encode_prores_mov(path, width=32, height=24, rate=8, frames=2):
    """prores_ks 直编 .mov 夹具（reuse 门 mov/prores 双端用例）。"""
    import av

    out = av.open(str(path), mode="w", format="mov")
    stream = out.add_stream("prores_ks", rate=rate)
    stream.pix_fmt = "yuv422p10le"
    stream.width, stream.height = width, height
    try:
        stream.options = {"profile": "hq"}
    except Exception:  # noqa: BLE001 - options 不可用时按默认 profile 编码
        pass
    for i in range(frames):
        frame = av.VideoFrame.from_ndarray(
            np.full((height, width, 3), i * 40, dtype=np.uint8), format="rgb24")
        for packet in stream.encode(frame):
            out.mux(packet)
    for packet in stream.encode(None):
        out.mux(packet)
    out.close()


class FakeProxy:
    """带 save_to 的假 VIDEO 代理：记录调用，可按 metadata 抛错。"""

    def __init__(self, source_path, fail_on_metadata=False):
        self.source_path = str(source_path)
        self.fail_on_metadata = fail_on_metadata
        self.calls = []

    def get_stream_source(self):
        return self.source_path

    def save_to(self, path, **kwargs):
        self.calls.append((path, kwargs))
        if self.fail_on_metadata and kwargs.get("metadata"):
            raise RuntimeError("metadata unsupported by this container")
        Path(path).write_bytes(b"fake-output")


class DegradedProxy:
    """宿主降级代理：只有 source_path，无 save_to，走流复制直通。"""

    def __init__(self, source_path):
        self.source_path = str(source_path)


class NonFileProxy:
    """非文件型输入：无 get_stream_source，source_path 非字符串。"""

    source_path = object()


class SchemaTests(unittest.TestCase):
    def test_define_schema_fields_and_defaults(self):
        schema = HjhSaveVideo.define_schema()
        self.assertEqual(schema.node_id, "HjhSaveVideo")
        inputs = {_item_id(item): item for item in schema.inputs}
        self.assertEqual(
            list(inputs),
            ["video", "mode", "format", "quality", "META", "filename_prefix",
             "suffix_quality", "bit_depth", "color_space", "preset"],
        )
        self.assertEqual(_item_value(inputs["mode"], "options"),
                         ["fidelity", "specified"])
        self.assertEqual(_item_value(inputs["mode"], "default"), "specified")
        # T6：真实 IO 走 DynamicCombo（容器 Option.key ∪ 无损平铺，无
        # default）；桩 / 降级走平铺 Combo（options + default）。两种形态
        # 都钉委托矩阵 ∪ 无损矩阵全集在列。预存缺陷登记：本例原以
        # ``item.name`` / ``.kwargs`` 直取，真实 IO dataclass 无此属性，
        # 改造前即 error（Ran 57 errors=1），随本票双形态适配修好。
        fmt_options = _item_value(inputs["format"], "options")
        if fmt_options and hasattr(fmt_options[0], "key"):
            keys = {opt.key for opt in fmt_options}
            self.assertEqual(keys,
                             set(io_nodes._CONTAINER_CODEC_OPTIONS)
                             | set(saver.LOSSLESS_FORMAT_MATRIX))
        else:
            self.assertEqual(_item_value(inputs["format"], "default"),
                             "mp4:h264:aac")
            self.assertEqual(set(fmt_options),
                             set(saver.FORMAT_MATRIX)
                             | set(saver.LOSSLESS_FORMAT_MATRIX))
        self.assertEqual(_item_value(inputs["quality"], "default"), 1.0)
        self.assertIs(_item_value(inputs["META"], "default"), True)
        self.assertEqual(_item_value(inputs["filename_prefix"], "default"),
                         "video/ComfyUI")
        self.assertIs(_item_value(inputs["suffix_quality"], "default"), False)
        self.assertEqual(_item_value(inputs["bit_depth"], "options"),
                         ["auto", 8, 10])
        self.assertEqual(_item_value(inputs["bit_depth"], "default"), "auto")
        self.assertEqual(_item_value(inputs["color_space"], "options"),
                         ["auto", "sRGB", "HDR", "HDR PQ"])
        self.assertEqual(_item_value(inputs["color_space"], "default"), "auto")
        self.assertEqual(_item_value(inputs["preset"], "options"),
                         ["auto", "veryfast", "fast", "medium", "slow"])
        self.assertEqual(_item_value(inputs["preset"], "default"), "auto")
        self.assertEqual(len(schema.outputs), 3)
        second = schema.outputs[1]
        self.assertEqual(
            _item_id(second) or (second.args[0] if second.args else None),
            "save_info")


class FormatAndQualityTests(unittest.TestCase):
    def test_matrix_accepts_all_seven(self):
        self.assertEqual(len(saver.FORMAT_MATRIX), 7)
        for fmt in saver.FORMAT_MATRIX:
            self.assertEqual(saver.parse_format(fmt), tuple(fmt.split(":")))
        self.assertIn("mkv:prores:aac", saver.FORMAT_MATRIX)
        self.assertIn("mov:prores:aac", saver.FORMAT_MATRIX)
        self.assertNotIn("mp4:prores:aac", saver.FORMAT_MATRIX)
        self.assertNotIn("webm:prores:opus", saver.FORMAT_MATRIX)
        self.assertNotIn("webm:h264:opus", saver.FORMAT_MATRIX)

    def test_out_of_matrix_rejected_with_attribution(self):
        # 委托矩阵外硬报错：hevc/vp9 双重定案文案；ffv1 现归无损矩阵，
        # 经 classify_format 路由而非 parse_format（parse_format 只管委托）。
        for bad in ("mkv:vp9:aac", "mp4:hevc:aac", "mp4:h264:flac",
                    "avi:h264:aac", "mp4:h264", "webm:av1:aac",
                    "mp4:prores:aac", "webm:prores:opus", "webm:h264:opus"):
            with self.subTest(fmt=bad):
                with self.assertRaises(ValueError) as ctx:
                    saver.classify_format(bad)
                msg = str(ctx.exception)
                self.assertTrue(any(k in msg for k in (
                    "patent", "software encoder", "delegate", "excluded",
                    "requires", "lossless matrix", "allows codecs")), msg)
        # 配对校验文案须列出该容器允许的 codec 集。
        for bad, allowed in (("mp4:prores:aac", ["h264", "av1"]),
                             ("webm:prores:opus", ["av1"]),
                             ("webm:h264:opus", ["av1"])):
            with self.subTest(pair=bad):
                with self.assertRaises(ValueError) as ctx:
                    saver.parse_format(bad)
                msg = str(ctx.exception)
                self.assertIn("allows codecs", msg)
                for codec in allowed:
                    self.assertIn(codec, msg)
        kind, parsed = saver.classify_format("mkv:ffv1:pcm_s16le")
        self.assertEqual(kind, "lossless")

    def test_crf_monotonic_decreasing_in_quality(self):
        values = [saver.crf_for_quality(q / 20.0) for q in range(21)]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertEqual(saver.crf_for_quality(0.0), 51)
        self.assertEqual(saver.crf_for_quality(1.0), 16)
        self.assertEqual(saver.crf_for_quality(0.5), 34)

    def test_fidelity_exclusive_fields_must_be_auto(self):
        with self.assertRaises(ValueError):
            saver.validate_mode_fields("fidelity", 10, "auto", "auto")
        with self.assertRaises(ValueError):
            saver.validate_mode_fields("fidelity", "auto", "HDR", "auto")
        with self.assertRaises(ValueError):
            saver.validate_mode_fields("fidelity", "auto", "auto", "fast")
        saver.validate_mode_fields("specified", 10, "HDR", "fast")  # 不报错


class GateTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.src = self.dir / "src.mp4"
        _encode_mp4(self.src)

    def test_reuse_gate_passes_matching_format(self):
        result = saver.check_reuse_gate(str(self.src), "mp4:h264:aac")
        self.assertEqual(result["video_codec"], "h264")

    def test_reuse_gate_rejects_mismatch_with_both_ends(self):
        with self.assertRaises(ValueError) as ctx:
            saver.check_reuse_gate(str(self.src), "mkv:h264:aac")
        message = str(ctx.exception)
        self.assertIn("mov,mp4", message)  # 源端容器
        self.assertIn("mkv", message)      # 请求端容器
        self.assertIn("mkv:h264:aac", message)
        with self.assertRaises(ValueError):
            saver.check_reuse_gate(str(self.src), "webm:av1:opus")

    @unittest.skipUnless(_has_av(), "PyAV not available in this environment")
    def test_reuse_gate_prores_mov_pass_and_mp4_reject(self):
        src = self.dir / "prores.mov"
        try:
            _encode_prores_mov(src)
        except Exception as exc:  # noqa: BLE001 - prores_ks 不可用则跳过
            self.skipTest(f"prores_ks encode unavailable: {exc}")
        result = saver.check_reuse_gate(str(src), "mov:prores:aac")
        self.assertEqual(result["video_codec"], "prores")
        # iso 家族 token 无法区分 mp4/mov，codec 比对兜底：mp4 请求须拒。
        with self.assertRaises(ValueError) as ctx:
            saver.check_reuse_gate(str(src), "mp4:h264:aac")
        message = str(ctx.exception)
        self.assertIn("prores", message)        # 源端 codec
        self.assertIn("mp4:h264:aac", message)  # 请求端
        self.assertIn("h264", message)

    def test_reuse_gate_rejects_non_file_input(self):
        with self.assertRaises(ValueError) as ctx:
            saver.check_reuse_gate(None, "mp4:h264:aac")
        self.assertIn("file-backed", str(ctx.exception))

    @staticmethod
    def _fake_probe(**overrides):
        base = {"bit_depth": 8, "color_trc": None, "has_audio": False,
                "audio_codec": None}
        base.update(overrides)
        return base

    def test_hdr_gate_rejects_sdr_source(self):
        with mock.patch.object(saver.video_probe, "probe_video",
                               return_value=self._fake_probe(bit_depth=8)):
            with self.assertRaises(ValueError) as ctx:
                saver.save_video(FakeProxy(self.dir / "x.mp4"), str(self.dir / "o.mp4"),
                                 "mp4:h264:aac", mode="specified",
                                 color_space="HDR")
        self.assertIn("HDR", str(ctx.exception))

    def test_hdr_gate_bit_depth_only_degradation(self):
        fake = FakeProxy(self.dir / "x.mp4")
        with mock.patch.object(saver.video_probe, "probe_video", return_value=self._fake_probe(
                bit_depth=10, color_trc=None)):
            result = saver.save_video(fake, str(self.dir / "o.mp4"),
                                      "mp4:h264:aac", mode="specified",
                                      color_space="HDR PQ")
        self.assertEqual(result["hdr_gate"], "bit_depth_only")
        self.assertEqual(len(fake.calls), 1)

    def test_hdr_gate_full_when_trc_present(self):
        with mock.patch.object(saver.video_probe, "probe_video", return_value=self._fake_probe(
                bit_depth=10, color_trc="bt2020-pq")):
            self.assertEqual(
                saver.check_hdr_gate(self._fake_probe(
                    bit_depth=10, color_trc="bt2020-pq"), "HDR"), "full")


class ExecuteTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self._old_folder_paths = sys.modules.get("folder_paths")
        sys.modules["folder_paths"] = _make_folder_paths_stub(self.dir)
        self.addCleanup(self._restore_folder_paths)
        self.src = self.dir / "src.mp4"
        _encode_mp4(self.src)

    def _restore_folder_paths(self):
        if self._old_folder_paths is not None:
            sys.modules["folder_paths"] = self._old_folder_paths
        else:
            sys.modules.pop("folder_paths", None)

    def test_execute_specified_delegates_save_to_once(self):
        proxy = FakeProxy(self.src)
        out = HjhSaveVideo.execute(
            proxy, prompt='{"nodes": {}}')
        self.assertIs(out.args[0], proxy)  # 原样透传
        self.assertEqual(len(proxy.calls), 1)
        path, kwargs = proxy.calls[0]
        self.assertEqual(kwargs["format"], "mp4")
        self.assertEqual(kwargs["codec"], "h264")
        self.assertEqual(kwargs["crf"], 16)
        self.assertIsNone(kwargs["preset"])
        self.assertIsNone(kwargs["bit_depth"])
        self.assertIsNone(kwargs["color_space"])
        self.assertEqual(kwargs["metadata"], {"prompt": '{"nodes": {}}'})
        info = json.loads(out.args[1])
        self.assertEqual(list(info.keys()), list(io_nodes.SAVE_INFO_FIELDS))
        self.assertTrue(info["quality_applied"])
        self.assertEqual(info["effective_crf"], 16)
        self.assertIs(info["metadata_embedded"], True)
        self.assertEqual(Path(info["saved_paths"][0]).suffix, ".mp4")

    def test_execute_suffix_quality_and_preset_passthrough(self):
        proxy = FakeProxy(self.src)
        out = HjhSaveVideo.execute(
            proxy, quality=0.5, suffix_quality=True, preset="slow",
            bit_depth=10)
        _, kwargs = proxy.calls[0]
        self.assertEqual(kwargs["crf"], 34)
        self.assertEqual(kwargs["preset"], "slow")
        self.assertEqual(kwargs["bit_depth"], 10)
        info = json.loads(out.args[1])
        self.assertIn("_q50_", info["saved_paths"][0])

    def test_execute_meta_failure_retries_without_metadata(self):
        proxy = FakeProxy(self.src, fail_on_metadata=True)
        out = HjhSaveVideo.execute(proxy, prompt='{"nodes": {}}')
        info = json.loads(out.args[1])
        self.assertIs(info["metadata_embedded"], False)
        self.assertEqual(len(proxy.calls), 2)
        self.assertIsNone(proxy.calls[1][1]["metadata"])

    def test_execute_fidelity_stream_copy_without_save_to(self):
        # VID-A2 裁定翻转：头参数透传完整但产物首帧不可解（外来包 mux
        # extradata 损坏 SPS 首字节，见 video_saver._stream_copy_save
        # docstring；14.4.0 为历史复验环境，现行锚 av>=17,<20），保存后
        # 回探必须硬失败并删件，不再对副本重探断言成功。头参数断言保留
        # 为源文件基线（复制前 probe）。
        src_probe = probe.probe_video(str(self.src))
        self.assertEqual(src_probe["width"], 32)
        self.assertEqual(src_probe["height"], 24)
        self.assertAlmostEqual(src_probe["frame_rate"], 10.0, delta=1e-6)
        self.assertGreater(src_probe["duration_seconds"], 0)
        out_path = self.dir / "reuse_out.mp4"
        with self.assertRaises(RuntimeError) as ctx:
            saver.save_video(DegradedProxy(self.src), str(out_path),
                             "mp4:h264:aac", mode="fidelity")
        self.assertIn("回探失败", str(ctx.exception))
        self.assertFalse(out_path.exists())

    def test_stream_copy_preserves_audio_stream_header(self):
        # VID-A2 裁定翻转：双流 mkv 源的头参数透传完整，但流复制产物
        # 静默丢帧、首帧不可解，回探必须硬失败并删件；头参数断言只保留
        # 源文件基线（复制前 probe），不再对副本重探断言。
        src_path = self.dir / "dual.mkv"
        _encode_dual_mk(src_path)

        src_probe = probe.probe_video(str(src_path))
        self.assertTrue(src_probe["has_audio"])
        self.assertTrue(src_probe["audio_codec"])
        self.assertEqual(src_probe["sample_rate"], 22050)
        self.assertEqual(src_probe["channels"], 2)
        self.assertEqual(src_probe["width"], 64)
        self.assertEqual(src_probe["height"], 48)
        self.assertAlmostEqual(src_probe["frame_rate"], 10.0, delta=1e-6)
        out_path = self.dir / "dual_copy.mkv"
        with self.assertRaises(RuntimeError) as ctx:
            saver.save_video(DegradedProxy(src_path), str(out_path),
                             "mkv:h264:aac", mode="fidelity")
        self.assertIn("回探失败", str(ctx.exception))
        self.assertFalse(out_path.exists())

    def test_execute_fidelity_mismatch_raises_both_ends(self):
        with self.assertRaises(RuntimeError) as ctx:
            HjhSaveVideo.execute(FakeProxy(self.src), mode="fidelity",
                                      format="webm:av1:opus")
        self.assertIn("webm:av1:opus", str(ctx.exception))

    def test_validate_inputs_never_raises(self):
        # SMOKE-2-FIX：预检阶段链接输入以 None 传入，None 不再判缺失；
        # 原断言编码了旧 bug（None -> str），随退修同步翻转为 True。
        self.assertIs(HjhSaveVideo.validate_inputs(None), True)
        self.assertIsInstance(
            HjhSaveVideo.validate_inputs(object(), format="mkv:vp9:aac"),
            str)
        self.assertIsInstance(
            HjhSaveVideo.validate_inputs(object(), mode="fidelity",
                                              bit_depth=10), str)
        self.assertIs(
            HjhSaveVideo.validate_inputs(object()), True)


class _CorruptingWriteContainer:
    """写出容器代理：真实 mux 写出照常进行，仅在 ``with`` 块正常退出
    （文件已落盘）后按指定方式损坏落盘字节，模拟写出损坏内容。
    回探辅助保持真实实现，由真实 av 在损坏件上开文件/解码。"""

    def __init__(self, real_container, path, corrupt):
        self._real = real_container
        self._path = str(path)
        self._corrupt = corrupt

    def __getattr__(self, name):
        return getattr(self._real, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        result = self._real.__exit__(*exc_info)
        if exc_info[0] is None:  # 写出本身正常完成才损坏；写出抛错不介入
            self._corrupt(self._path)
        return result


def _make_corrupting_open(corrupt):
    """返回一个 ``av.open`` 替身：仅对 mode="w" 的打开包一层损坏代理，
    其余打开（源读取、回探）直通真实 ``av.open``。"""
    import av

    real_open = av.open

    def patched_open(path, *args, **kwargs):
        container = real_open(path, *args, **kwargs)
        mode = kwargs.get("mode", args[0] if args else "r")
        if mode == "w":
            return _CorruptingWriteContainer(container, path, corrupt)
        return container

    return patched_open


def _corrupt_output_with_garbage(path):
    Path(path).write_bytes(b"\x00\x01\x02not-a-video" * 16)


def _corrupt_output_truncate_75(path):
    data = Path(path).read_bytes()
    Path(path).write_bytes(data[: len(data) * 3 // 4])


@unittest.skipUnless(_has_av(), "PyAV not available in this environment")
class StreamCopyPostVerifyTests(unittest.TestCase):
    """VID-A2：流复制保存后回探——解码判据、删件硬报错与异常收敛。

    裁定 §⑤ 修订：当前 av 下所有流复制产物首帧不可解，"合法件成功"
    证据改由直接测回探辅助取得（非流复制直编文件）；流复制路径一律
    期望 RuntimeError + 输出已删除。
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.src = self.dir / "src.mp4"
        _encode_mp4(self.src)

    def test_verify_helper_passes_on_directly_encoded_file(self):
        # 非流复制的正常编码文件：首帧可解，回探通过且不删件。
        self.assertTrue(saver._verify_first_frame_decodable(str(self.src)))
        self.assertTrue(self.src.exists())

    def test_verify_helper_rejects_truncated_and_garbage(self):
        data = self.src.read_bytes()
        trunc = self.dir / "trunc.mp4"
        trunc.write_bytes(data[: max(16, len(data) // 4)])
        self.assertFalse(saver._verify_first_frame_decodable(str(trunc)))
        garbage = self.dir / "garbage.mp4"
        garbage.write_bytes(b"\x00\x01\x02not-a-video" * 16)
        self.assertFalse(saver._verify_first_frame_decodable(str(garbage)))
        self.assertFalse(
            saver._verify_first_frame_decodable(str(self.dir / "missing.mp4")))

    def test_legal_source_stream_copy_hard_fails_and_deletes(self):
        # 合法源经流复制亦应判失败（当前 av 预期终态）。
        out_path = self.dir / "copy_out.mp4"
        with self.assertRaises(RuntimeError) as ctx:
            saver.save_video(DegradedProxy(self.src), str(out_path),
                             "mp4:h264:aac", mode="fidelity")
        msg = str(ctx.exception)
        self.assertIn("回探失败", msg)
        self.assertIn("已删除半成品", msg)
        self.assertIn("specified", msg)
        self.assertFalse(out_path.exists())

    def test_mkv_dual_stream_stream_copy_hard_fails_and_deletes(self):
        # mkv 双流静默丢帧形态同样硬失败并删件。
        src_path = self.dir / "dual_src.mkv"
        _encode_dual_mk(src_path)
        out_path = self.dir / "dual_copy.mkv"
        with self.assertRaises(RuntimeError) as ctx:
            saver.save_video(DegradedProxy(src_path), str(out_path),
                             "mkv:h264:aac", mode="fidelity")
        self.assertIn("回探失败", str(ctx.exception))
        self.assertFalse(out_path.exists())

    def test_verify_failure_deletes_and_raises_prescribed_error(self):
        # 端到端：写出层落盘垃圾字节（真实 mux 写出完成后损坏），真实回探
        # 开文件即判失败；门必须删件并抛规定文案 RuntimeError。
        out_path = self.dir / "patched_out.mp4"
        with mock.patch("av.open",
                        side_effect=_make_corrupting_open(
                            _corrupt_output_with_garbage)):
            with self.assertRaises(RuntimeError) as ctx:
                saver.save_video(DegradedProxy(self.src), str(out_path),
                                 "mp4:h264:aac", mode="fidelity")
        msg = str(ctx.exception)
        self.assertIn("回探失败", msg)
        self.assertIn("已删除半成品", msg)
        self.assertIn("specified", msg)
        self.assertFalse(out_path.exists())

    def test_verify_exception_converges_to_runtime_error(self):
        # 端到端：写出层截断落盘件至 3/4——容器可开但首帧解码抛真实 av
        # 异常（实证：DecoderNotFoundError）；回探内部异常不得泄漏原始
        # 异常类型，须收敛为规定 RuntimeError 且删件。
        # 先对直编源件复演同一损坏形态，证明确属解码期异常而非开文件失败。
        import av

        trunc_copy = self.dir / "trunc_probe.mp4"
        trunc_copy.write_bytes(self.src.read_bytes())
        _corrupt_output_truncate_75(str(trunc_copy))
        with av.open(str(trunc_copy)) as container:
            video_streams = [s for s in container.streams
                             if isinstance(s, av.VideoStream)]
            self.assertTrue(video_streams)
            with self.assertRaises(av.error.FFmpegError):
                for _frame in container.decode(video=video_streams[0].index):
                    pass
        out_path = self.dir / "patched_raise_out.mp4"
        with mock.patch("av.open",
                        side_effect=_make_corrupting_open(
                            _corrupt_output_truncate_75)):
            with self.assertRaises(RuntimeError) as ctx:
                saver.save_video(DegradedProxy(self.src), str(out_path),
                                 "mp4:h264:aac", mode="fidelity")
        msg = str(ctx.exception)
        self.assertNotIn("Decoder not found", msg)
        self.assertNotIn("InvalidDataError", msg)
        self.assertIn("回探失败", msg)
        self.assertIn("已删除半成品", msg)
        self.assertFalse(out_path.exists())


# ---------------------------------------------------------------------------
# AV-H：无损编码循环（ffv1 / rawvideo）
# ---------------------------------------------------------------------------

import ast as _ast


class TensorProxy:
    """tensor-backed 假代理：暴露 get_bit_depth/get_color_space/
    get_components；记录 get_components 调用次数以验安全门。"""

    def __init__(self, images, *, bit_depth=8, color_space="sRGB",
                 alpha=None, audio=None, frame_rate=30):
        from fractions import Fraction

        self._images = images
        self._alpha = alpha
        self._audio = audio
        self._bit_depth = bit_depth
        self._color_space = color_space
        self._frame_rate = Fraction(frame_rate, 1)
        self.get_components_calls = 0
        self.save_to_calls = []

    def get_bit_depth(self):
        return self._bit_depth

    def get_color_space(self):
        return self._color_space

    def get_components(self):
        self.get_components_calls += 1
        return SimpleNamespace(images=self._images, alpha=self._alpha,
                               audio=self._audio,
                               frame_rate=self._frame_rate)

    def save_to(self, path, **kwargs):  # 无损格式绝不许触达
        self.save_to_calls.append((path, kwargs))


def _make_images(n=3, h=48, w=64):
    import torch

    frames = []
    for i in range(n):
        arr = np.zeros((h, w, 3), dtype=np.float32)
        arr[..., 0] = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        arr[..., 1] = 0.25 + 0.25 * i
        arr[..., 2] = 0.75 - 0.2 * i
        frames.append(torch.tensor(arr.tolist(), dtype=torch.float32))
    return torch.stack(frames)


def _make_audio(channels=2, samples=4410, rate=44100):
    import torch

    t = np.arange(samples, dtype=np.float32) / rate
    data = np.stack([np.sin(2 * np.pi * 440 * t) * 0.5] * channels)
    return {"waveform": torch.tensor(data.tolist(), dtype=torch.float32)[None],
            "sample_rate": rate}


def _decode_frame_count(path):
    import av

    with av.open(str(path)) as container:
        return len(list(container.decode(container.streams.video[0])))


@unittest.skipUnless(_has_av(), "PyAV not available in this environment")
class LosslessClassifyTests(unittest.TestCase):
    def test_lossless_matrix_shape(self):
        self.assertEqual(len(saver.LOSSLESS_FORMAT_MATRIX), 20)
        self.assertIn("mkv:ffv1:none", saver.LOSSLESS_FORMAT_MATRIX)
        self.assertIn("nut:rawvideo:pcm_s32le", saver.LOSSLESS_FORMAT_MATRIX)
        self.assertNotIn("avi:rawvideo:none", saver.LOSSLESS_FORMAT_MATRIX)
        self.assertNotIn("mkv:utvideo:none", saver.LOSSLESS_FORMAT_MATRIX)

    def test_classify_routing(self):
        kind, parsed = saver.classify_format("mkv:ffv1:flac")
        self.assertEqual((kind, parsed), ("lossless", ("mkv", "ffv1", "flac")))
        kind, parsed = saver.classify_format("mp4:h264:aac")
        self.assertEqual((kind, parsed), ("delegate", ("mp4", "h264", "aac")))
        with self.assertRaises(ValueError):
            saver.classify_format("mkv:hevc:aac")

    def test_lossless_in_specified_hard_error_no_file(self):
        out = Path(tempfile.mkdtemp()) / "x.mkv"
        with self.assertRaises(ValueError) as ctx:
            saver.save_video(TensorProxy(_make_images()),
                             str(out), "mkv:ffv1:none", mode="specified")
        self.assertIn("fidelity", str(ctx.exception))
        self.assertFalse(out.exists())


@unittest.skipUnless(_has_av(), "PyAV not available in this environment")
class LosslessEncodeTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def test_ffv1_flac_roundtrip_fields_and_frames(self):
        proxy = TensorProxy(_make_images(3), audio=_make_audio())
        result = saver.save_video(proxy, str(self.dir / "o.mkv"),
                                  "mkv:ffv1:flac", mode="fidelity",
                                  metadata={"prompt": '{"a": 1}'})
        self.assertEqual(result["encode_path"], "lossless_loop")
        self.assertEqual(result["pix_fmt"], "yuv420p")
        self.assertEqual(result["frames_encoded"], 3)
        self.assertIs(result["quality_applied"], False)
        self.assertIsNone(result["effective_crf"])
        self.assertTrue(result["source_has_audio"])
        self.assertEqual(proxy.save_to_calls, [])
        self.assertEqual(_decode_frame_count(self.dir / "o.mkv"), 3)

    def test_pcm_s16le_none_gates_both_directions(self):
        # 源有音频而请求 none -> 报错；源无音频而请求 pcm -> 报错。
        with self.assertRaises(ValueError):
            saver.save_video(TensorProxy(_make_images(), audio=_make_audio()),
                             str(self.dir / "a.mkv"), "mkv:ffv1:none",
                             mode="fidelity")
        with self.assertRaises(ValueError):
            saver.save_video(TensorProxy(_make_images()),
                             str(self.dir / "b.mkv"), "mkv:ffv1:pcm_s16le",
                             mode="fidelity")

    def test_safety_gate_rejects_proxy_without_accessors(self):
        proxy = FakeProxy(self.dir / "src.mp4")  # 无 get_bit_depth 等
        with self.assertRaises(ValueError) as ctx:
            saver.save_video(proxy, str(self.dir / "c.mkv"),
                             "mkv:ffv1:none", mode="fidelity")
        self.assertIn("tensor-backed", str(ctx.exception))
        self.assertFalse((self.dir / "c.mkv").exists())

    def test_mkv_rawvideo_10bit_rejected_nut_ok(self):
        proxy10 = TensorProxy(_make_images(2), bit_depth=10,
                              color_space="HDR PQ")
        with self.assertRaises(ValueError):
            saver.save_video(proxy10, str(self.dir / "d.mkv"),
                             "mkv:rawvideo:none", mode="fidelity")
        result = saver.save_video(TensorProxy(_make_images(2), bit_depth=10,
                                              color_space="HDR PQ"),
                                  str(self.dir / "e.nut"),
                                  "nut:rawvideo:none", mode="fidelity")
        self.assertEqual(result["pix_fmt"], "yuv420p10le")
        self.assertEqual(_decode_frame_count(self.dir / "e.nut"), 2)

    def test_ffv1_alpha_rejected(self):
        import torch

        alpha = torch.ones((2, 48, 64, 1), dtype=torch.float32)
        proxy = TensorProxy(_make_images(2), alpha=alpha)
        with self.assertRaises(ValueError) as ctx:
            saver.save_video(proxy, str(self.dir / "f.mkv"),
                             "mkv:ffv1:none", mode="fidelity")
        self.assertIn("yuva", str(ctx.exception))

    def test_geometry_change_mid_stream_deletes_half_finished(self):
        import torch

        frames = [_make_images(1)[0], _make_images(1, h=24, w=32)[0]]
        proxy = TensorProxy(frames)  # 列表逐帧迭代，形状中途变化应硬报错
        out = self.dir / "g.mkv"
        with self.assertRaises(ValueError):
            saver.save_video(proxy, str(out), "mkv:ffv1:none",
                             mode="fidelity")
        self.assertFalse(out.exists())

    def test_mkv_prompt_readback_case_insensitive(self):
        saver.save_video(TensorProxy(_make_images(2)),
                         str(self.dir / "h.mkv"), "mkv:ffv1:none",
                         mode="fidelity", metadata={"prompt": '{"node": 1}'})
        import av

        with av.open(str(self.dir / "h.mkv")) as container:
            keys = {k.lower(): v for k, v in container.metadata.items()}
        self.assertEqual(keys.get("prompt"), '{"node": 1}')

    def test_execute_info_envelope_new_fields(self):
        save_dir = Path(tempfile.mkdtemp())
        sys.modules["folder_paths"] = _make_folder_paths_stub(save_dir)
        try:
            proxy = TensorProxy(_make_images(2), audio=_make_audio())
            result = HjhSaveVideo.execute(
                proxy, mode="fidelity", format="mkv:ffv1:pcm_s24le")
            info = json.loads(result.args[1])
            self.assertEqual(set(info), set(io_nodes.SAVE_INFO_FIELDS))
            self.assertEqual(info["encode_path"], "lossless_loop")
            self.assertEqual(info["pix_fmt"], "yuv420p")
            self.assertEqual(info["frames_encoded"], 2)
            self.assertTrue(Path(info["saved_paths"][0]).exists())
        finally:
            sys.modules.pop("folder_paths", None)


def _make_audio_with_bad(pos, value, samples=9000, channels=2, rate=44100):
    """全零波形仅在 (channel 0, pos) 埋入一个非有限值，其余样本有限。"""
    import torch

    data = np.zeros((channels, samples), dtype=np.float32)
    data[0, pos] = value
    return {"waveform": torch.tensor(data.tolist(), dtype=torch.float32)[None],
            "sample_rate": rate}


def _make_amplitude_audio(amplitude=1.5, channels=2, samples=4410, rate=44100):
    """幅度 >1 的有限正弦波形（放行证据用），无 NaN/Inf。"""
    import torch

    t = np.arange(samples, dtype=np.float32) / rate
    data = np.stack([np.sin(2 * np.pi * 440 * t) * amplitude] * channels)
    return {"waveform": torch.tensor(data.tolist(), dtype=torch.float32)[None],
            "sample_rate": rate}


def _decode_audio_frames(path):
    import av

    with av.open(str(path)) as container:
        return list(container.decode(container.streams.audio[0]))


@unittest.skipUnless(_has_av(), "PyAV not available in this environment")
class LosslessFiniteGateTests(unittest.TestCase):
    """VID-A1：开文件前 NaN/Inf 有限性硬门；|x|>1 有限值放行不钳制。"""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def _assert_rejected_no_file(self, fmt, audio):
        out = self.dir / f"{fmt.replace(':', '_')}.mkv"
        with self.assertRaises(ValueError) as ctx:
            saver.save_video(TensorProxy(_make_images(2), audio=audio),
                             str(out), fmt, mode="fidelity")
        self.assertIn("non-finite", str(ctx.exception))
        self.assertFalse(out.exists(), f"rejected save left {out} behind")

    def test_flac_nan_rejected_no_file(self):
        self._assert_rejected_no_file(
            "mkv:ffv1:flac", _make_audio_with_bad(100, float("nan")))

    def test_flac_inf_rejected_no_file(self):
        self._assert_rejected_no_file(
            "mkv:ffv1:flac", _make_audio_with_bad(100, float("inf")))

    def test_pcm_s24le_nan_rejected_no_file(self):
        self._assert_rejected_no_file(
            "mkv:ffv1:pcm_s24le", _make_audio_with_bad(100, float("nan")))

    def test_pcm_s16le_nan_rejected_no_file(self):
        # 量化路径亦受门：门在开文件前，不依赖 _encode_lossless_audio 内处理。
        self._assert_rejected_no_file(
            "mkv:ffv1:pcm_s16le", _make_audio_with_bad(100, float("nan")))

    def test_nonfinite_beyond_first_chunk_rejected(self):
        # 非有限值位于 8192（超过首个 4096 分块）仍被拒：证明全量检查。
        self._assert_rejected_no_file(
            "mkv:ffv1:flac",
            _make_audio_with_bad(8192, float("nan"), samples=9000))

    def test_over_one_finite_flac_roundtrip_decodable(self):
        proxy = TensorProxy(_make_images(2), audio=_make_amplitude_audio(1.5))
        out = self.dir / "over_one_flac.mkv"
        result = saver.save_video(proxy, str(out), "mkv:ffv1:flac",
                                  mode="fidelity")
        self.assertTrue(result["source_has_audio"])
        frames = _decode_audio_frames(out)
        self.assertTrue(frames, "decoded flac audio stream is empty")
        total = sum(frame.samples for frame in frames)
        self.assertGreater(total, 0)

    def test_over_one_finite_pcm_s16le_quantize_clip(self):
        proxy = TensorProxy(_make_images(2), audio=_make_amplitude_audio(1.5))
        out = self.dir / "over_one_s16.mkv"
        saver.save_video(proxy, str(out), "mkv:ffv1:pcm_s16le",
                         mode="fidelity")
        frames = _decode_audio_frames(out)
        self.assertTrue(frames, "decoded pcm_s16le audio stream is empty")
        decoded = np.concatenate(
            [frame.to_ndarray().ravel() for frame in frames])
        # 1.5 幅值经 rint+clip 量化后顶到满量程 32767，证明 clip 既有行为保持。
        self.assertEqual(int(decoded.max()), 32767)
        self.assertEqual(int(decoded.min()), -32768)


class LosslessAstGuardTests(unittest.TestCase):
    """结构守卫：save_to 只在委托分支；av.open(mode='w') 只在
    _stream_copy_save 与无损分支；禁词模块级断言。"""

    def setUp(self):
        src = (_ROOT / "utils" / "video_saver.py").read_text(encoding="utf-8")
        self.tree = _ast.parse(src)
        self.src = src

    def _function_source_span(self, name):
        for node in _ast.walk(self.tree):
            if isinstance(node, _ast.FunctionDef) and node.name == name:
                return node.lineno, node.end_lineno
        raise AssertionError(f"function {name} not found")

    def _calls_save_to(self, func_name):
        for node in _ast.walk(self.tree):
            if isinstance(node, _ast.FunctionDef) and node.name == func_name:
                for sub in _ast.walk(node):
                    if isinstance(sub, _ast.Call):
                        fn = sub.func
                        if isinstance(fn, _ast.Name) and fn.id == "save_to":
                            return True
                        if isinstance(fn, _ast.Attribute) and fn.attr == "save_to":
                            return True
                return False
        raise AssertionError(f"function {func_name} not found")

    def test_save_to_only_in_delegation_function(self):
        self.assertTrue(self._calls_save_to("save_video"))
        self.assertFalse(self._calls_save_to("_lossless_encode_save"))
        self.assertFalse(self._calls_save_to("_stream_copy_save"))

    def test_av_open_write_only_in_two_branches(self):
        open_w_lines = [i + 1 for i, ln in enumerate(self.src.splitlines())
                        if 'mode="w"' in ln and "av.open(" in ln]
        self.assertEqual(len(open_w_lines), 2)
        copy_lo, copy_hi = self._function_source_span("_stream_copy_save")
        loss_lo, loss_hi = self._function_source_span("_lossless_encode_save")
        for ln in open_w_lines:
            self.assertTrue(copy_lo <= ln <= copy_hi or loss_lo <= ln <= loss_hi,
                            f"unexpected av.open(mode='w') at line {ln}")

    def test_flush_exactly_once_per_stream_in_lossless_branch(self):
        lo, hi = self._function_source_span("_lossless_encode_save")
        segment = "\n".join(self.src.splitlines()[lo - 1:hi])
        self.assertEqual(segment.count(".encode(None)"), 2)  # 视频 + 音频各一次

    def test_module_bans(self):
        for banned in ("torch.stack", "iio.imwrite", "BytesIO"):
            self.assertNotIn(banned, self.src)


@unittest.skipUnless(_has_av(), "PyAV not available in this environment")
class LosslessHeaderLabelTests(unittest.TestCase):
    """AV-H 退修：建流必须显式钉 pix_fmt，否则头标签被 muxer 默认协商。"""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def test_rawvideo_rgba_roundtrip_preserves_alpha(self):
        import torch

        for alpha_rank in ("3d", "2d"):
            with self.subTest(alpha_rank=alpha_rank):
                import numpy as np

                h, w, n = 48, 64, 2
                images = _make_images(n, h, w)
                ramp = np.linspace(0, 1, w, dtype=np.float32)
                alpha_vals = np.stack([
                    np.broadcast_to(ramp[None, :] * i + 0.25 * (1 - i),
                                    (h, w)).copy() for i in range(n)])
                if alpha_rank == "3d":
                    alpha = torch.tensor(alpha_vals[..., None].tolist(),
                                         dtype=torch.float32)
                else:
                    alpha = torch.tensor(alpha_vals.tolist(),
                                         dtype=torch.float32)
                proxy = TensorProxy(images, alpha=alpha)
                out = self.dir / f"rgba_{alpha_rank}.mkv"
                result = saver.save_video(proxy, str(out),
                                          "mkv:rawvideo:none", mode="fidelity")
                self.assertEqual(result["pix_fmt"], "rgba")
                import av

                with av.open(str(out)) as container:
                    header_label = container.streams.video[0].pix_fmt
                    frames = list(container.decode(container.streams.video[0]))
                self.assertEqual(header_label, "rgba")
                self.assertEqual(len(frames), n)
                for i, frame in enumerate(frames):
                    decoded = frame.to_ndarray(format="rgba")[..., 3].astype(
                        np.int32)
                    expected = np.rint(alpha_vals[i] * 255).astype(np.int32)
                    self.assertLessEqual(
                        int(np.max(np.abs(decoded - expected))), 1,
                        f"alpha mismatch frame {i}")

    def test_nut_rawvideo_10bit_probe_header_label(self):
        proxy = TensorProxy(_make_images(2), bit_depth=10,
                            color_space="HDR PQ")
        out = self.dir / "ten.nut"
        saver.save_video(proxy, str(out), "nut:rawvideo:none",
                         mode="fidelity")
        import av

        with av.open(str(out)) as container:
            header_label = container.streams.video[0].pix_fmt
        # 重探容器头标签（非仅 info 返回值）
        self.assertEqual(header_label, "yuv420p10le")


# ---------------------------------------------------------------------------
# SMOKE-2-FIX：预检 None 守卫退修回归
# ---------------------------------------------------------------------------


class SaveVideoValidateNoneGuardTests(unittest.TestCase):
    """ComfyUI 预检阶段链接输入以 None 传入，validate_inputs 不得误判。

    真实服务器 SMOKE-2 首跑即因 `video is None` 守卫把合法的
    HjhLoadVideo -> HjhSaveVideo 链路在 /prompt 预检阶段拒掉；退修后
    None 只放行字面量字段预检，缺失判定留给执行期。
    """

    def test_none_video_passes_prevalidation(self):
        self.assertIs(HjhSaveVideo.validate_inputs(video=None), True)

    def test_literal_field_errors_still_returned(self):
        bad_mode = HjhSaveVideo.validate_inputs(video=None, mode="bogus")
        self.assertIsInstance(bad_mode, str)
        self.assertIn("invalid save video input", bad_mode)

        off_matrix = HjhSaveVideo.validate_inputs(
            video=None, format="mkv:vp9:aac")
        self.assertIsInstance(off_matrix, str)
        self.assertIn("invalid save video input", off_matrix)

        lossless_specified = HjhSaveVideo.validate_inputs(
            video=None, mode="specified", format="mkv:ffv1:none")
        self.assertIsInstance(lossless_specified, str)
        self.assertIn("requires fidelity mode", lossless_specified)

    def test_normal_params_return_true(self):
        self.assertIs(
            HjhSaveVideo.validate_inputs(video=object()), True)
        self.assertIs(
            HjhSaveVideo.validate_inputs(
                video="source.mkv", mode="fidelity",
                format="mkv:ffv1:flac"), True)


def _item_id(item):
    """真实 IO 用 .id，桩用 .name —— 双形态取输入 / 输出标识。"""
    return getattr(item, "id", None) or getattr(item, "name", None)


def _item_value(item, key):
    """真实 IO 用属性（.default/.options），桩用 .kwargs 字典。"""
    if hasattr(item, key):
        return getattr(item, key)
    return item.kwargs.get(key)


class _DimensionalProxy(FakeProxy):
    """带 get_dimensions 的假代理，模拟真实 VideoFromFile 的尺寸面。"""

    def __init__(self, source_path, dimensions=(32, 24)):
        super().__init__(source_path)
        self._dimensions = dimensions

    def get_dimensions(self):
        return self._dimensions


class SupersetT3Tests(unittest.TestCase):
    """T3 save-video-superset：is_output_node / ui 载荷 / 五元组 /
    默认值 / metadata 双门控（S-V1/S-V2/S-V3/S-V4/S-V5/S-V7）。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self._old_folder_paths = sys.modules.get("folder_paths")
        self.stub = _make_folder_paths_stub(self.dir)
        sys.modules["folder_paths"] = self.stub
        self.addCleanup(self._restore_folder_paths)
        self.src = self.dir / "src.mp4"
        _encode_mp4(self.src)

    def _restore_folder_paths(self):
        if self._old_folder_paths is not None:
            sys.modules["folder_paths"] = self._old_folder_paths
        else:
            sys.modules.pop("folder_paths", None)

    def test_schema_is_output_node_default_and_first_output_name(self):
        schema = HjhSaveVideo.define_schema()
        # 真实 IO dataclass 实例属性；桩 _Schema 以 kwargs 吸收声明。
        is_output = getattr(schema, "is_output_node", None)
        if is_output is None:
            is_output = schema.kwargs.get("is_output_node")
        self.assertIs(is_output, True)
        inputs = {_item_id(item): item for item in schema.inputs}
        self.assertEqual(_item_value(inputs["filename_prefix"], "default"),
                         "video/ComfyUI")
        self.assertEqual(len(schema.outputs), 3)
        first = schema.outputs[0]
        self.assertEqual(
            getattr(first, "display_name", None)
            or (first.args[0] if first.args else None),
            "video")
        self.assertEqual(_item_id(first) or (first.args[0] if first.args else None),
                         "video")
        self.assertEqual(_item_id(schema.outputs[1]), "save_info")
        self.assertEqual(
            inspect.signature(HjhSaveVideo.execute).parameters[
                "filename_prefix"].default,
            "video/ComfyUI")

    def test_execute_returns_preview_video_ui_single_artifact(self):
        proxy = FakeProxy(self.src)
        out = HjhSaveVideo.execute(proxy, prompt='{"nodes": {}}')
        self.assertIs(out.args[0], proxy)  # 首端口原样透传
        info = json.loads(out.args[1])
        self.assertEqual(list(info.keys()), list(io_nodes.SAVE_INFO_FIELDS))
        self.assertIsNotNone(out.ui)
        payload = out.ui.as_dict()
        self.assertIn("images", payload)
        entry = payload["images"][0]
        self.assertEqual(entry["filename"],
                         os.path.basename(info["saved_paths"][0]))
        self.assertEqual(entry["type"], "output")
        # 自落盘唯一：除源文件外仅一份产物（ui 不经 helper 重存）。
        self.assertEqual(len(list(self.dir.glob("*.mp4"))), 2)
        self.assertTrue(Path(info["saved_paths"][0]).exists())

    def test_execute_passes_dimensions_via_five_tuple(self):
        proxy = _DimensionalProxy(self.src, dimensions=(640, 360))
        HjhSaveVideo.execute(proxy)
        prefix, output_dir, width, height = self.stub.calls[-1]
        self.assertEqual((width, height), (640, 360))
        self.assertEqual(prefix, "video/ComfyUI")
        # 五元组第二参须为目录路径字符串，与 get_output_directory() 一致，
        # 而非 FolderType / None（T8 §5 黄项补断言）。
        self.assertIsInstance(output_dir, str)
        self.assertEqual(output_dir, self.stub.get_output_directory())
        # 无 get_dimensions 的代理回落 (0, 0)，不阻断保存。
        HjhSaveVideo.execute(FakeProxy(self.src))
        _, _, width, height = self.stub.calls[-1]
        self.assertEqual((width, height), (0, 0))

    def test_execute_default_prefix_basename_and_counter(self):
        proxy = FakeProxy(self.src)
        out = HjhSaveVideo.execute(proxy)
        info = json.loads(out.args[1])
        # 五元组 filename=basename("video/ComfyUI") + counter 100 起始。
        self.assertEqual(os.path.basename(info["saved_paths"][0]),
                         "ComfyUI_00100.mp4")

    def test_host_disable_metadata_gate_blocks_embedding(self):
        try:
            from comfy.cli_args import args as host_args
        except Exception:  # noqa: BLE001 - 宿主缺席时本例不适用
            self.skipTest("comfy.cli_args unavailable")
        with mock.patch.object(host_args, "disable_metadata", True):
            proxy = FakeProxy(self.src)
            out = HjhSaveVideo.execute(proxy, META=True,
                                            prompt='{"nodes": {}}')
            self.assertIsNone(proxy.calls[0][1]["metadata"])
            self.assertIs(json.loads(out.args[1])["metadata_embedded"], False)
        with mock.patch.object(host_args, "disable_metadata", False):
            proxy = FakeProxy(self.src)
            out = HjhSaveVideo.execute(proxy, META=True,
                                            prompt='{"nodes": {}}')
            self.assertEqual(proxy.calls[0][1]["metadata"],
                             {"prompt": '{"nodes": {}}'})
            self.assertIs(json.loads(out.args[1])["metadata_embedded"], True)
        # META=False 单独关闭亦不嵌入。
        proxy = FakeProxy(self.src)
        out = HjhSaveVideo.execute(proxy, META=False,
                                        prompt='{"nodes": {}}')
        self.assertIsNone(proxy.calls[0][1]["metadata"])
        self.assertIs(json.loads(out.args[1])["metadata_embedded"], False)

    def test_ui_construction_failure_degrades_without_losing_output(self):
        proxy = FakeProxy(self.src)
        with mock.patch.object(io_nodes.ui, "PreviewVideo",
                               side_effect=RuntimeError("ui boom")):
            out = HjhSaveVideo.execute(proxy, prompt='{"nodes": {}}')
        self.assertIsNone(getattr(out, "ui", None))
        self.assertIs(out.args[0], proxy)
        info = json.loads(out.args[1])
        self.assertTrue(Path(info["saved_paths"][0]).exists())
        self.assertEqual(len(proxy.calls), 1)


class _FakeDCInput:
    """DynamicCombo.Input 记录型替身：与桩 _Input 同口径存 kwargs。"""

    def __init__(self, name, **kwargs):
        self.name = name
        self.kwargs = kwargs


class _FakeDCOption:
    def __init__(self, key, inputs):
        self.key = key
        self.inputs = inputs


class _FakeDynamicCombo:
    Input = _FakeDCInput
    Option = _FakeDCOption


class DynamicComboT6Tests(unittest.TestCase):
    """T6 dynamiccombo-parity（视频）：format 改 DynamicCombo + codec 子输入；
    无损矩阵平铺保留；dict/str 双形态 execute / validate_inputs；无
    DynamicCombo 时降级平铺 Combo 不崩溃。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self._old_folder_paths = sys.modules.get("folder_paths")
        sys.modules["folder_paths"] = _make_folder_paths_stub(self.dir)
        self.addCleanup(self._restore_folder_paths)
        self.src = self.dir / "src.mp4"
        _encode_mp4(self.src)

    def _restore_folder_paths(self):
        if self._old_folder_paths is not None:
            sys.modules["folder_paths"] = self._old_folder_paths
        else:
            sys.modules.pop("folder_paths", None)

    def test_define_schema_dynamiccombo_option_structure(self):
        with mock.patch.object(io_nodes.IO, "DynamicCombo",
                               _FakeDynamicCombo):
            schema = HjhSaveVideo.define_schema()
        inputs = {_item_id(item): item for item in schema.inputs}
        self.assertEqual(
            list(inputs),
            ["video", "mode", "format", "quality", "META", "filename_prefix",
             "suffix_quality", "bit_depth", "color_space", "preset"])
        fmt = inputs["format"]
        self.assertIsInstance(fmt, _FakeDCInput)
        by_key = {opt.key: opt for opt in fmt.kwargs["options"]}
        # 容器选项各带一个 codec 子输入：auto/mkv 含 prores、webm 仅
        # auto/av1、mov 仅 prores 且子输入默认 prores（官方 v0.50.0 同款）。
        # 子输入仍由真实 IO.Combo 构造，用双形态辅助取标识与值。
        for container, expected, default in (
                ("auto", ["auto", "h264", "av1", "prores"], "auto"),
                ("mp4", ["auto", "h264", "av1"], "auto"),
                ("mkv", ["auto", "h264", "av1", "prores"], "auto"),
                ("webm", ["auto", "av1"], "auto"),
                ("mov", ["prores"], "prores")):
            sub = by_key[container].inputs
            self.assertEqual(len(sub), 1, container)
            self.assertEqual(_item_id(sub[0]), "codec")
            self.assertEqual(_item_value(sub[0], "options"), expected)
            self.assertEqual(_item_value(sub[0], "default"), default)
        # 无损矩阵平铺字符串保留，子输入为空。
        lossless_keys = [key for key in by_key
                         if key not in io_nodes._CONTAINER_CODEC_OPTIONS]
        self.assertEqual(set(lossless_keys), set(saver.LOSSLESS_FORMAT_MATRIX))
        for key in lossless_keys:
            self.assertEqual(by_key[key].inputs, [])
        # 顶层 mode / bit_depth / color_space / preset / quality 不变。
        self.assertEqual(_item_value(inputs["mode"], "options"),
                         ["fidelity", "specified"])
        self.assertEqual(_item_value(inputs["bit_depth"], "options"),
                         ["auto", 8, 10])
        self.assertEqual(_item_value(inputs["color_space"], "options"),
                         ["auto", "sRGB", "HDR", "HDR PQ"])
        self.assertEqual(_item_value(inputs["preset"], "options"),
                         ["auto", "veryfast", "fast", "medium", "slow"])

    def test_define_schema_falls_back_without_dynamiccombo(self):
        with mock.patch.object(io_nodes.IO, "DynamicCombo", None):
            schema = HjhSaveVideo.define_schema()
        inputs = {_item_id(item): item for item in schema.inputs}
        fmt_options = _item_value(inputs["format"], "options")
        self.assertFalse(fmt_options and hasattr(fmt_options[0], "key"))
        self.assertEqual(_item_value(inputs["format"], "default"),
                         "mp4:h264:aac")
        self.assertEqual(set(fmt_options),
                         set(saver.FORMAT_MATRIX)
                         | set(saver.LOSSLESS_FORMAT_MATRIX))

    def test_execute_dict_container_codec_delegates(self):
        proxy = FakeProxy(self.src)
        out = HjhSaveVideo.execute(
            proxy, format={"format": "mp4", "codec": "h264"})
        self.assertIs(out.args[0], proxy)
        _, kwargs = proxy.calls[0]
        self.assertEqual(kwargs["format"], "mp4")
        self.assertEqual(kwargs["codec"], "h264")
        info = json.loads(out.args[1])
        self.assertEqual(list(info.keys()), list(io_nodes.SAVE_INFO_FIELDS))
        self.assertEqual(info["format_requested"], "mp4:h264:aac")
        self.assertEqual(Path(info["saved_paths"][0]).suffix, ".mp4")

    def test_execute_dict_webm_av1_synthesizes_opus_track(self):
        proxy = FakeProxy(self.src)
        out = HjhSaveVideo.execute(
            proxy, format={"format": "webm", "codec": "av1"})
        info = json.loads(out.args[1])
        self.assertEqual(info["format_requested"], "webm:av1:opus")
        self.assertEqual(Path(info["saved_paths"][0]).suffix, ".webm")

    def test_execute_dict_auto_codec_uses_container_default(self):
        proxy = FakeProxy(self.src)
        out = HjhSaveVideo.execute(
            proxy, format={"format": "mkv", "codec": "auto"})
        self.assertEqual(json.loads(out.args[1])["format_requested"],
                         "mkv:h264:aac")
        # codec 缺省亦走 auto -> 容器默认。
        out = HjhSaveVideo.execute(proxy, format={"format": "webm"})
        self.assertEqual(json.loads(out.args[1])["format_requested"],
                         "webm:av1:opus")

    def test_execute_dict_auto_container_follows_codec(self):
        proxy = FakeProxy(self.src)
        out = HjhSaveVideo.execute(
            proxy, format={"format": "auto", "codec": "av1"})
        self.assertEqual(json.loads(out.args[1])["format_requested"],
                         "webm:av1:opus")
        out = HjhSaveVideo.execute(
            proxy, format={"format": "auto", "codec": "h264"})
        self.assertEqual(json.loads(out.args[1])["format_requested"],
                         "mp4:h264:aac")

    def test_execute_dict_mov_prores_delegates_without_crf_preset(self):
        proxy = FakeProxy(self.src)
        out = HjhSaveVideo.execute(
            proxy, format={"format": "mov", "codec": "prores"}, preset="slow")
        _, kwargs = proxy.calls[0]
        self.assertEqual(kwargs["format"], "mov")
        self.assertEqual(kwargs["codec"], "prores")
        self.assertIsNone(kwargs["crf"])
        self.assertIsNone(kwargs["preset"])
        info = json.loads(out.args[1])
        self.assertEqual(info["format_requested"], "mov:prores:aac")
        self.assertFalse(info["quality_applied"])
        self.assertIsNone(info["effective_crf"])
        self.assertEqual(Path(info["saved_paths"][0]).suffix, ".mov")

    def test_execute_dict_auto_prores_maps_to_mov(self):
        proxy = FakeProxy(self.src)
        out = HjhSaveVideo.execute(
            proxy, format={"format": "auto", "codec": "prores"})
        _, kwargs = proxy.calls[0]
        self.assertEqual(kwargs["format"], "mov")
        self.assertEqual(kwargs["codec"], "prores")
        self.assertIsNone(kwargs["crf"])
        self.assertIsNone(kwargs["preset"])
        info = json.loads(out.args[1])
        self.assertEqual(info["format_requested"], "mov:prores:aac")
        self.assertFalse(info["quality_applied"])
        self.assertIsNone(info["effective_crf"])

    def test_execute_dict_mov_auto_codec_defaults_prores(self):
        proxy = FakeProxy(self.src)
        out = HjhSaveVideo.execute(
            proxy, format={"format": "mov", "codec": "auto"})
        self.assertEqual(json.loads(out.args[1])["format_requested"],
                         "mov:prores:aac")

    @unittest.skipUnless(_has_av(), "PyAV not available in this environment")
    def test_execute_dict_lossless_flat_string_passes_through(self):
        proxy = TensorProxy(_make_images(2))
        out = HjhSaveVideo.execute(
            proxy, mode="fidelity",
            format={"format": "mkv:ffv1:none"})
        info = json.loads(out.args[1])
        self.assertEqual(info["format_requested"], "mkv:ffv1:none")
        self.assertEqual(info["encode_path"], "lossless_loop")
        self.assertTrue(Path(info["saved_paths"][0]).exists())

    def test_execute_dict_invalid_payload_hard_error_no_file(self):
        for bad in ({"format": "avi", "codec": "h264"},
                    {"format": "mp4", "codec": "hevc"},
                    {}, {"codec": "h264"}):
            with self.subTest(payload=bad):
                with self.assertRaises(RuntimeError):
                    HjhSaveVideo.execute(FakeProxy(self.src),
                                              format=bad)

    def test_validate_inputs_dict_and_str_dual_form(self):
        self.assertIs(HjhSaveVideo.validate_inputs(
            object(), format={"format": "mp4", "codec": "h264"}), True)
        self.assertIs(HjhSaveVideo.validate_inputs(
            object(), format={"format": "webm", "codec": "av1"}), True)
        self.assertIs(HjhSaveVideo.validate_inputs(
            object(), mode="fidelity",
            format={"format": "mkv:ffv1:flac"}), True)
        # str 形态零变化。
        self.assertIs(HjhSaveVideo.validate_inputs(
            object(), format="mkv:ffv1:flac", mode="fidelity"), True)
        for bad in ({"format": "mp4", "codec": "hevc"},
                    {"format": "avi", "codec": "h264"},
                    {"format": "mkv:ffv1:none"},  # specified 下无损拒
                    ):
            with self.subTest(payload=bad):
                self.assertIsInstance(
                    HjhSaveVideo.validate_inputs(object(), format=bad),
                    str)
        err = HjhSaveVideo.validate_inputs(
            object(), format={"format": "mkv:ffv1:none"})
        self.assertIn("requires fidelity mode", err)

    def test_normalize_format_input_unit(self):
        self.assertEqual(
            io_nodes._video_normalize_format_input("mp4:h264:aac"),
            "mp4:h264:aac")
        self.assertEqual(
            io_nodes._video_normalize_format_input({"format": "mkv:ffv1:flac"}),
            "mkv:ffv1:flac")
        self.assertEqual(
            io_nodes._video_normalize_format_input(
                {"format": "mkv", "codec": "av1"}),
            "mkv:av1:aac")
        self.assertEqual(
            io_nodes._video_normalize_format_input(
                {"format": "auto", "codec": "prores"}),
            "mov:prores:aac")
        self.assertEqual(
            io_nodes._video_normalize_format_input(
                {"format": "mov", "codec": "auto"}),
            "mov:prores:aac")
        self.assertEqual(
            io_nodes._video_normalize_format_input(
                {"format": "mkv", "codec": "prores"}),
            "mkv:prores:aac")
        with self.assertRaises(ValueError):
            io_nodes._video_normalize_format_input({"format": "mp4",
                                                 "codec": "prores"})
        with self.assertRaises(ValueError):
            io_nodes._video_normalize_format_input({"format": "webm",
                                                 "codec": "prores"})
        with self.assertRaises(ValueError):
            io_nodes._video_normalize_format_input({"format": "mp4",
                                                 "codec": "vp9"})
        with self.assertRaises(ValueError):
            io_nodes._video_normalize_format_input(None)


def _io_type_of(item):
    """输出端口 io_type：真实 IO 用 get_io_type() / .io_type，桩无此面返回 None。"""
    getter = getattr(item, "get_io_type", None)
    if callable(getter):
        try:
            return getter()
        except Exception:  # noqa: BLE001 - 取不到类型按桩环境处理
            return None
    return getattr(item, "io_type", None)


def _output_name_of(item):
    """输出端口名：真实 IO 取 .display_name/.id，桩取首位置参数。"""
    return (getattr(item, "display_name", None)
            or getattr(item, "id", None)
            or (item.args[0] if getattr(item, "args", None) else None))


class _RecordingStringNamespace:
    """替身 IO.String：Output 记录位置参数与 kwargs 并回显命名空间对象。"""

    def __init__(self):
        self.calls = []

    def Output(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return SimpleNamespace(name=args[0] if args else None, kwargs=kwargs)


class JsonCallbackTests(unittest.TestCase):
    """JSON 回调输出对齐：第三端口 save_info_json（JSON 类型）追加，
    端口顺序与 save_info String 端口不动；_json_output 在无 Custom /
    Custom 调用异常时降级 String.Output 不崩溃；execute 第三返回值
    与第二返回值同值且 SAVE_INFO_FIELDS 闭集不变。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self._old_folder_paths = sys.modules.get("folder_paths")
        sys.modules["folder_paths"] = _make_folder_paths_stub(self.dir)
        self.addCleanup(self._restore_folder_paths)
        self.src = self.dir / "src.mp4"
        _encode_mp4(self.src)

    def _restore_folder_paths(self):
        if self._old_folder_paths is not None:
            sys.modules["folder_paths"] = self._old_folder_paths
        else:
            sys.modules.pop("folder_paths", None)

    def test_schema_third_output_is_json_save_info_json(self):
        schema = HjhSaveVideo.define_schema()
        self.assertEqual(len(schema.outputs), 3)
        self.assertEqual(_output_name_of(schema.outputs[1]), "save_info")
        third = schema.outputs[2]
        self.assertEqual(_output_name_of(third), "save_info_json")
        io_type = _io_type_of(third)
        if io_type is None:
            # 桩 IO 环境：_json_output 降级为 String.Output，名与 tooltip 保真。
            self.assertEqual(third.args[0], "save_info_json")
            self.assertIn("ReturnPost", third.kwargs.get("tooltip", ""))
        else:
            self.assertEqual(io_type, "JSON")
            self.assertIn("ReturnPost", getattr(third, "tooltip", ""))

    def test_json_output_falls_back_without_custom_attribute(self):
        string_ns = _RecordingStringNamespace()
        fake_io = SimpleNamespace(String=string_ns)  # 无 Custom 属性
        with mock.patch.object(io_nodes, "IO", fake_io):
            out = io_nodes._json_output(
                "save_info_json",
                tooltip="落盘结果 JSON（可直连 ReturnPost 回调节点）")
        self.assertEqual(out.name, "save_info_json")
        self.assertIn("ReturnPost", out.kwargs.get("tooltip", ""))
        self.assertEqual(string_ns.calls[0][0], ("save_info_json",))

    def test_json_output_falls_back_when_custom_raises(self):
        def _boom(_io_type):
            raise RuntimeError("factory unavailable")

        string_ns = _RecordingStringNamespace()
        fake_io = SimpleNamespace(Custom=_boom, String=string_ns)
        with mock.patch.object(io_nodes, "IO", fake_io):
            out = io_nodes._json_output("save_info_json", tooltip="t")
        self.assertEqual(out.name, "save_info_json")

    def test_execute_third_return_equals_second_and_keeps_fields(self):
        proxy = FakeProxy(self.src)
        out = HjhSaveVideo.execute(proxy)
        self.assertEqual(len(out.args), 3)
        self.assertEqual(out.args[2], out.args[1])  # 同值 JSON 字符串
        info = json.loads(out.args[2])
        self.assertEqual(list(info.keys()), list(io_nodes.SAVE_INFO_FIELDS))
        self.assertEqual(len(info), 17)
        self.assertIsInstance(info["saved_paths"], list)
        self.assertTrue(info["saved_paths"])
        self.assertTrue(Path(info["saved_paths"][0]).exists())


if __name__ == "__main__":
    unittest.main()
