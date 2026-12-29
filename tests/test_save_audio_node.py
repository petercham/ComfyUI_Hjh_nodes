"""HjhSaveAudio 节点测试（AV-3 第二部分）。

以文件路径加载 ``io_nodes.py``（回退分支按文件加载 loader/saver/resolver），
sys.modules 注入带 ``get_save_image_path`` 的 folder_paths 桩，绕开父包；
comfy_api 不可用时节点回退鸭子类型 IO 桩。仅 embedded python 下运行。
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
import torch

_ROOT = Path(__file__).resolve().parent.parent


def _make_folder_paths_stub(save_dir):
    """五元组宿主签名桩：(prefix, output_dir, width, height) -> 五元组。

    仿宿主 ``get_save_image_path``：filename 取规范化 prefix 的 basename，
    subfolder 取 dirname，full_folder 含 subfolder，第五返回规范化 prefix；
    调用记录经 ``calls`` 暴露供 T4 dimensions / output_dir 断言。
    """
    class _FolderType:
        output = "output"

    state = {"counter": 100, "calls": []}

    def get_save_image_path(filename_prefix, output_dir, width=0, height=0):
        state["calls"].append((filename_prefix, output_dir, width, height))
        counter = state["counter"]
        state["counter"] += 1
        normalized = os.path.normpath(filename_prefix)
        subfolder = os.path.dirname(normalized)
        full_folder = os.path.join(str(save_dir), subfolder) if subfolder else str(save_dir)
        # 宿主 get_save_image_path 缺目录时自建（folder_paths.py:572-573）。
        os.makedirs(full_folder, exist_ok=True)
        return full_folder, os.path.basename(normalized), counter, subfolder, normalized

    return SimpleNamespace(
        FolderType=_FolderType,
        get_save_image_path=get_save_image_path,
        get_output_directory=lambda: str(save_dir),
        get_annotated_filepath=lambda name, default_dir=None: name,
        get_full_path=lambda folder_name, filename=None: filename if filename is not None else folder_name,
        calls=state["calls"],
    )


# 加载期 path_resolver 需要 folder_paths 存在；setUp 中会替换为指向临时目录的桩。
sys.modules.setdefault("folder_paths", _make_folder_paths_stub(Path.cwd()))


def _load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


io_nodes = _load_by_path("io_nodes_save_under_test", _ROOT / "io_nodes.py")
HjhSaveAudio = io_nodes.HjhSaveAudio
saver = io_nodes.audio_saver


def _sine(amp=0.5, freq=440.0, rate=44100, samples=8192, channels=2):
    t = np.arange(samples, dtype=np.float32) / rate
    return np.stack(
        [np.sin(2 * np.pi * freq * (1 + 0.1 * c) * t) * amp for c in range(channels)]
    ).astype(np.float32)


def _audio(arr, rate=44100):
    return {
        "waveform": torch.tensor(arr.tolist(), dtype=torch.float32)[None],
        "sample_rate": int(rate),
    }


def _item_id(item):
    """真实 IO 用 .id，桩用 .name —— 双形态取输入 / 输出标识。"""
    return getattr(item, "id", None) or getattr(item, "name", None)


def _item_value(item, key):
    """真实 IO 用属性（.default/.options），桩用 .kwargs 字典。"""
    if hasattr(item, key):
        return getattr(item, key)
    return item.kwargs.get(key)


def _output_name(item):
    """输出端口名：真实 IO 取 .id/.display_name，桩取首位置参数。"""
    return (getattr(item, "display_name", None)
            or getattr(item, "id", None)
            or (item.args[0] if getattr(item, "args", None) else None))


class SchemaTests(unittest.TestCase):
    def test_define_schema_fields_and_defaults(self):
        schema = HjhSaveAudio.define_schema()
        self.assertEqual(schema.node_id, "HjhSaveAudio")
        inputs = {_item_id(item): item for item in schema.inputs}
        self.assertEqual(
            list(inputs),
            ["audio", "mode", "format", "quality", "META",
             "filename_prefix", "suffix_quality", "include_legacy_formats"],
        )
        self.assertEqual(_item_value(inputs["mode"], "options"),
                         ["fidelity", "specified"])
        self.assertEqual(_item_value(inputs["mode"], "default"), "specified")
        # T6：真实 IO 走 DynamicCombo（Option.key，无 default）；桩 / 降级
        # 走平铺 Combo（options + default）。默认对齐后 GUI 默认即首 Option
        # flac:flac，降级 Combo default 同取 DEFAULT_FORMAT。
        fmt_options = _item_value(inputs["format"], "options")
        if fmt_options and hasattr(fmt_options[0], "key"):
            self.assertEqual(fmt_options[0].key, "flac:flac")
            self.assertIn("wav:pcm_f32le", [opt.key for opt in fmt_options])
        else:
            self.assertEqual(_item_value(inputs["format"], "default"),
                             "flac:flac")
            self.assertIn("wav:pcm_f32le", fmt_options)
        self.assertEqual(_item_value(inputs["quality"], "default"), 1.0)
        self.assertEqual(_item_value(inputs["quality"], "min"), 0.0)
        self.assertEqual(_item_value(inputs["quality"], "max"), 1.0)
        self.assertIs(_item_value(inputs["META"], "default"), True)
        self.assertEqual(_item_value(inputs["filename_prefix"], "default"),
                         "audio/ComfyUI")
        self.assertIs(_item_value(inputs["suffix_quality"], "default"), False)
        self.assertIs(_item_value(inputs["include_legacy_formats"], "default"), False)
        self.assertEqual(len(schema.outputs), 3)
        self.assertEqual(_output_name(schema.outputs[0]), "audio")
        self.assertEqual(_output_name(schema.outputs[1]), "save_info")


class ExecuteTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self._old_folder_paths = sys.modules.get("folder_paths")
        sys.modules["folder_paths"] = _make_folder_paths_stub(self.dir)
        self.addCleanup(self._restore_folder_paths)

    def _restore_folder_paths(self):
        if self._old_folder_paths is not None:
            sys.modules["folder_paths"] = self._old_folder_paths
        else:
            sys.modules.pop("folder_paths", None)

    def test_execute_default_writes_flac_with_info_envelope(self):
        src = _sine(channels=2)
        audio = _audio(src)
        out = HjhSaveAudio.execute(audio)
        self.assertIs(out.args[0], audio)  # 原样透传
        info = json.loads(out.args[1])
        self.assertEqual(list(info.keys()), list(saver.INFO_FIELDS))
        self.assertEqual(info["mode"], "specified")
        self.assertEqual(info["format_requested"], "flac:flac")
        self.assertEqual(info["format_effective"], "flac:flac")
        self.assertEqual(info["sample_rate"], 44100)
        self.assertEqual(info["channels"], 2)
        self.assertAlmostEqual(info["duration_seconds"], 8192 / 44100, places=9)
        self.assertTrue(info["quality_applied"])
        self.assertIsNone(info["effective_bit_rate"])
        self.assertEqual(info["effective_compression_level"], 8)
        saved = Path(info["saved_paths"][0])
        self.assertTrue(saved.exists() and saved.suffix == ".flac")

    def test_execute_explicit_fidelity_wav_unchanged_by_default_alignment(self):
        # 显式 fidelity + wav:pcm_f32le 钉死 fidelity 分支不受默认值改动影响。
        out = HjhSaveAudio.execute(
            _audio(_sine(channels=2)), mode="fidelity", format="wav:pcm_f32le")
        info = json.loads(out.args[1])
        self.assertEqual(info["mode"], "fidelity")
        self.assertEqual(info["format_requested"], "wav:pcm_f32le")
        self.assertEqual(info["format_effective"], "wav:pcm_f32le")
        self.assertFalse(info["quality_applied"])
        self.assertIsNone(info["effective_compression_level"])
        saved = Path(info["saved_paths"][0])
        self.assertTrue(saved.exists() and saved.suffix == ".wav")

    def test_execute_specified_mp3_reports_bit_rate(self):
        out = HjhSaveAudio.execute(
            _audio(_sine(channels=2)), mode="specified", format="mp3:mp3", quality=0.75)
        info = json.loads(out.args[1])
        self.assertEqual(info["format_effective"], "mp3:mp3")
        self.assertTrue(info["quality_applied"])
        self.assertEqual(info["effective_bit_rate"], 192000)
        self.assertTrue(Path(info["saved_paths"][0]).exists())

    def test_execute_fidelity_flac_compression_level(self):
        out = HjhSaveAudio.execute(
            _audio(_sine(channels=1)), format="flac:flac", quality=1.0)
        info = json.loads(out.args[1])
        self.assertEqual(info["effective_compression_level"], 8)
        self.assertTrue(info["quality_applied"])

    def test_execute_suffix_quality_names_file(self):
        out = HjhSaveAudio.execute(
            _audio(_sine(channels=1)), quality=0.5, suffix_quality=True)
        self.assertIn("_q50_", json.loads(out.args[1])["saved_paths"][0])

    def test_meta_true_embeds_prompt_truthfully(self):
        out = HjhSaveAudio.execute(
            _audio(_sine(channels=1)), format="flac:flac", META=True,
            prompt='{"nodes": {}}')
        info = json.loads(out.args[1])
        self.assertIs(info["metadata_embedded"], True)
        self.assertTrue(Path(info["saved_paths"][0]).exists())

    def test_meta_false_skips_embedding_but_saves(self):
        out = HjhSaveAudio.execute(
            _audio(_sine(channels=1)), format="flac:flac", META=False,
            prompt='{"nodes": {}}')
        info = json.loads(out.args[1])
        self.assertIs(info["metadata_embedded"], False)
        self.assertTrue(Path(info["saved_paths"][0]).exists())

    def test_meta_true_without_prompt_does_not_error(self):
        out = HjhSaveAudio.execute(
            _audio(_sine(channels=1)), format="flac:flac", META=True)
        info = json.loads(out.args[1])
        self.assertIs(info["metadata_embedded"], False)
        self.assertTrue(Path(info["saved_paths"][0]).exists())

    def test_legacy_format_hard_error_without_flag(self):
        with self.assertRaises(RuntimeError):
            HjhSaveAudio.execute(
                _audio(_sine(channels=1)), mode="specified", format="ape:ape",
                include_legacy_formats=False)
        self.assertEqual(list(self.dir.iterdir()), [], "门禁失败不得产生文件")


class SupersetT4Tests(unittest.TestCase):
    """T4 save-audio-superset：is_output_node / ui SavedAudios 手构 /
    五元组 dimensions / 默认值 / metadata 双门控（S-A1/S-A2/S-A3/S-A4/S-A5/S-A7）。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self._old_folder_paths = sys.modules.get("folder_paths")
        self.stub = _make_folder_paths_stub(self.dir)
        sys.modules["folder_paths"] = self.stub
        self.addCleanup(self._restore_folder_paths)

    def _restore_folder_paths(self):
        if self._old_folder_paths is not None:
            sys.modules["folder_paths"] = self._old_folder_paths
        else:
            sys.modules.pop("folder_paths", None)

    def test_schema_is_output_node_default_and_first_output_name(self):
        schema = HjhSaveAudio.define_schema()
        # 真实 IO dataclass 实例属性；桩 _Schema 以 kwargs 吸收声明。
        is_output = getattr(schema, "is_output_node", None)
        if is_output is None:
            is_output = schema.kwargs.get("is_output_node")
        self.assertIs(is_output, True)
        inputs = {_item_id(item): item for item in schema.inputs}
        self.assertEqual(_item_value(inputs["filename_prefix"], "default"),
                         "audio/ComfyUI")
        self.assertEqual(len(schema.outputs), 3)
        self.assertEqual(_output_name(schema.outputs[0]), "audio")
        self.assertEqual(
            inspect.signature(HjhSaveAudio.execute).parameters[
                "filename_prefix"].default,
            "audio/ComfyUI")

    def test_execute_returns_saved_audios_ui_single_artifact(self):
        audio = _audio(_sine(channels=2))
        out = HjhSaveAudio.execute(audio)
        self.assertIs(out.args[0], audio)  # 首端口原样透传
        info = json.loads(out.args[1])
        self.assertEqual(list(info.keys()), list(saver.INFO_FIELDS))
        self.assertIsNotNone(getattr(out, "ui", None))
        payload = out.ui.as_dict()
        self.assertIn("audio", payload)
        entry = payload["audio"][0]
        self.assertEqual(entry["filename"],
                         os.path.basename(info["saved_paths"][0]))
        self.assertEqual(entry["subfolder"], "audio")
        self.assertEqual(entry["type"], "output")
        # 默认 flac specified 亦有 ui 且产物仅一份。
        self.assertEqual(len(list(self.dir.rglob("*.flac"))), 1)
        self.assertTrue(Path(info["saved_paths"][0]).exists())

    def test_execute_passes_five_tuple_with_zero_dimensions(self):
        HjhSaveAudio.execute(_audio(_sine(channels=1)))
        prefix, output_dir, width, height = self.stub.calls[-1]
        self.assertEqual(prefix, "audio/ComfyUI")
        self.assertEqual(output_dir, str(self.dir))
        self.assertEqual((width, height), (0, 0))

    def test_execute_default_prefix_basename_and_counter(self):
        out = HjhSaveAudio.execute(_audio(_sine(channels=1)))
        info = json.loads(out.args[1])
        # 五元组 filename=basename("audio/ComfyUI") + counter 100 起始。
        self.assertEqual(os.path.basename(info["saved_paths"][0]),
                         "ComfyUI_00100.flac")

    def test_host_disable_metadata_gate_blocks_embedding(self):
        try:
            from comfy.cli_args import args as host_args
        except Exception:  # noqa: BLE001 - 宿主缺席时本例不适用
            self.skipTest("comfy.cli_args unavailable")
        captured = {}
        real_save_audio = saver.save_audio

        def recording(*args, **kwargs):
            captured["metadata"] = kwargs.get("metadata")
            return real_save_audio(*args, **kwargs)

        with mock.patch.object(saver, "save_audio", side_effect=recording):
            with mock.patch.object(host_args, "disable_metadata", True):
                out = HjhSaveAudio.execute(
                    _audio(_sine(channels=1)), format="flac:flac", META=True,
                    prompt='{"nodes": {}}')
                self.assertEqual(captured["metadata"], {})
                self.assertIs(json.loads(out.args[1])["metadata_embedded"], False)
            with mock.patch.object(host_args, "disable_metadata", False):
                out = HjhSaveAudio.execute(
                    _audio(_sine(channels=1)), format="flac:flac", META=True,
                    prompt='{"nodes": {}}')
                self.assertEqual(captured["metadata"],
                                 {"prompt": '{"nodes": {}}'})
                self.assertIs(json.loads(out.args[1])["metadata_embedded"], True)
            # META=False 单独关闭亦不嵌入。
            out = HjhSaveAudio.execute(
                _audio(_sine(channels=1)), format="flac:flac", META=False,
                prompt='{"nodes": {}}')
            self.assertEqual(captured["metadata"], {})
            self.assertIs(json.loads(out.args[1])["metadata_embedded"], False)

    def test_ui_construction_failure_degrades_without_losing_output(self):
        with mock.patch.object(io_nodes.UI, "SavedAudios",
                               side_effect=RuntimeError("ui boom")):
            out = HjhSaveAudio.execute(_audio(_sine(channels=1)))
        self.assertIsNone(getattr(out, "ui", None))
        info = json.loads(out.args[1])
        self.assertTrue(Path(info["saved_paths"][0]).exists())
        self.assertEqual(len(list(self.dir.rglob("*.flac"))), 1)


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
    """T6 dynamiccombo-parity（音频）：format 改 DynamicCombo + mp3/opus
    质量档子输入；dict/str 双形态 execute；档位优先于顶层 quality；
    无 DynamicCombo 时降级平铺 Combo 不崩溃。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self._old_folder_paths = sys.modules.get("folder_paths")
        sys.modules["folder_paths"] = _make_folder_paths_stub(self.dir)
        self.addCleanup(self._restore_folder_paths)

    def _restore_folder_paths(self):
        if self._old_folder_paths is not None:
            sys.modules["folder_paths"] = self._old_folder_paths
        else:
            sys.modules.pop("folder_paths", None)

    def test_define_schema_dynamiccombo_option_structure(self):
        with mock.patch.object(io_nodes.IO, "DynamicCombo",
                               _FakeDynamicCombo):
            schema = HjhSaveAudio.define_schema()
        inputs = {_item_id(item): item for item in schema.inputs}
        self.assertEqual(list(inputs),
                         ["audio", "mode", "format", "quality", "META",
                          "filename_prefix", "suffix_quality",
                          "include_legacy_formats"])
        fmt = inputs["format"]
        self.assertIsInstance(fmt, _FakeDCInput)
        # 默认对齐：首 Option 即 GUI 默认 flac:flac，其余保持构造顺序。
        self.assertEqual(fmt.kwargs["options"][0].key, "flac:flac")
        by_key = {opt.key: opt for opt in fmt.kwargs["options"]}
        # fidelity 组：FIDELITY_FORMATS 全在列且子输入为空。
        for fidelity_fmt in saver.FIDELITY_FORMATS:
            self.assertIn(fidelity_fmt, by_key)
            self.assertEqual(by_key[fidelity_fmt].inputs, [])
        # specified 组：Tier1 在列（含 legacy 开启口径的可用集）。
        for tier1_fmt in saver.audio_codecs.TIER1_FORMATS:
            if tier1_fmt in saver.available_formats("specified", True):
                self.assertIn(tier1_fmt, by_key)
        # mp3 / opus 内嵌质量档子输入，与官方 nodes_audio.py:306-318 同款。
        # 子输入仍由真实 IO.Combo 构造，用双形态辅助取标识与值。
        mp3_sub = by_key["mp3:mp3"].inputs
        self.assertEqual(len(mp3_sub), 1)
        self.assertEqual(_item_id(mp3_sub[0]), "quality")
        self.assertEqual(_item_value(mp3_sub[0], "options"),
                         ["V0", "128k", "320k"])
        self.assertEqual(_item_value(mp3_sub[0], "default"), "V0")
        opus_sub = by_key["ogg:opus"].inputs
        self.assertEqual(len(opus_sub), 1)
        self.assertEqual(_item_id(opus_sub[0]), "quality")
        self.assertEqual(_item_value(opus_sub[0], "options"),
                         ["64k", "96k", "128k", "192k", "320k"])
        self.assertEqual(_item_value(opus_sub[0], "default"), "128k")
        # 非档位格式无子输入；顶层 mode / quality 旋钮保留。
        self.assertEqual(by_key["flac:flac"].inputs, [])
        self.assertEqual(_item_value(inputs["mode"], "options"),
                         ["fidelity", "specified"])
        self.assertEqual(_item_value(inputs["quality"], "default"), 1.0)

    def test_define_schema_falls_back_without_dynamiccombo(self):
        with mock.patch.object(io_nodes.IO, "DynamicCombo", None):
            schema = HjhSaveAudio.define_schema()
        inputs = {_item_id(item): item for item in schema.inputs}
        fmt_options = _item_value(inputs["format"], "options")
        self.assertFalse(fmt_options and hasattr(fmt_options[0], "key"))
        self.assertIn("wav:pcm_f32le", fmt_options)
        self.assertEqual(_item_value(inputs["format"], "default"),
                         "flac:flac")

    def test_execute_dict_mp3_tier_maps_to_bit_rate(self):
        out = HjhSaveAudio.execute(
            _audio(_sine(channels=2)), mode="specified",
            format={"format": "mp3:mp3", "quality": "128k"}, quality=1.0)
        info = json.loads(out.args[1])
        self.assertEqual(info["format_requested"], "mp3:mp3")
        self.assertEqual(info["format_effective"], "mp3:mp3")
        self.assertEqual(info["quality"], 0.5)  # 档位映射值，非顶层 1.0
        self.assertEqual(info["effective_bit_rate"], 128000)
        self.assertTrue(Path(info["saved_paths"][0]).exists())
        self.assertEqual(Path(info["saved_paths"][0]).suffix, ".mp3")

    def test_execute_dict_opus_tier_and_top_level_quality_fallback(self):
        # opus 只收原生采样率（48000），44100 会被 saver 硬拒。
        out = HjhSaveAudio.execute(
            _audio(_sine(channels=2, rate=48000), rate=48000),
            mode="specified",
            format={"format": "ogg:opus", "quality": "128k"})
        info = json.loads(out.args[1])
        self.assertEqual(info["effective_bit_rate"], 128000)
        self.assertEqual(Path(info["saved_paths"][0]).suffix, ".ogg")
        # dict 无 quality 时沿用顶层 Float quality 现有逻辑。
        out = HjhSaveAudio.execute(
            _audio(_sine(channels=1)), format={"format": "flac:flac"},
            quality=1.0)
        info = json.loads(out.args[1])
        self.assertEqual(info["effective_compression_level"], 8)
        self.assertEqual(info["quality"], 1.0)

    def test_execute_dict_tier_overrides_top_level_quality(self):
        out = HjhSaveAudio.execute(
            _audio(_sine(channels=2)), mode="specified",
            format={"format": "mp3:mp3", "quality": "320k"}, quality=0.0)
        info = json.loads(out.args[1])
        self.assertEqual(info["quality"], 1.0)  # 档位优先，顶层 0.0 被覆盖
        self.assertEqual(info["effective_bit_rate"], 320000)

    def test_execute_dict_invalid_tier_or_payload_hard_error_no_file(self):
        for bad in ({"format": "mp3:mp3", "quality": "999k"},
                    {"format": "flac:flac", "quality": "V0"},
                    {}, {"quality": "V0"}):
            with self.subTest(payload=bad):
                with self.assertRaises(RuntimeError):
                    HjhSaveAudio.execute(
                        _audio(_sine(channels=1)), mode="specified",
                        format=bad)
        self.assertEqual(list(self.dir.iterdir()), [], "门禁失败不得产生文件")

    def test_normalize_format_input_unit(self):
        self.assertEqual(
            io_nodes._audio_normalize_format_input("wav:pcm_f32le"),
            ("wav:pcm_f32le", None))
        self.assertEqual(
            io_nodes._audio_normalize_format_input({"format": "ogg:opus"}),
            ("ogg:opus", None))
        self.assertEqual(
            io_nodes._audio_normalize_format_input(
                {"format": "ogg:opus", "quality": "64k"}),
            ("ogg:opus", 0.5))


def _io_type_of(item):
    """输出端口 io_type：真实 IO 用 get_io_type() / .io_type，桩无此面返回 None。"""
    getter = getattr(item, "get_io_type", None)
    if callable(getter):
        try:
            return getter()
        except Exception:  # noqa: BLE001 - 取不到类型按桩环境处理
            return None
    return getattr(item, "io_type", None)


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
    与第二返回值同值且字段闭集不变。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self._old_folder_paths = sys.modules.get("folder_paths")
        sys.modules["folder_paths"] = _make_folder_paths_stub(self.dir)
        self.addCleanup(self._restore_folder_paths)

    def _restore_folder_paths(self):
        if self._old_folder_paths is not None:
            sys.modules["folder_paths"] = self._old_folder_paths
        else:
            sys.modules.pop("folder_paths", None)

    def test_schema_third_output_is_json_save_info_json(self):
        schema = HjhSaveAudio.define_schema()
        self.assertEqual(len(schema.outputs), 3)
        self.assertEqual(_output_name(schema.outputs[1]), "save_info")
        third = schema.outputs[2]
        self.assertEqual(_output_name(third), "save_info_json")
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
        out = HjhSaveAudio.execute(_audio(_sine(channels=2)))
        self.assertEqual(len(out.args), 3)
        self.assertEqual(out.args[2], out.args[1])  # 同值 JSON 字符串
        info = json.loads(out.args[2])
        self.assertEqual(list(info.keys()), list(saver.INFO_FIELDS))
        self.assertEqual(len(info), 12)
        self.assertIsInstance(info["saved_paths"], list)
        self.assertTrue(info["saved_paths"])
        self.assertTrue(Path(info["saved_paths"][0]).exists())


if __name__ == "__main__":
    unittest.main()
