"""默认值与官方对齐验收（判定件 default-alignment-ticket.md §5 A1–A6）。

加载策略：优先 ``import folder_paths`` 取真实宿主模块（包 __init__ 链
随后可正常装载 io_nodes）；宿主不可用时回退注入 folder_paths 桩，
audio/video 节点仍按文件路径加载，image 相关用例自动 skip。pytest
下须先收集 ``test_image_nodes_hygiene.py``（真实 folder_paths 先行），
或以包限定 unittest 逐文件运行。
"""

import importlib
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
from PIL import Image

try:
    import folder_paths  # noqa: F401 - 真实宿主优先
except Exception:  # noqa: BLE001 - 宿主缺席回退桩
    sys.modules.setdefault(
        "folder_paths",
        SimpleNamespace(
            get_annotated_filepath=lambda name, default_dir=None: name,
            get_input_directory=lambda: str(Path.cwd()),
            get_output_directory=lambda: str(Path.cwd()),
        ),
    )
    import folder_paths  # noqa: F401,E402

_ROOT = Path(__file__).resolve().parent.parent


def _load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


io_nodes = _load_by_path("io_nodes_default_alignment", _ROOT / "io_nodes.py")
HjhSaveAudio = io_nodes.HjhSaveAudio
HjhSaveVideo = io_nodes.HjhSaveVideo
HjhLoadAudio = io_nodes.HjhLoadAudio
HjhLoadVideo = io_nodes.HjhLoadVideo
audio_saver = io_nodes.audio_saver

try:
    # 与上方 by-path 的 io_nodes 区分：image 三类改由包内 io_nodes 提供。
    io_nodes_pkg = importlib.import_module(
        "custom_nodes.ComfyUI_Hjh_nodes.io_nodes")
    HjhLoadImage = io_nodes_pkg.HjhLoadImage
    HjhSaveImage = io_nodes_pkg.HjhSaveImage
except Exception:  # noqa: BLE001 - 宿主链缺席时 image 用例 skip
    io_nodes_pkg = None
    HjhLoadImage = None
    HjhSaveImage = None

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _item_id(item):
    """真实 IO 用 .id，桩用 .name —— 双形态取输入标识。"""
    return getattr(item, "id", None) or getattr(item, "name", None)


def _item_value(item, key):
    """真实 IO 用属性（.default/.options），桩用 .kwargs 字典。"""
    if hasattr(item, key):
        return getattr(item, key)
    return item.kwargs.get(key)


def _make_folder_paths_stub(save_dir):
    """五元组宿主签名桩（同 test_save_audio_node 口径）。"""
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
        os.makedirs(full_folder, exist_ok=True)
        return full_folder, os.path.basename(normalized), counter, subfolder, normalized

    return SimpleNamespace(
        FolderType=_FolderType,
        get_save_image_path=get_save_image_path,
        get_output_directory=lambda: str(save_dir),
        get_annotated_filepath=lambda name, default_dir=None: name,
        calls=state["calls"],
    )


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


class _ExecuteStubMixin:
    """execute 落盘测试共用的 folder_paths 桩 setUp/tearDown。"""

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


class SchemaDefaultsTests(unittest.TestCase):
    """A1：schema 默认逐项断言（含 HjhSaveVideo / HjhLoadImage 回归锁定）。"""

    def _input_types(self):
        with mock.patch.object(io_nodes_pkg.folder_paths, "get_input_directory",
                               return_value="/fake/input"), \
             mock.patch.object(os, "listdir", return_value=[]):
            return HjhLoadImage.INPUT_TYPES()

    @unittest.skipUnless(io_nodes_pkg is not None, "io_nodes_pkg 宿主链不可用")
    def test_save_image_format_default_png(self):
        types = HjhSaveImage.INPUT_TYPES()
        options, kwargs = types["required"]["format"]
        self.assertEqual(kwargs["default"], "png")
        self.assertIn("png", options)

    @unittest.skipUnless(io_nodes_pkg is not None, "io_nodes_pkg 宿主链不可用")
    def test_load_image_optional_defaults_locked(self):
        optional = self._input_types()["optional"]
        self.assertEqual(optional["resize_mode"][1]["default"], "fill_center")
        self.assertEqual(optional["orientation"][1]["default"], "keep")
        self.assertIs(optional["keep_alpha"][1]["default"], False)

    def test_save_audio_schema_and_signature_defaults(self):
        schema = HjhSaveAudio.define_schema()
        inputs = {_item_id(item): item for item in schema.inputs}
        self.assertEqual(_item_value(inputs["mode"], "default"), "specified")
        fmt_options = _item_value(inputs["format"], "options")
        if fmt_options and hasattr(fmt_options[0], "key"):
            self.assertEqual(fmt_options[0].key, "flac:flac")
            self.assertIn("wav:pcm_f32le", [opt.key for opt in fmt_options])
        else:
            self.assertEqual(_item_value(inputs["format"], "default"),
                             "flac:flac")
        params = inspect.signature(HjhSaveAudio.execute).parameters
        self.assertEqual(params["mode"].default, "specified")
        self.assertEqual(audio_saver.DEFAULT_FORMAT, "flac:flac")
        self.assertEqual(params["format"].default, audio_saver.DEFAULT_FORMAT)

    def test_save_audio_degraded_combo_default_flac(self):
        with mock.patch.object(io_nodes.IO, "DynamicCombo", None):
            schema = HjhSaveAudio.define_schema()
        inputs = {_item_id(item): item for item in schema.inputs}
        self.assertEqual(_item_value(inputs["format"], "default"), "flac:flac")

    def test_save_video_mode_default_regression_locked(self):
        schema = HjhSaveVideo.define_schema()
        inputs = {_item_id(item): item for item in schema.inputs}
        self.assertEqual(_item_value(inputs["mode"], "default"), "specified")


class DefaultOutputFormatTests(_ExecuteStubMixin, unittest.TestCase):
    """A2：默认落盘产物格式（音频 FLAC 魔数 / 图像 PNG 签名）。"""

    def test_save_audio_default_writes_flac_magic(self):
        out = HjhSaveAudio.execute(_audio(_sine(channels=2)))
        info = json.loads(out.args[1])
        self.assertEqual(info["mode"], "specified")
        self.assertEqual(info["format_effective"], "flac:flac")
        saved = Path(info["saved_paths"][0])
        self.assertTrue(saved.exists() and saved.suffix == ".flac")
        with open(saved, "rb") as fh:
            self.assertEqual(fh.read(4), b"fLaC")

    @unittest.skipUnless(io_nodes_pkg is not None, "io_nodes_pkg 宿主链不可用")
    def test_save_image_png_signature(self):
        node = HjhSaveImage.__new__(HjhSaveImage)
        node.output_dir = str(self.dir)
        node.type = "output"
        node.prefix_append = ""
        node.saver = io_nodes_pkg.ImageSaver(base_dir=str(self.dir))
        images = torch.rand((1, 8, 10, 3))
        node.save_image(images, "ComfyUI", "png", 1.0, False, True,
                        False, "linear", False, False)
        pngs = list(self.dir.rglob("*.png"))
        self.assertEqual(len(pngs), 1)
        with open(pngs[0], "rb") as fh:
            self.assertEqual(fh.read(8), _PNG_SIGNATURE)


@unittest.skipUnless(io_nodes_pkg is not None, "io_nodes_pkg 宿主链不可用")
class LoadImageFidelityTests(unittest.TestCase):
    """A3 单图保真 + A4 多图回归（load_and_resize 真实文件执行）。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def _write_png(self, name, width, height, seed):
        rng = np.random.default_rng(seed)
        arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        path = self.dir / name
        Image.fromarray(arr, mode="RGB").save(str(path))
        return path

    def _load(self, source, **overrides):
        kwargs = dict(
            image="", image_paths=source, subdir_keep=True, batch_id=0,
            max_memory_mb=1024.0, resize_mode="fill_center",
            orientation="keep", keep_alpha=False, format="comfy")
        kwargs.update(overrides)
        return HjhLoadImage().load_and_resize(**kwargs)

    def test_single_image_default_bit_exact(self):
        # 37×53 非方形随机 RGB：短路命中，像素与 PIL 直读逐位一致。
        path = self._write_png("single.png", 37, 53, seed=20261227)
        image_batch, mask_batch, _paths, _info, width, height, _res = \
            self._load(str(path))
        self.assertEqual(tuple(image_batch.shape), (1, 53, 37, 3))
        self.assertEqual(tuple(mask_batch.shape), (1, 53, 37))
        self.assertEqual((width, height), (37, 53))
        with Image.open(str(path)) as img:
            reference = np.array(img).astype(np.float32) / 255.0
        diff = np.abs(image_batch[0].numpy() - reference).max()
        self.assertEqual(float(diff), 0.0)

    def test_single_image_auto_goes_through_original_path(self):
        # orientation != keep 判据不成立，走原 unify 路径；仅断言不抛错。
        # 显式 "portrait"/"landscape" 的 target_ratio 未绑定崩溃已修复
        # （utils/image_loader.py），回归见
        # tests/test_image_loader_orientation.py；本例仍以 "auto" 覆盖
        # 非 keep 原路径。
        path = self._write_png("auto.png", 37, 53, seed=7)
        image_batch, mask_batch, *_rest = self._load(
            str(path), orientation="auto")
        self.assertEqual(image_batch.shape[0], 1)
        self.assertEqual(mask_batch.shape[0], 1)

    def test_two_images_default_batch_shape(self):
        first = self._write_png("a.png", 32, 24, seed=11)
        second = self._write_png("b.png", 48, 40, seed=12)
        image_batch, mask_batch, *_rest = self._load(
            json.dumps([str(first), str(second)]))
        self.assertEqual(tuple(image_batch.shape),
                         (2, max(24, 40), max(32, 48), 3))
        self.assertEqual(tuple(mask_batch.shape), (2, 40, 48))


class FidelityUnaffectedTests(_ExecuteStubMixin, unittest.TestCase):
    """A5：显式 fidelity 分支不受默认值改动影响。"""

    def test_explicit_fidelity_wav_writes_wav(self):
        out = HjhSaveAudio.execute(
            _audio(_sine(channels=2)), mode="fidelity", format="wav:pcm_f32le")
        info = json.loads(out.args[1])
        self.assertEqual(info["mode"], "fidelity")
        self.assertEqual(info["format_requested"], "wav:pcm_f32le")
        self.assertEqual(info["format_effective"], "wav:pcm_f32le")
        saved = Path(info["saved_paths"][0])
        self.assertTrue(saved.exists() and saved.suffix == ".wav")

    def test_resolve_format_whitelist_layers_intact(self):
        for fmt in audio_saver.FIDELITY_FORMATS:
            self.assertEqual(audio_saver.resolve_format("fidelity", fmt), fmt)
        # mp3 属 Tier1：specified 合法、fidelity 拒绝（白名单分层未被
        # 默认值改动污染）；wav:pcm_f32le 不在 Tier1 ∪ legacy：specified
        # 拒绝（判定件 §1.2 证据），fidelity 合法。
        self.assertEqual(
            audio_saver.resolve_format("specified", "mp3:mp3"), "mp3:mp3")
        with self.assertRaises(ValueError):
            audio_saver.resolve_format("fidelity", "mp3:mp3")
        with self.assertRaises(ValueError):
            audio_saver.resolve_format("specified", "wav:pcm_f32le")


class EmptyStringPrecheckTests(unittest.TestCase):
    """A6：空串预检回归（本票划界不动，既有断言保持通过）。"""

    def test_load_audio_empty_string_returns_error(self):
        result = HjhLoadAudio.validate_inputs("")
        self.assertIsInstance(result, str)
        self.assertTrue(result.strip())

    def test_load_video_empty_string_returns_error(self):
        result = HjhLoadVideo.validate_inputs("")
        self.assertIsInstance(result, str)
        self.assertTrue(result.strip())


if __name__ == "__main__":
    unittest.main()
