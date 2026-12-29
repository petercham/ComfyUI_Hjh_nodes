"""png ``channels`` 子输入测试（官方 v0.50.0 SaveImageAdvanced 对齐）。

saver 层经轻量包垫片加载 ``utils/image_saver``（绕开顶层 ``__init__``
的重依赖链），在开发宿主解释器下可直接运行；节点层按既有
``test_image_nodes_hygiene`` 惯例经包导入，仅在完整宿主环境下执行，
导入失败时跳过而非报错。
"""

import importlib
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent


def _load_image_saver_shim():
    """以命名空间垫片加载 utils.image_saver，不触发仓根 __init__。"""
    pkg = types.ModuleType("hjh_png_channels_pkg")
    pkg.__path__ = [str(_ROOT)]
    sys.modules.setdefault("hjh_png_channels_pkg", pkg)
    util = types.ModuleType("hjh_png_channels_pkg.utils")
    util.__path__ = [str(_ROOT / "utils")]
    sys.modules.setdefault("hjh_png_channels_pkg.utils", util)
    return importlib.import_module("hjh_png_channels_pkg.utils.image_saver")


try:
    image_saver = _load_image_saver_shim()
    _SAVER_IMPORT_ERROR = None
except Exception as exc:  # noqa: BLE001 - 环境缺依赖时整组跳过
    image_saver = None
    _SAVER_IMPORT_ERROR = exc

try:
    import folder_paths  # noqa: F401
    io_nodes = importlib.import_module(
        "custom_nodes.ComfyUI_Hjh_nodes.io_nodes")
    _NODE_IMPORT_ERROR = None
except Exception as exc:  # noqa: BLE001 - 仅完整宿主环境可跑节点层
    io_nodes = None
    _NODE_IMPORT_ERROR = exc


def _has_av():
    try:
        import av  # noqa: F401
        return True
    except ImportError:
        return False


def _png_ihdr(path):
    """解析 PNG IHDR：返回 (width, height, bit_depth, color_type)。"""
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG file"
    return struct.unpack(">IIBB", data[16:26])


def _decode_pyav(path, frame_fmt):
    import av

    container = av.open(str(path))
    try:
        frame = next(container.decode(video=0))
        return frame.to_ndarray(format=frame_fmt)
    finally:
        container.close()


@unittest.skipIf(image_saver is None, f"image_saver unavailable: {_SAVER_IMPORT_ERROR}")
class SaveConfigChannelsTests(unittest.TestCase):
    def test_invalid_channels_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            image_saver.SaveConfig(channels="bogus")
        self.assertIn("channels", str(ctx.exception))

    def test_from_dict_channels_takes_effect(self):
        self.assertEqual(image_saver.SaveConfig.from_dict(
            {"channels": "RGB"}).channels, "RGB")
        self.assertEqual(image_saver.SaveConfig().channels, "auto")


@unittest.skipIf(image_saver is None, f"image_saver unavailable: {_SAVER_IMPORT_ERROR}")
class ApplyPngChannelsTests(unittest.TestCase):
    def setUp(self):
        self.saver = image_saver.ImageSaver(base_dir=tempfile.mkdtemp())

    def test_grayscale_rec601_drops_alpha(self):
        arr = np.array([[[255, 0, 0, 128], [0, 255, 0, 255],
                         [0, 0, 255, 0], [10, 20, 30, 40]]], dtype=np.uint8)
        out = self.saver._apply_png_channels(arr, "grayscale")
        self.assertEqual(out.shape, (1, 4, 1))
        self.assertEqual(out.dtype, np.uint8)
        expected = np.rint(0.299 * arr[..., 0].astype(np.float64)
                           + 0.587 * arr[..., 1].astype(np.float64)
                           + 0.114 * arr[..., 2].astype(np.float64))
        np.testing.assert_allclose(out[..., 0].astype(np.float64), expected,
                                   atol=1)

    def test_rgb_truncates_alpha(self):
        arr = np.arange(8, dtype=np.uint8).reshape(1, 2, 4)
        out = self.saver._apply_png_channels(arr, "RGB")
        self.assertEqual(out.shape, (1, 2, 3))
        np.testing.assert_array_equal(out, arr[..., :3])

    def test_rgba_fills_opaque_alpha_uint8_and_uint16(self):
        rgb8 = np.array([[[10, 20, 30]]], dtype=np.uint8)
        out8 = self.saver._apply_png_channels(rgb8, "RGBA")
        self.assertEqual(out8.shape, (1, 1, 4))
        self.assertEqual(int(out8[0, 0, 3]), 255)
        rgb16 = np.array([[[1000, 2000, 3000]]], dtype=np.uint16)
        out16 = self.saver._apply_png_channels(rgb16, "RGBA")
        self.assertEqual(int(out16[0, 0, 3]), 65535)
        self.assertEqual(out16.dtype, np.uint16)

    def test_single_channel_expands_to_rgb(self):
        one = np.array([[[42], [7]]], dtype=np.uint8)
        out = self.saver._apply_png_channels(one, "RGB")
        self.assertEqual(out.shape, (1, 2, 3))
        for c in range(3):
            np.testing.assert_array_equal(out[..., c], one[..., 0])

    def test_does_not_mutate_input(self):
        arr = np.array([[[255, 0, 0, 128]]], dtype=np.uint8)
        original = arr.copy()
        self.saver._apply_png_channels(arr, "grayscale")
        np.testing.assert_array_equal(arr, original)


@unittest.skipIf(image_saver is None, f"image_saver unavailable: {_SAVER_IMPORT_ERROR}")
class PngChannelsE2ETests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base_dir = self._tmp.name
        image_saver.ImageSaver.clear_class_cache()

    def tearDown(self):
        image_saver.ImageSaver.clear_class_cache()

    def _save(self, image, **overrides):
        cfg = {"format": "png", "quality": 0.85, "need_hdr": False,
               "keep_alpha": True, "filename_prefix": "channeltst"}
        cfg.update(overrides)
        return image_saver.ImageSaver(base_dir=self.base_dir).save(image, cfg)

    @staticmethod
    def _tensor(arr):
        import torch
        return torch.from_numpy(np.ascontiguousarray(arr))

    def test_png8_color_types_follow_channels(self):
        rng = np.random.default_rng(3)
        rgb = rng.integers(0, 256, size=(1, 6, 8, 3), dtype=np.uint8)
        for channels, color_type in (("grayscale", 0), ("RGB", 2),
                                     ("RGBA", 6)):
            with self.subTest(channels=channels):
                image_saver.ImageSaver.clear_class_cache()
                result = self._save(self._tensor(rgb), channels=channels)
                self.assertEqual(len(result.saved_paths), 1)
                self.assertEqual(_png_ihdr(result.saved_paths[0])[3],
                                 color_type)

    def test_explicit_rgb_overrides_keep_alpha_flattening(self):
        rgba = np.zeros((1, 4, 5, 4), dtype=np.uint8)
        rgba[..., :3] = 200
        rgba[..., 3] = 128  # 半透明：keep_alpha 会压平，显式 RGB 不应压平
        result = self._save(self._tensor(rgba), channels="RGB",
                            keep_alpha=True)
        self.assertEqual(_png_ihdr(result.saved_paths[0])[3], 2)

    @unittest.skipUnless(_has_av(), "PyAV not available in this environment")
    def test_png16_rgba_to_rgb_roundtrip_max_err_zero(self):
        rng = np.random.default_rng(11)
        arr = rng.integers(0, 65536, size=(1, 8, 10, 4), dtype=np.uint16)
        result = self._save(self._tensor(arr), channels="RGB",
                            keep_alpha=True)
        path = result.saved_paths[0]
        self.assertEqual(_png_ihdr(path)[2:], (16, 2))
        decoded = _decode_pyav(path, "rgb48le")
        self.assertEqual(decoded.dtype, np.uint16)
        self.assertEqual(
            np.abs(decoded.astype(np.int32) - arr[0][..., :3].astype(np.int32)).max(),
            0)

    @unittest.skipUnless(_has_av(), "PyAV not available in this environment")
    def test_png16_grayscale_end_to_end(self):
        # uint16 灰度端到端：prepare_source 走 pyav 16-bit 路由，
        # IHDR bit_depth 16 / color_type 0，回读灰度与 Rec.601 参考逐值相等。
        rng = np.random.default_rng(17)
        arr = rng.integers(0, 65536, size=(1, 8, 10, 3), dtype=np.uint16)
        result = self._save(self._tensor(arr), channels="grayscale",
                            keep_alpha=True)
        path = result.saved_paths[0]
        self.assertEqual(_png_ihdr(path)[2:], (16, 0))
        decoded = _decode_pyav(path, "gray16le")
        self.assertEqual(decoded.dtype, np.uint16)
        expected = np.rint(
            0.299 * arr[0][..., 0].astype(np.float64)
            + 0.587 * arr[0][..., 1].astype(np.float64)
            + 0.114 * arr[0][..., 2].astype(np.float64))
        np.testing.assert_array_equal(decoded.astype(np.int32),
                                      expected.astype(np.int32))

    def test_non_png_ignores_channels(self):
        rgb = np.full((1, 4, 4, 3), 120, dtype=np.uint8)
        result = self._save(self._tensor(rgb), format="jpg",
                            channels="grayscale")
        self.assertEqual(len(result.saved_paths), 1)
        self.assertEqual(Path(result.saved_paths[0]).suffix.lower(), ".jpg")


@unittest.skipIf(io_nodes is None, f"io_nodes unavailable: {_NODE_IMPORT_ERROR}")
class HjhSaveImageChannelsNodeTests(unittest.TestCase):
    def test_input_types_optional_channels(self):
        types = io_nodes.HjhSaveImage.INPUT_TYPES()
        self.assertNotIn("channels", types["required"])
        options, kwargs = types["optional"]["channels"]
        self.assertEqual(options, ["auto", "grayscale", "RGB", "RGBA"])
        self.assertEqual(kwargs["default"], "auto")

    def _make_node(self, output_dir):
        class _FakeSaver:
            def __init__(self, base_dir=None):
                self.base_dir = base_dir
                self.saved_config = None

            def normalize_image_and_get_hash(self, images):
                return None, "deadbeef"

            def save(self, images, config_dict):
                self.saved_config = config_dict
                out = Path(self.base_dir) / "ComfyUI_00001.png"
                return SimpleNamespace(saved_paths=[str(out)])

        node = io_nodes.HjhSaveImage.__new__(io_nodes.HjhSaveImage)
        node.output_dir = str(output_dir)
        node.type = "output"
        node.prefix_append = ""
        node.saver = _FakeSaver(node.output_dir)
        return node, node.saver

    def test_save_image_forwards_channels_to_config(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            node, recorder = self._make_node(tmp)
            images = torch.zeros((1, 4, 4, 3))
            with mock.patch.object(io_nodes, "ImageSaver",
                                   lambda base_dir=None, **kw: recorder):
                node.save_image(images, "ComfyUI", "png", 1.0, False, True,
                                False, "linear", True, False, "", None, None,
                                channels="grayscale")
            self.assertEqual(recorder.saved_config["channels"], "grayscale")

    def test_positional_call_without_channels_defaults_auto(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            node, recorder = self._make_node(tmp)
            images = torch.zeros((1, 4, 4, 3))
            with mock.patch.object(io_nodes, "ImageSaver",
                                   lambda base_dir=None, **kw: recorder):
                # 仅位置调用至 suffix_quality（既有调用形态）。
                node.save_image(images, "ComfyUI", "png", 1.0, False, True,
                                False, "linear", True, False)
            self.assertEqual(recorder.saved_config["channels"], "auto")


if __name__ == "__main__":
    unittest.main()
