"""``load_paths_to_tensors`` mask 透传回归。

历史缺陷：``load_single_image_tensor`` 已按源图 alpha 算好
``mask = 1.0 - alpha``（不依赖 ``keep_alpha``），但
``load_paths_to_tensors`` 解包后丢弃了 ``mask_tensor``；节点改用截断后
的 RGB 帧调 ``extra_masks`` 重算，默认 ``keep_alpha=False`` 下恒返回
零张量——port 1 静默变零，与官方 ``LoadImage``（有 alpha 时恒返回
``1.0 - alpha``）不等价。

修复后 ``load_paths_to_tensors`` 返回四元组
``(image_tensors, mask_tensors, paths, sizes)``，mask 逐帧透传。

从 ComfyUI 根运行::

    python_embeded/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_image_loader_mask_passthrough -v

``image_loader`` 导入链较重，宿主缺席时整组跳过而非报错。
"""

import importlib
import os
import tempfile
import unittest

try:
    image_loader = importlib.import_module(
        "custom_nodes.ComfyUI_Hjh_nodes.utils.image_loader")
    _IMPORT_ERROR = None
except Exception as exc:  # noqa: BLE001 - 宿主链缺席时整组跳过
    image_loader = None
    _IMPORT_ERROR = exc


def _make_alpha_png(path, size=(8, 6)):
    """左半 alpha=255（实色）、右半 alpha=0（完全透明）的 RGBA PNG。"""
    from PIL import Image

    img = Image.new("RGBA", size)
    px = img.load()
    half = size[0] // 2
    for y in range(size[1]):
        for x in range(size[0]):
            px[x, y] = (200, 100, 50, 255 if x < half else 0)
    img.save(path)


@unittest.skipIf(image_loader is None,
                 f"image_loader unavailable: {_IMPORT_ERROR}")
class LoadPathsToTensorsMaskPassthroughTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, "alpha.png")
        _make_alpha_png(self.path)

    def test_default_keep_alpha_false_mask_not_all_zero(self):
        tensors, masks, paths, sizes = image_loader.load_paths_to_tensors(
            [self.path], keep_alpha=False, format="torch")
        self.assertEqual(len(tensors), 1)
        self.assertEqual(len(masks), 1)
        self.assertEqual(paths, [self.path])
        self.assertEqual(sizes, [(8, 6)])
        mask = masks[0]
        self.assertEqual(tuple(mask.shape), (6, 8, 1))
        # 实色半 mask=0、透明半 mask=1（1.0 - alpha）
        self.assertAlmostEqual(float(mask[:, :4].max()), 0.0)
        self.assertAlmostEqual(float(mask[:, 4:].min()), 1.0)
        # 图像帧仍为 3 通道（keep_alpha=False 的既有行为不变）
        self.assertEqual(tuple(tensors[0].shape), (1, 3, 6, 8))

    def test_keep_alpha_true_mask_and_channels(self):
        tensors, masks, _, _ = image_loader.load_paths_to_tensors(
            [self.path], keep_alpha=True, format="torch")
        self.assertEqual(tuple(tensors[0].shape), (1, 4, 6, 8))
        mask = masks[0]
        self.assertAlmostEqual(float(mask[:, :4].max()), 0.0)
        self.assertAlmostEqual(float(mask[:, 4:].min()), 1.0)

    def test_comfy_format_mask_aligned_with_frames(self):
        tensors, masks, _, _ = image_loader.load_paths_to_tensors(
            [self.path], keep_alpha=False, format="comfy")
        self.assertEqual(tuple(tensors[0].shape), (1, 6, 8, 3))
        self.assertEqual(tuple(masks[0].shape), (6, 8, 1))
        self.assertAlmostEqual(float(masks[0][:, 4:].min()), 1.0)

    def test_no_alpha_image_mask_all_zero(self):
        from PIL import Image

        rgb_path = os.path.join(self._tmp.name, "rgb.png")
        Image.new("RGB", (4, 4), (10, 20, 30)).save(rgb_path)
        _, masks, _, _ = image_loader.load_paths_to_tensors(
            [rgb_path], keep_alpha=False, format="torch")
        self.assertTrue(bool((masks[0] == 0).all()))


if __name__ == "__main__":
    unittest.main()
