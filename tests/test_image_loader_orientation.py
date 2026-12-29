"""``calculate_optimal_batch_size`` 显式 ``portrait`` / ``landscape`` 回归。

历史缺陷：``orientation != "auto"`` 分支只绑定 ``target_orientation``，
后续 portrait/landscape 分支直接使用未绑定的 ``target_ratio``，即崩溃。
本测试锁定修复后的行为：取该方向样本的中位比；无同方向样本回落另一
方向中位，再无则 1.0；keep/square/auto/空列表路径零变化。

从 ComfyUI 根运行::

    python_embeded/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_image_loader_orientation -v

``image_loader`` 导入链较重（依赖宿主 ``folder_paths`` 等），宿主缺席时
整组跳过而非报错。
"""

import importlib
import unittest


try:
    image_loader = importlib.import_module(
        "custom_nodes.ComfyUI_Hjh_nodes.utils.image_loader")
    _IMPORT_ERROR = None
except Exception as exc:  # noqa: BLE001 - 宿主链缺席时整组跳过
    image_loader = None
    _IMPORT_ERROR = exc


@unittest.skipIf(image_loader is None,
                 f"image_loader unavailable: {_IMPORT_ERROR}")
class CalculateOptimalBatchSizeOrientationTests(unittest.TestCase):
    calc = staticmethod(image_loader.calculate_optimal_batch_size)

    def test_portrait_with_portrait_samples(self):
        # 两张竖图：比值 50/100=0.5 与 60/120=0.5，中位 0.5；
        # target_height 取 height_limit，target_width = int(200 * 0.5)。
        w, h, orient = self.calc([(50, 100), (60, 120)], 300, 200,
                                 orientation="portrait")
        self.assertEqual((w, h), (100, 200))
        self.assertEqual(orient, "portrait")

    def test_landscape_with_landscape_samples(self):
        # 横图比值 2.0；target_width 取 width_limit，target_height = int(300 / 2.0)。
        w, h, orient = self.calc([(200, 100)], 300, 200,
                                 orientation="landscape")
        self.assertEqual((w, h), (300, 150))
        self.assertEqual(orient, "landscape")

    def test_portrait_falls_back_to_landscape_median(self):
        # 无竖图样本：回落横图比值 2.0 做 target_ratio，高度优先钳制。
        w, h, orient = self.calc([(200, 100)], 300, 200,
                                 orientation="portrait")
        self.assertEqual((w, h), (300, 200))
        self.assertEqual(orient, "portrait")

    def test_landscape_falls_back_to_portrait_median(self):
        # 无横图样本：回落竖图比值 0.5 做 target_ratio。
        w, h, orient = self.calc([(50, 100)], 300, 200,
                                 orientation="landscape")
        self.assertEqual((w, h), (300, 200))
        self.assertEqual(orient, "landscape")

    def test_only_square_samples_uses_unit_ratio(self):
        # 仅方图样本：两个方向列表皆空，回落 1.0。
        w, h, orient = self.calc([(100, 100)], 300, 200,
                                 orientation="portrait")
        self.assertEqual((w, h), (200, 200))
        self.assertEqual(orient, "portrait")

    def test_keep_and_square_unchanged(self):
        self.assertEqual(self.calc([(30, 40)], 300, 200,
                                   orientation="keep"), (30, 40, "keep"))
        self.assertEqual(self.calc([(30, 40)], 300, 200,
                                   orientation="square"), (200, 200, "square"))

    def test_auto_still_selects_majority_direction(self):
        w, h, orient = self.calc([(50, 100), (60, 120), (200, 100)],
                                 300, 200, orientation="auto")
        # 竖图 2 张、横图 1 张：portrait 中位 0.5 对比 landscape 中位 2.0，
        # landscape_median >= 1/portrait_median (2.0) 成立 → landscape。
        self.assertEqual(orient, "landscape")
        self.assertEqual((w, h), (300, 150))

    def test_empty_sizes_return_limits(self):
        self.assertEqual(self.calc([], 300, 200, orientation="portrait"),
                         (300, 200, "portrait"))


if __name__ == "__main__":
    unittest.main()
