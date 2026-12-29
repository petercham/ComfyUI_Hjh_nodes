"""paste_into_box 三项边界收口测试（IMG-PASTE：C1 超界 / C3 单通道 / C4 浮点 box）。

C1：box 先整数化再钳制到目标范围；钳制后无交集（x2<=x1 或 y2<=y1，含反转、
零宽高、完全位于目标外）跳过该条目不报错；仅有交集时按交集宽高缩放贴入，
不得以原 box 尺寸缩放后塞进更小切片。
C3：四维分支补 shape[3]==1——目标 3 维（掩码）按加法语义贴入；目标 4 维时
沿通道维广播到全部通道后走对应分支；非 1/3/4 通道组合抛 ValueError，
禁止"既不贴也不报错"。
C4：box[i].tolist() 后逐坐标判定——整数值浮点（如 10.0）转 int 接受，
非整数浮点抛 ValueError（含实际值），禁四舍五入/截断。

数值依据：贴入区期望值以直接调用 OpsResize.just_resize(..., resampler="bilinear")
独立复算对照（与 alpha 回归面同一口径）。

运行（自 ComfyUI 根用 python_embeded）：
    ./python_embeded/python.exe -m unittest custom_nodes.ComfyUI_Hjh_nodes.tests.test_paste_into_box_boundary -v
"""

import re
import sys
import unittest
from pathlib import Path

import torch

_COMFY_ROOT = Path(__file__).resolve().parents[3]
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))

try:
    from custom_nodes.ComfyUI_Hjh_nodes.utils.image_utils import paste_into_box
except ImportError as exc:
    raise RuntimeError(f"本地 image_utils.paste_into_box 无法导入: {exc}") from exc

try:
    from custom_nodes.ComfyUI_Hjh_nodes.utils.common_utils import OpsResize
except ImportError as exc:
    raise RuntimeError(f"本地 common_utils.OpsResize 无法导入: {exc}") from exc


def _expected_resized(source_item, w, h):
    """以 just_resize 独立复算贴入区期望（与函数内同一调用口径）。"""
    return OpsResize.just_resize(source_item.unsqueeze(0), w, h, resampler="bilinear")


class TestPasteIntoBoxBoundary(unittest.TestCase):
    def test_fully_outside_positive_side_returns_target_unchanged(self):
        # x1 >= 目标宽（8）：钳制后无交集，不抛错，返回与输入相同的 target。
        target = torch.full((1, 8, 8, 3), 0.25, dtype=torch.float32)
        source = torch.full((1, 2, 2, 3), 0.9, dtype=torch.float32)
        box = torch.tensor([[10, 10, 14, 14]], dtype=torch.int64)

        out = paste_into_box(target, source, box)

        self.assertEqual(out.shape, target.shape)
        self.assertTrue(torch.allclose(out, target, atol=1e-6))

    def test_fully_outside_negative_side_returns_target_unchanged(self):
        # 完全位于目标左上方：钳制后 x2/y2 <= 0，无交集，跳过不报错。
        target = torch.full((1, 8, 8, 3), 0.25, dtype=torch.float32)
        source = torch.full((1, 2, 2, 3), 0.9, dtype=torch.float32)
        box = torch.tensor([[-10, -10, -5, -5]], dtype=torch.int64)

        out = paste_into_box(target, source, box)

        self.assertTrue(torch.allclose(out, target, atol=1e-6))

    def test_partial_overflow_right_bottom_only_intersection_pasted(self):
        # box [[6,6,12,12]] 只与 [6:8, 6:8] 相交：按交集宽高 (2,2) 缩放贴入，
        # 交集外保持目标原值；若误以原 box 尺寸 (6,6) 缩放再塞入 2x2 切片会数值不符。
        target = torch.full((1, 8, 8, 3), 0.25, dtype=torch.float32)
        source = torch.tensor(
            [[[0.1, 0.2, 0.3], [0.9, 0.8, 0.7]], [[0.4, 0.5, 0.6], [0.6, 0.5, 0.4]]],
            dtype=torch.float32,
        ).unsqueeze(0)
        box = torch.tensor([[6, 6, 12, 12]], dtype=torch.int64)

        out = paste_into_box(target, source, box)

        expected = _expected_resized(source[0], 2, 2)[0]
        self.assertTrue(
            torch.allclose(out[0, 6:8, 6:8, :], expected, atol=1e-6),
            f"交集区应等于 just_resize(w=2,h=2) 复算，实得 {out[0, 6:8, 6:8, :].flatten()[:3].tolist()}",
        )
        self.assertTrue(torch.all(out[0, :6, :, :] == 0.25))
        self.assertTrue(torch.all(out[0, :, :6, :] == 0.25))

    def test_partial_overflow_negative_side_only_intersection_pasted(self):
        # box [[-2,-2,2,2]] 交集为 [0:2, 0:2]，按 (2,2) 缩放贴入。
        target = torch.full((1, 8, 8, 3), 0.25, dtype=torch.float32)
        source = torch.tensor(
            [[[0.1, 0.2, 0.3], [0.9, 0.8, 0.7]], [[0.4, 0.5, 0.6], [0.6, 0.5, 0.4]]],
            dtype=torch.float32,
        ).unsqueeze(0)
        box = torch.tensor([[-2, -2, 2, 2]], dtype=torch.int64)

        out = paste_into_box(target, source, box)

        expected = _expected_resized(source[0], 2, 2)[0]
        self.assertTrue(torch.allclose(out[0, 0:2, 0:2, :], expected, atol=1e-6))
        self.assertTrue(torch.all(out[0, 2:, :, :] == 0.25))
        self.assertTrue(torch.all(out[0, :, 2:, :] == 0.25))

    def test_reversed_and_zero_width_boxes_skipped_without_error(self):
        # 反转（x2<x1 / y2<y1）与零宽高：钳制后无交集，跳过不报错。
        target = torch.full((1, 8, 8, 3), 0.25, dtype=torch.float32)
        source = torch.full((1, 2, 2, 3), 0.9, dtype=torch.float32)

        for box in (
            torch.tensor([[5, 5, 2, 2]], dtype=torch.int64),   # x 与 y 均反转
            torch.tensor([[5, 1, 2, 7]], dtype=torch.int64),   # x 反转
            torch.tensor([[1, 6, 7, 2]], dtype=torch.int64),   # y 反转
            torch.tensor([[3, 1, 3, 5]], dtype=torch.int64),   # 零宽
            torch.tensor([[1, 3, 5, 3]], dtype=torch.int64),   # 零高
        ):
            with self.subTest(box=box.tolist()):
                out = paste_into_box(target, source, box)
                self.assertTrue(torch.allclose(out, target, atol=1e-6))

    def test_c1_four_dim_source_into_3d_mask_additive(self):
        # C=1 四维源贴入 3 维掩码目标：按加法语义贴入（非静默跳过）。
        target = torch.full((1, 8, 8), 0.1, dtype=torch.float32)
        source = torch.full((1, 2, 2, 1), 0.5, dtype=torch.float32)
        box = torch.tensor([[2, 2, 6, 6]], dtype=torch.int64)  # w=4, h=4

        out = paste_into_box(target, source, box)

        expected = 0.1 + _expected_resized(source[0], 4, 4)[0, ..., 0]
        self.assertTrue(
            torch.allclose(out[0, 2:6, 2:6], expected, atol=1e-6),
            f"掩码加法贴入应为 0.1+复算值，实得 {out[0, 2:6, 2:6].flatten()[:3].tolist()}",
        )
        self.assertTrue(torch.all(out[0, :2, :] == 0.1))
        self.assertTrue(torch.all(out[0, :, :2] == 0.1))

    def test_c1_source_into_c3_target_fills_all_channels(self):
        # C=1 源与 C=3 目标：单通道值填满三通道。
        target = torch.zeros((1, 6, 6, 3), dtype=torch.float32)
        source = torch.full((1, 2, 2, 1), 0.75, dtype=torch.float32)
        box = torch.tensor([[1, 1, 5, 5]], dtype=torch.int64)  # w=4, h=4

        out = paste_into_box(target, source, box)

        region = out[0, 1:5, 1:5, :]
        self.assertTrue(
            torch.allclose(region, torch.full_like(region, 0.75), atol=1e-6),
            f"三通道应全部填为 0.75，实得 {region.flatten()[:3].tolist()}",
        )
        self.assertTrue(torch.all(out[0, :1, :, :] == 0))
        self.assertTrue(torch.all(out[0, :, :1, :] == 0))

    def test_c1_source_into_c4_target_broadcast_alpha_blend(self):
        # C=1 广播到 C=4 目标全部通道后走 alpha 分支：广播后的第 4 通道
        # 充当 alpha，源值为 1.0 时 alpha=1 → RGB 全覆盖为 1.0；alpha 分支
        # 只写 :3，目标自身的 alpha 通道保持原值（0）。
        target = torch.zeros((1, 4, 4, 4), dtype=torch.float32)
        source = torch.ones((1, 1, 1, 1), dtype=torch.float32)
        box = torch.tensor([[0, 0, 4, 4]], dtype=torch.int64)

        out = paste_into_box(target, source, box)

        self.assertTrue(torch.allclose(out[..., :3], torch.ones_like(out[..., :3]), atol=1e-6))
        self.assertTrue(torch.all(out[..., 3] == 0))

    def test_unsupported_channel_count_raises_valueerror(self):
        # 非 1/3/4 通道组合：抛 ValueError，禁止既不贴也不报错。
        # C=2 在此形态下由 just_resize 的 4D 格式判定层先行抛 ValueError，
        # 函数内亦有同类兜底守卫；两层任一抛错均满足"禁静默"判据。
        target = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
        source = torch.full((1, 2, 2, 2), 0.5, dtype=torch.float32)
        box = torch.tensor([[1, 1, 5, 5]], dtype=torch.int64)

        with self.assertRaises(ValueError):
            paste_into_box(target, source, box)

    def test_integral_float_box_accepted(self):
        # 整数值浮点 box：正常贴入。
        target = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
        source = torch.full((1, 2, 2, 3), 0.5, dtype=torch.float32)
        box = torch.tensor([[0.0, 0.0, 4.0, 4.0]])

        out = paste_into_box(target, source, box)

        self.assertEqual(out.shape, (1, 8, 8, 3))
        self.assertTrue(torch.allclose(out[0, :4, :4, :], torch.full((4, 4, 3), 0.5), atol=1e-6))
        self.assertTrue(torch.all(out[0, 4:, :, :] == 0))
        self.assertTrue(torch.all(out[0, :, 4:, :] == 0))

    def test_nonintegral_float_box_raises_valueerror_with_actual_value(self):
        # 非整数浮点（如 1.5）：抛 ValueError 且文案含实际值，禁四舍五入/截断。
        target = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
        source = torch.full((1, 2, 2, 3), 0.5, dtype=torch.float32)

        for bad in (1.5, 4.5):
            box = torch.tensor([[0.0, 0.0, bad, 4.0]])
            with self.subTest(box=box.tolist()), self.assertRaisesRegex(ValueError, re.escape(repr(bad))):
                paste_into_box(target, source, box)


if __name__ == "__main__":
    unittest.main(verbosity=2)
