"""paste_into_box alpha 判据回归测试。

缺陷：image_utils.paste_into_box 内 alpha 分支误以 ``resized_source.shape[2] == 4``
（第二维＝宽度 w）判透明通道，而非通道维 ``shape[3]``。当目标框宽 w=4 且输入为
C=3 时误命中 alpha 分支，对 3 通道张量做 alpha 切分抛 RuntimeError。

轴序依据：paste_into_box 以 ``source[i].unsqueeze(0)``（BHWC）调用
OpsResize.just_resize，_prepare/_restore_shape_and_dtype 按原形状类型恢复，
故 resized_source 为 (1, h, w, C)：shape[1]=h、shape[2]=w、shape[3]=通道数。

数值依据：贴入区期望值以直接调用 OpsResize.just_resize(..., resampler="bilinear")
独立复算对照；alpha 混合期望按 ``pasted*(1-a) + src*a`` 手工计算。

运行（自 ComfyUI 根用 python_embeded）：
    ./python_embeded/python.exe -m unittest custom_nodes.ComfyUI_Hjh_nodes.tests.test_paste_into_box_alpha -v
"""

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


class TestPasteIntoBoxAlpha(unittest.TestCase):
    def test_w4_c3_original_bug_case(self):
        # 原报错用例：int64 box [[2,2,6,8]] → w=4，resized (1,6,4,3) 曾误判 alpha。
        target = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
        source = torch.full((1, 2, 2, 3), 0.5, dtype=torch.float32)
        box = torch.tensor([[2, 2, 6, 8]], dtype=torch.int64)

        out = paste_into_box(target, source, box)

        self.assertEqual(out.shape, (1, 8, 8, 3))
        self.assertEqual(out.dtype, torch.float32)
        region = out[0, 2:8, 2:6, :]
        self.assertTrue(
            torch.allclose(region, torch.full_like(region, 0.5), atol=1e-6),
            f"贴入区应恒为 0.5，实得 min={region.min().item()} max={region.max().item()}",
        )
        expected = _expected_resized(source[0], 4, 6)[0]
        self.assertTrue(torch.allclose(region, expected, atol=1e-6))
        # 贴入区外保持目标原值
        self.assertTrue(torch.all(out[0, :2, :, :] == 0))
        self.assertTrue(torch.all(out[0, :, :2, :] == 0))
        self.assertTrue(torch.all(out[0, :, 6:, :] == 0))

    def test_w4_c4_rgba_alpha_blend_half(self):
        # w=4 且 C=4：真 alpha 输入仍走 alpha 分支，按 a=0.5 混合。
        target = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
        source = torch.zeros((1, 2, 2, 4), dtype=torch.float32)
        source[..., 0] = 0.8
        source[..., 1] = 0.4
        source[..., 2] = 0.2
        source[..., 3] = 0.5
        box = torch.tensor([[2, 2, 6, 8]], dtype=torch.int64)

        out = paste_into_box(target, source, box)

        self.assertEqual(out.shape, (1, 8, 8, 3))
        region = out[0, 2:8, 2:6, :]
        # 手工计算：0*(1-0.5) + rgb*0.5 = (0.4, 0.2, 0.1)
        expected = torch.tensor([0.4, 0.2, 0.1], dtype=torch.float32)
        self.assertTrue(
            torch.allclose(region, expected.expand_as(region), atol=1e-6),
            f"alpha=0.5 混合应得 (0.4, 0.2, 0.1)，实得 {region.flatten()[:3].tolist()}",
        )

    def test_w4_c4_rgba_alpha_full_and_zero(self):
        # alpha=1 全覆盖（贴入区＝源 RGB）；alpha=0 不覆盖（保留目标原值）。
        box = torch.tensor([[0, 0, 4, 4]], dtype=torch.int64)

        target = torch.full((1, 4, 4, 3), 0.25, dtype=torch.float32)
        src_opaque = torch.zeros((1, 1, 1, 4), dtype=torch.float32)
        src_opaque[..., 0] = 1.0
        src_opaque[..., 1] = 0.0
        src_opaque[..., 2] = 0.0
        src_opaque[..., 3] = 1.0
        out = paste_into_box(target, src_opaque, box)
        self.assertTrue(
            torch.allclose(out[0, :, :, 0], torch.ones_like(out[0, :, :, 0]), atol=1e-6)
        )
        self.assertTrue(torch.all(out[0, :, :, 1:] == 0))

        target2 = torch.full((1, 4, 4, 3), 0.25, dtype=torch.float32)
        src_transparent = src_opaque.clone()
        src_transparent[..., 3] = 0.0
        out2 = paste_into_box(target2, src_transparent, box)
        self.assertTrue(torch.allclose(out2, target2, atol=1e-6))

    def test_control_w8_c3(self):
        # 源取 H=5（shape[1]∉{1,3,4}），使 _prepare 无歧义判为 BHWC；
        # (n,3,3,3) 或 shape[1]∈{1,3,4} 的夹具会被按 BCHW 直通。
        # box 取完全落内（超出目标的钳制路径是另一既有缺陷，不在本票范围）。
        target = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
        source = torch.full((1, 5, 2, 3), 0.75, dtype=torch.float32)
        box = torch.tensor([[0, 0, 8, 8]], dtype=torch.int64)  # w=8,h=8

        out = paste_into_box(target, source, box)

        self.assertEqual(out.shape, (1, 8, 8, 3))
        self.assertTrue(torch.allclose(out, torch.full_like(out, 0.75), atol=1e-6))

    def test_control_w6_c3(self):
        target = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
        source = torch.full((1, 2, 2, 3), 0.3, dtype=torch.float32)
        box = torch.tensor([[1, 1, 7, 7]], dtype=torch.int64)  # w=6,h=6

        out = paste_into_box(target, source, box)

        self.assertEqual(out.shape, (1, 8, 8, 3))
        region = out[0, 1:7, 1:7, :]
        self.assertTrue(torch.allclose(region, torch.full_like(region, 0.3), atol=1e-6))
        self.assertTrue(torch.all(out[0, :, 7:, :] == 0))

    def test_control_w6_c4_alpha(self):
        # w≠4 的 RGBA 控制组：alpha 分支仍按通道维触发。
        target = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
        source = torch.zeros((1, 2, 2, 4), dtype=torch.float32)
        source[..., 0] = 1.0
        source[..., 1] = 1.0
        source[..., 2] = 1.0
        source[..., 3] = 0.25
        box = torch.tensor([[0, 0, 6, 6]], dtype=torch.int64)  # w=6,h=6

        out = paste_into_box(target, source, box)

        self.assertEqual(out.shape, (1, 8, 8, 3))
        self.assertTrue(
            torch.allclose(out[0, :6, :6, :], torch.full((6, 6, 3), 0.25, dtype=torch.float32), atol=1e-6)
        )

    def test_mask_3d_branch_unaffected(self):
        # face_nodes 两处调用的形态：3 维掩码走加法分支，不触 alpha 判据。
        target = torch.zeros((1, 8, 8), dtype=torch.float32)
        source = torch.full((1, 2, 2), 0.5, dtype=torch.float32)
        box = torch.tensor([[2, 2, 6, 8]], dtype=torch.int64)  # w=4

        out = paste_into_box(target, source, box)

        self.assertEqual(out.shape, (1, 8, 8))
        self.assertEqual(out.dtype, torch.float32)
        expected = _expected_resized(source[0], 4, 6)[0]
        self.assertTrue(torch.allclose(out[0, 2:8, 2:6], expected, atol=1e-6))
        self.assertTrue(torch.all(out[0, :2, :] == 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
