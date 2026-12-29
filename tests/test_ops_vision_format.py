"""OP-2：本地 `utils/common_utils.OpsVisionFormat` 回调层验收测试。

覆盖：
- check() 分类表（4D 歧义组合、3D is_mask × 首维、2D mask 进出）
- normalize 固定范围 pixel 模式往返（禁止数据拉伸）
- 转置真值表：全部合法 (src,dst) 对 × {np, torch} × {f32, u8}
- _to_pil 五形态（恒返回 list、固定范围像素正确）
- 跨 dtype 直调（predictor 形态）与 OpsResize ndim 家族保持

运行（自 ComfyUI 根用 python_embeded）：
    ./python_embeded/python.exe -m pytest custom_nodes/ComfyUI_Hjh_nodes/tests/test_ops_vision_format.py -q
或自本仓根：
    ../../python_embeded/python.exe -m pytest tests/test_ops_vision_format.py -q
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_COMFY_ROOT = Path(__file__).resolve().parents[3]
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))

from custom_nodes.ComfyUI_Hjh_nodes.utils.common_utils import (  # noqa: E402
    OpsResize,
    OpsVisionFormat as F,
)

B, H, W, C = 2, 5, 7, 3


def _shape_of(fmt, b=B, h=H, w=W, c=C):
    # c 参数为实际通道数；无通道源补单通道时调用方传 c=1
    return {
        "hw": (h, w), "hwc": (h, w, c), "chw": (c, h, w),
        "bhw": (b, h, w), "bhwc": (b, h, w, c), "bchw": (b, c, h, w),
    }[fmt]


_BATCH_FORMATS = {"bhw", "bhwc", "bchw"}


# ---------------- check() 分类表 ----------------
class CheckClassificationTests(unittest.TestCase):
    def test_4d_bchw_first(self):
        for shape in [(B, 1, H, W), (B, 3, H, W)]:
            fmt, size, _ = F.check(np.zeros(shape, dtype=np.uint8))
            self.assertEqual(fmt, "bchw", shape)
            self.assertEqual(size, (H, W), shape)

    def test_4d_bhwc_last(self):
        for shape in [(B, H, W, 1), (B, H, W, 3), (B, H, W, 4)]:
            fmt, size, _ = F.check(np.zeros(shape, dtype=np.uint8))
            self.assertEqual(fmt, "bhwc", shape)
            self.assertEqual(size, (H, W), shape)

    def test_4d_no_channel_anchor_rejected(self):
        with self.assertRaises(ValueError):
            F.check(np.zeros((B, H, 3, W), dtype=np.uint8))

    def test_3d_channel_last_wins(self):
        for is_mask in (False, True):
            fmt, size, _ = F.check(np.zeros((H, W, 3), dtype=np.uint8), is_mask=is_mask)
            self.assertEqual(fmt, "hwc")
            self.assertEqual(size, (H, W))

    def test_3d_first_dim_one_no_heuristic(self):
        # 首维为 1 的图像仍是 chw（删除 shape[0]==1 启发式）；mask 才是 bhw。
        fmt, size, _ = F.check(np.zeros((1, H, W), dtype=np.float32), is_mask=False)
        self.assertEqual(fmt, "chw")
        self.assertEqual(size, (H, W))
        fmt, _, _ = F.check(np.zeros((1, H, W), dtype=np.uint8), is_mask=True)
        self.assertEqual(fmt, "bhw")

    def test_3d_mask_vs_image_gt_one(self):
        fmt, _, _ = F.check(np.zeros((3, H, W), dtype=np.float32), is_mask=False)
        self.assertEqual(fmt, "chw")
        fmt, _, _ = F.check(np.zeros((2, H, W), dtype=np.uint8), is_mask=True)
        self.assertEqual(fmt, "bhw")

    def test_2d_mask_roundtrip(self):
        hw = np.zeros((H, W), dtype=np.uint8)
        bhw = F.mask(hw.copy(), dst_format="bhw")
        self.assertEqual(bhw.shape, (1, H, W))
        back = F.mask(bhw, dst_format="hw")
        self.assertEqual(back.shape, (H, W))
        fmt, size, _ = F.check(hw, is_mask=True)
        self.assertEqual((fmt, size), ("hw", (H, W)))


# ---------------- normalize 固定范围往返 ----------------
class PixelNormalizeTests(unittest.TestCase):
    def test_u8_to_f32_fixed_range(self):
        out = F.image(np.array([[[0], [128], [255]]], dtype=np.uint8),
                      dst_format="hwc", dst_dtype=np.float32)
        np.testing.assert_allclose(out[0, :, 0], [0.0, 128 / 255, 1.0], atol=1e-6)

    def test_f32_to_u8_round_half_even(self):
        out = F.image(np.array([[[0.0], [0.5], [1.0]]], dtype=np.float32),
                      dst_format="hwc", dst_dtype=np.uint8)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(list(out[0, :, 0]), [0, 128, 255])  # round(127.5)=128

    def test_no_data_stretch(self):
        # max=128 的数据不得被拉满到 1.0
        out = F.image(np.full((2, 3), 128, dtype=np.uint8),
                      dst_format="hwc", dst_dtype=np.float32)
        self.assertAlmostEqual(float(out.max()), 128 / 255, places=6)

    def test_roundtrip_identity(self):
        src = np.arange(256, dtype=np.uint8).reshape(16, 16)
        f = F.image(src.copy(), dst_format="hw", dst_dtype=np.float32)
        back = F.image(f, dst_format="hw", dst_dtype=np.uint8)
        self.assertTrue(np.array_equal(back, src))


# ---------------- 转置真值表 ----------------
def _encode(b, h, w, c):
    return (b * 41 + h * 17 + w * 7 + c * 3) % 256


def _logical_array(fmt, dtype, b_dim=B, c_dim=C):
    """按逻辑坐标 (b,h,w,c) 编码填充；无通道/无批次的维度取 0。"""
    arr = np.zeros(_shape_of(fmt, b=b_dim, c=c_dim), dtype=np.float64)
    it = np.nditer(arr, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        if fmt == "hw":
            b, h, w, c = 0, idx[0], idx[1], 0
        elif fmt == "hwc":
            b, h, w, c = 0, idx[0], idx[1], idx[2]
        elif fmt == "chw":
            b, h, w, c = 0, idx[1], idx[2], idx[0]
        elif fmt == "bhw":
            b, h, w, c = idx[0], idx[1], idx[2], 0
        elif fmt == "bhwc":
            b, h, w, c = idx[0], idx[1], idx[2], idx[3]
        else:
            b, h, w, c = idx[0], idx[2], idx[3], idx[1]
        arr[idx] = _encode(b, h, w, c)
    return arr.astype(dtype)


class TransposeTruthTableTests(unittest.TestCase):
    IMAGE_FORMATS = ["hw", "hwc", "chw", "bhwc", "bchw"]
    MASK_FORMATS = ["hw", "bhw", "hwc", "bhwc", "bchw"]

    def _run(self, src_fmt, dst_fmt, is_mask, backend, dtype):
        src_np = _logical_array(src_fmt, np.float32 if dtype == "f32" else np.uint8)
        data = torch.from_numpy(src_np) if backend == "torch" else src_np.copy()
        out = F._transpose(data, src_fmt, dst_fmt, is_mask=is_mask)
        got = out.detach().cpu().numpy() if isinstance(out, torch.Tensor) else out
        # 无批次源加批为单图（B=1）；有批次源去掉批次取批 0。
        # 无通道源补通道：mask 重复至 3 通道，image 只补单通道（C=1）。
        dst_b = 1 if src_fmt not in _BATCH_FORMATS else B
        dst_c = 1 if (src_fmt in ("hw", "bhw") and not is_mask) else C
        self.assertEqual(got.shape, _shape_of(dst_fmt, b=dst_b, c=dst_c),
                         f"{src_fmt}->{dst_fmt} {backend}/{dtype}")
        self.assertEqual(got.dtype, src_np.dtype)
        expected = _logical_array(dst_fmt, src_np.dtype, b_dim=dst_b, c_dim=dst_c)
        if is_mask and src_fmt in ("hw", "bhw") and dst_fmt in ("hwc", "chw", "bhwc", "bchw"):
            # mask 无通道源补 3 通道时各通道取源值（编码按 c=0），期望按首通道广播。
            chan_axis = {"hwc": -1, "chw": 0, "bhwc": -1, "bchw": 1}[dst_fmt]
            base = expected.take(0, axis=chan_axis)  # 首通道切片（丢通道轴）
            expected = np.broadcast_to(np.expand_dims(base, chan_axis), expected.shape).copy()
        self.assertTrue(np.array_equal(got, expected),
                        f"{src_fmt}->{dst_fmt} {backend}/{dtype}: 值不符")

    def test_image_all_pairs(self):
        for src_fmt in self.IMAGE_FORMATS:
            for dst_fmt in self.IMAGE_FORMATS:
                for backend in ("np", "torch"):
                    for dtype in ("f32", "u8"):
                        with self.subTest(src=src_fmt, dst=dst_fmt, backend=backend, dtype=dtype):
                            self._run(src_fmt, dst_fmt, False, backend, dtype)

    def test_mask_all_pairs(self):
        # mask 无通道源 → 有通道目标重复 3 通道；逻辑编码统一按 c=0（见 _logical_array）。
        for src_fmt in self.MASK_FORMATS:
            for dst_fmt in self.MASK_FORMATS:
                for backend in ("np", "torch"):
                    for dtype in ("f32", "u8"):
                        with self.subTest(src=src_fmt, dst=dst_fmt, backend=backend, dtype=dtype):
                            self._run(src_fmt, dst_fmt, True, backend, dtype)


# ---------------- _to_pil ----------------
class ToPilTests(unittest.TestCase):
    def test_bhwc_f32(self):
        out = F._to_pil(np.full((2, H, W, 3), 0.5, dtype=np.float32))
        self.assertIsInstance(out, list)
        self.assertEqual(len(out), 2)
        for img in out:
            self.assertEqual(img.size, (W, H))
            self.assertEqual(img.mode, "RGB")
            self.assertEqual(set(np.asarray(img).ravel().tolist()), {128})

    def test_bhwc_u8_passthrough(self):
        arr = np.zeros((1, H, W, 3), dtype=np.uint8)
        arr[..., 0], arr[..., 1], arr[..., 2] = 0, 128, 255
        out = F._to_pil(arr)
        px = np.asarray(out[0])
        self.assertTrue(np.all(px[..., 0] == 0) and np.all(px[..., 1] == 128)
                        and np.all(px[..., 2] == 255))

    def test_hwc_f32(self):
        out = F._to_pil(np.full((H, W, 3), 1.0, dtype=np.float32))
        self.assertEqual(len(out), 1)
        self.assertEqual(set(np.asarray(out[0]).ravel().tolist()), {255})

    def test_bchw_f32_channel_first(self):
        out = F._to_pil(np.full((1, 3, H, W), 0.5, dtype=np.float32))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].size, (W, H))
        self.assertEqual(set(np.asarray(out[0]).ravel().tolist()), {128})

    def test_hw_u8(self):
        out = F._to_pil(np.full((H, W), 200, dtype=np.uint8))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].mode, "L")
        self.assertEqual(set(np.asarray(out[0]).ravel().tolist()), {200})

    def test_list_of_pil_rejected(self):
        img = Image.new("RGB", (W, H))
        with self.assertRaises(TypeError):
            F._to_pil([img])
        with self.assertRaises(TypeError):
            F._auto_convert([img])


# ---------------- 跨 dtype 直调 + ndim 家族保持 ----------------
class CrossDtypeDirectTests(unittest.TestCase):
    def test_np_u8_to_f32(self):
        src = (np.arange(H * W * 3, dtype=np.uint32) % 256).astype(np.uint8).reshape(H, W, 3)
        out = F.image(src.copy(), dst_dtype=np.float32)  # 默认 bhwc
        self.assertEqual(out.shape, (1, H, W, 3))
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out[0], src.astype(np.float32) / 255.0, atol=1e-6)

    def test_torch_f32_to_u8(self):
        src = torch.arange(H * W * 3, dtype=torch.float32).reshape(H, W, 3) / (H * W * 3 - 1)
        out = F.image(src.clone(), dst_dtype=np.uint8)
        self.assertEqual(out.dtype, np.uint8)
        expected = np.rint(src.numpy() * 255).astype(np.uint8)
        self.assertTrue(np.array_equal(out[0], expected))


class ResizeNdimFamilyTests(unittest.TestCase):
    def test_mask_bhw_1hw_in_out(self):
        m = ((np.indices((H, W)).sum(axis=0) % 2) * 255).astype(np.uint8)[None, ...]
        out = OpsResize.just_resize(m.copy(), W, H, "bicubic", is_mask=True)
        self.assertEqual(out.shape, (1, H, W))
        self.assertEqual(out.dtype, np.uint8)

    def test_mask_2d_in_out(self):
        m = ((np.indices((H, W)).sum(axis=0) % 2) * 255).astype(np.uint8)
        out = OpsResize.just_resize(m.copy(), W, H, "nearest-exact", is_mask=True)
        self.assertEqual(out.shape, (H, W))

    def test_bhwc_u8_in_out(self):
        src = (np.arange(2 * H * W * 3, dtype=np.uint32) % 256).astype(np.uint8).reshape(2, H, W, 3)
        out = OpsResize.fill_center(src.copy(), W, H, "bicubic")
        self.assertEqual((out.shape, out.dtype), ((2, H, W, 3), np.uint8))


if __name__ == "__main__":
    unittest.main(verbosity=2)
