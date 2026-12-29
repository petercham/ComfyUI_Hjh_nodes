"""IMG-FORMAT：`OpsVisionFormat` / `OpsResize` 显式 `src_format` 布局声明回归。

覆盖票面⑤七组：
1. check 声明 size 推导与 extra 五元组（含不校验通道值 ∈ {1,3,4}）
2. BHWC 声明版双端歧义组合对拍（含探针 §3.2 五例复跑），max diff == 0
   —— 参照走同后端：手工 permute 为 BCHW 后以 `src_format='bchw'` 声明再走
   同一 numpy/cv2 内核，再 permute 回 BHWC 比较（跨后端 cv2/torch 非逐位相等）。
3. BCHW 侧对称：torch BCHW 声明版 vs 手工 permute 为 BHWC + `src_format='bhwc'`
4. 回程一致性专项：numpy uint8 BHWC H=3、目标高 ∈ {1,3,4}，专抓 `_process`
   尾部恢复未声明的半截修复（结果 BHWC 首维落入通道集合时启发式会误读 bchw）
5. mask 路径声明（'bhwc' / 'bhw'）
6. 默认行为冻结：无声明 `check((1,3,5,3))` 仍判 'bchw'
7. 非法声明抛 ValueError

运行（自 ComfyUI 根用 python_embeded）：
    ./python_embeded/python.exe -m unittest custom_nodes.ComfyUI_Hjh_nodes.tests.test_ops_vision_format_src_format -v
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


def _np_f32(shape):
    n = int(np.prod(shape))
    return (np.arange(n, dtype=np.float32) / max(n, 1)).reshape(shape)


def _np_u8(shape):
    n = int(np.prod(shape))
    return (np.arange(n, dtype=np.uint32) % 256).astype(np.uint8).reshape(shape)


def _max_diff(a, b):
    return float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.size else 0.0


# ---------------- 1. check 声明 ----------------
class CheckDeclarationTests(unittest.TestCase):
    def test_bhwc_vs_bchw_same_shape(self):
        arr = np.zeros((1, 3, 5, 3), dtype=np.uint8)
        fmt, size, _ = F.check(arr, src_format='bhwc')
        self.assertEqual(fmt, 'bhwc')
        self.assertEqual(tuple(size), (3, 5))
        fmt, size, _ = F.check(arr, src_format='bchw')
        self.assertEqual(fmt, 'bchw')
        self.assertEqual(tuple(size), (5, 3))

    def test_extra_five_tuple(self):
        arr = _np_u8((1, 3, 5, 3))
        result = F.check(arr, extra=True, src_format='bhwc')
        self.assertEqual(len(result), 5)
        fmt, size, shape, otype, dtype = result
        self.assertEqual(fmt, 'bhwc')
        self.assertEqual(tuple(size), (3, 5))
        self.assertEqual(tuple(shape), (1, 3, 5, 3))
        self.assertIs(otype, np.ndarray)
        self.assertEqual(dtype, np.uint8)

    def test_declaration_skips_channel_validation(self):
        # 通道轴位置由声明决定：末维 2 / shape[1]=2 均不在 {1,3,4} 亦不拒绝。
        fmt, size, _ = F.check(np.zeros((1, 3, 5, 2), dtype=np.uint8), src_format='bhwc')
        self.assertEqual((fmt, tuple(size)), ('bhwc', (3, 5)))
        fmt, size, _ = F.check(np.zeros((1, 2, 5, 3), dtype=np.uint8), src_format='bchw')
        self.assertEqual((fmt, tuple(size)), ('bchw', (5, 3)))

    def test_other_formats_size_derivation(self):
        cases = [
            ((5, 7), 'hw', (5, 7)),
            ((5, 7, 3), 'hwc', (5, 7)),
            ((3, 5, 7), 'chw', (5, 7)),
            ((2, 5, 7), 'bhw', (5, 7)),  # is_mask 下声明
        ]
        for shape, decl, expected in cases:
            with self.subTest(shape=shape, decl=decl):
                fmt, size, _ = F.check(np.zeros(shape, dtype=np.uint8),
                                       is_mask=(decl == 'bhw'), src_format=decl)
                self.assertEqual((fmt, tuple(size)), (decl, expected))


# ---------------- 2. BHWC 声明版双端歧义组合对拍 ----------------
class BhwcAmbiguityParityTests(unittest.TestCase):
    def _assert_bhwc_declared_matches_bchw_reference(self, h, w, c=3, dst_w=7, dst_h=2):
        src = _np_f32((1, h, w, c))
        out = OpsResize.just_resize(src.copy(), dst_w, dst_h, 'bilinear',
                                    src_format='bhwc')
        self.assertEqual(out.shape, (1, dst_h, dst_w, c),
                         f"BHWC (1,{h},{w},{c}) -> {dst_w}x{dst_h}")
        ref_bchw = OpsResize.just_resize(
            np.transpose(src, (0, 3, 1, 2)).copy(), dst_w, dst_h, 'bilinear',
            src_format='bchw')
        ref_back = np.transpose(ref_bchw, (0, 2, 3, 1))
        self.assertEqual(ref_back.shape, out.shape)
        diff = _max_diff(out, ref_back)
        self.assertEqual(diff, 0.0,
                         f"BHWC (1,{h},{w},{c}) -> {dst_w}x{dst_h}: max diff {diff} != 0")

    def test_h_in_channel_set_w_outside(self):
        for h in (1, 3, 4):
            for w in (5, 6):
                with self.subTest(h=h, w=w):
                    self._assert_bhwc_declared_matches_bchw_reference(h, w)

    def test_h_and_w_both_in_channel_set(self):
        for h in (1, 3, 4):
            for w in (1, 3, 4):
                with self.subTest(h=h, w=w):
                    self._assert_bhwc_declared_matches_bchw_reference(h, w)

    def test_probe_3_2_five_cases(self):
        # 探针 §3.2 五例复跑（输入 (1,H,W,C) 与目标宽×高）。
        for (h, w, c, dst_w, dst_h) in [
            (1, 5, 3, 7, 2), (3, 5, 3, 7, 2), (4, 5, 3, 7, 2),
            (3, 5, 1, 4, 2), (3, 5, 4, 7, 2),
        ]:
            with self.subTest(h=h, w=w, c=c, dst=f"{dst_w}x{dst_h}"):
                self._assert_bhwc_declared_matches_bchw_reference(
                    h, w, c=c, dst_w=dst_w, dst_h=dst_h)


# ---------------- 3. BCHW 侧对称 ----------------
class BchwSymmetryTests(unittest.TestCase):
    def test_bchw_declared_matches_bhwc_reference(self):
        for c, heights in [(1, (2, 5)), (3, (2, 5)), (4, (2, 5))]:
            for h in heights:
                self.assertNotEqual(h, c)  # H ≠ C 前置条件
                for w in (1, 3, 4):  # W ∈ 通道集合（双端歧义侧）
                    with self.subTest(c=c, h=h, w=w):
                        src = torch.from_numpy(_np_f32((1, c, h, w)))
                        out = OpsResize.just_resize(src.clone(), 7, 2, 'bilinear',
                                                    src_format='bchw')
                        self.assertEqual(tuple(out.shape), (1, c, 2, 7))
                        ref_bhwc = OpsResize.just_resize(
                            src.permute(0, 2, 3, 1).contiguous(), 7, 2, 'bilinear',
                            src_format='bhwc')
                        ref_back = ref_bhwc.permute(0, 3, 1, 2).contiguous()
                        self.assertEqual(tuple(ref_back.shape), tuple(out.shape))
                        diff = _max_diff(out.numpy(), ref_back.numpy())
                        self.assertEqual(diff, 0.0,
                                         f"BCHW (1,{c},{h},{w}): max diff {diff} != 0")


# ---------------- 4. 回程一致性专项 ----------------
class ReturnPathConsistencyTests(unittest.TestCase):
    def test_numpy_u8_bhwc_h3_returns_bhwc(self):
        # 目标高 3 ∈ {1,3,4}：结果 BHWC (1,3,7,3) 若回程未声明，
        # 启发式首维优先会误读 bchw 并把输出改成 (1,7,3,3)。
        src = _np_u8((1, 3, 5, 3))
        out = OpsResize.just_resize(src.copy(), 7, 3, 'bilinear', src_format='bhwc')
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.ndim, 4)
        self.assertEqual(out.shape, (1, 3, 7, 3))
        self.assertEqual(out.dtype, np.uint8)

    def test_torch_bchw_returns_bchw(self):
        src = torch.from_numpy(_np_f32((1, 3, 3, 5)))
        out = OpsResize.just_resize(src.clone(), 7, 2, 'bilinear', src_format='bchw')
        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(tuple(out.shape), (1, 3, 2, 7))
        self.assertEqual(out.dtype, torch.float32)


# ---------------- 5. mask 路径声明 ----------------
class MaskDeclarationTests(unittest.TestCase):
    def test_mask_bhwc_declaration(self):
        src = _np_u8((1, 3, 5, 1))
        out = OpsResize.just_resize(src.copy(), 7, 3, 'bilinear',
                                    is_mask=True, src_format='bhwc')
        self.assertEqual(out.shape, (1, 3, 7, 1))
        self.assertEqual(out.dtype, np.uint8)

    def test_mask_bhw_declaration(self):
        src = _np_u8((1, 3, 5))
        out = OpsResize.just_resize(src.copy(), 7, 2, 'bilinear',
                                    is_mask=True, src_format='bhw')
        self.assertEqual(out.shape, (1, 2, 7))
        self.assertEqual(out.dtype, np.uint8)


# ---------------- 6. 默认行为冻结 ----------------
class DefaultBehaviorFreezeTests(unittest.TestCase):
    def test_undeclared_4d_first_dim_priority(self):
        fmt, size, _ = F.check(np.zeros((1, 3, 5, 3), dtype=np.uint8))
        self.assertEqual(fmt, 'bchw')  # 首维优先保留，不抛错
        self.assertEqual(tuple(size), (5, 3))
        fmt, _, _ = F.check(np.zeros((1, 1, 5, 3), dtype=np.uint8))
        self.assertEqual(fmt, 'bchw')

    def test_undeclared_just_resize_still_works(self):
        src = _np_f32((2, 5, 7, 3))
        out = OpsResize.just_resize(src.copy(), 7, 5, 'bilinear')
        self.assertEqual(out.shape, (2, 5, 7, 3))


# ---------------- 7. 非法声明 ----------------
class IllegalDeclarationTests(unittest.TestCase):
    def test_unknown_format(self):
        with self.assertRaises(ValueError):
            F.check(np.zeros((1, 3, 5, 3), dtype=np.uint8), src_format='xyz')

    def test_ndim_mismatch(self):
        with self.assertRaises(ValueError):
            F.check(np.zeros((5, 7, 3), dtype=np.uint8), src_format='bhwc')
        with self.assertRaises(ValueError):
            F.check(np.zeros((1, 3, 5, 3), dtype=np.uint8), src_format='hwc')

    def test_pil_only_none_or_pil(self):
        img = Image.new('RGB', (7, 5))
        with self.assertRaises(ValueError):
            F.check(img, src_format='bhwc')
        fmt, size, _ = F.check(img, src_format='pil')
        self.assertEqual((fmt, tuple(size)), ('pil', (5, 7)))

    def test_mask_valid_set(self):
        # 'chw' 不在 valid_formats_mask 内。
        with self.assertRaises(ValueError):
            F.check(np.zeros((3, 5, 7), dtype=np.uint8), is_mask=True, src_format='chw')

    def test_illegal_declaration_via_just_resize(self):
        with self.assertRaises(ValueError):
            OpsResize.just_resize(_np_f32((1, 3, 5, 3)).copy(), 7, 2,
                                  'bilinear', src_format='xyz')


# ---------------- 8. transpose 直调声明 ndim 一致性（YELLOW-CLEANUP） ----------------
class TransposeDeclarationNdimTests(unittest.TestCase):
    """transpose 声明分支补维度数一致性校验（维度表与 check 同源）。"""

    def test_4d_declared_hwc_raises(self):
        # 4D 数据误声明 'hwc' 不得静默返回 5D 结果。
        arr = _np_u8((1, 3, 5, 3))
        with self.assertRaises(ValueError) as ctx:
            F.transpose(arr, src_format='hwc')
        msg = str(ctx.exception)
        self.assertIn("'hwc'", msg)
        self.assertIn("数据 ndim=4", msg)
        self.assertIn("期望 ndim=3", msg)

    def test_4d_declared_bhwc_and_bchw_convert(self):
        arr = _np_u8((1, 3, 5, 3))
        out = F.transpose(arr.copy(), src_format='bhwc')
        self.assertEqual(out.shape, (1, 3, 5, 3))
        out = F.transpose(arr.copy(), src_format='bchw')
        self.assertEqual(out.shape, (1, 5, 3, 3))  # BCHW(C=3,H=5,W=3) -> BHWC

    def test_3d_declarations_convert(self):
        out = F.transpose(_np_u8((3, 5, 3)).copy(), src_format='hwc')
        self.assertEqual(out.shape, (1, 3, 5, 3))
        out = F.transpose(_np_u8((3, 5, 3)).copy(), src_format='chw')
        self.assertEqual(out.shape, (1, 5, 3, 3))  # CHW(C=3,H=5,W=3) -> BHWC
        out = F.transpose(_np_u8((1, 3, 5)).copy(), dst_format='bhw',
                          is_mask=True, src_format='bhw')
        self.assertEqual(out.shape, (1, 3, 5))

    def test_mask_ndim_mismatch_raises(self):
        # mask 侧：4D 数据声明 'bhw'（期望 3D）同样抛错。
        with self.assertRaises(ValueError) as ctx:
            F.transpose(_np_u8((1, 3, 5, 1)), is_mask=True, src_format='bhw')
        self.assertIn("期望 ndim=3", str(ctx.exception))
        # mask 侧：3D 数据声明 'bhwc'（期望 4D）抛错。
        with self.assertRaises(ValueError):
            F.transpose(_np_u8((1, 3, 5)), is_mask=True, src_format='bhwc')

    def test_torch_ndim_mismatch_raises(self):
        with self.assertRaises(ValueError) as ctx:
            F.transpose(torch.from_numpy(_np_u8((1, 3, 5, 3))),
                        src_format='chw')
        self.assertIn("数据 ndim=4", str(ctx.exception))
        self.assertIn("期望 ndim=3", str(ctx.exception))


if __name__ == '__main__':
    unittest.main(verbosity=2)
