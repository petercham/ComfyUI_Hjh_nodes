"""P2-B 对拍测试：本地 `utils.ops_math.OpsMath` vs 上游 `custom_nodes.opvision.Math`。

覆盖子集（与 P2-B 票一致）：clamp / adaptive_mapping / linear_mapping / get_range。
容差写死：float32 max|Δ| ≤ 1e-6 且 shape 一致；整数目标映射逐元素精确相等；
overflow 边界（恰好 0.15 放行、超出抛 ValueError）双边行为一致。
夹具全部确定性合成，不用随机数。

运行（自 ComfyUI 根用 python_embeded）：
    ./python_embeded/python.exe -m pytest custom_nodes/ComfyUI_Hjh_nodes/tests/test_ops_math_parity.py -q
或自本仓根：
    ../../python_embeded/python.exe -m pytest tests/test_ops_math_parity.py -q

若上游无法导入，本文件明确报错退出，绝不静默跳过。
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

_COMFY_ROOT = Path(__file__).resolve().parents[3]
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))

try:
    from custom_nodes.opvision import Math as UpstreamMath
except ImportError as exc:  # 不在 ComfyUI 根运行等环境问题：硬失败，不跳过
    raise RuntimeError(
        f"上游 custom_nodes.opvision.Math 无法导入（需自 ComfyUI 根以 python_embeded 运行）: {exc}"
    ) from exc

try:
    from custom_nodes.ComfyUI_Hjh_nodes.utils.ops_math import OpsMath as LocalMath
except ImportError as exc:
    raise RuntimeError(f"本地 utils.ops_math.OpsMath 无法导入: {exc}") from exc

FLOAT_TOL = 1e-6


def _assert_np_close(case, got, want, tol=FLOAT_TOL):
    got = np.asarray(got)
    want = np.asarray(want)
    case.assertEqual(got.shape, want.shape, f"shape 不一致: {got.shape} vs {want.shape}")
    case.assertEqual(got.dtype, want.dtype, f"dtype 不一致: {got.dtype} vs {want.dtype}")
    case.assertLessEqual(float(np.max(np.abs(got.astype(np.float64) - want.astype(np.float64)))),
                         tol, f"数值偏差超容差 {tol}")


def _assert_torch_close(case, got, want, tol=FLOAT_TOL):
    case.assertIsInstance(got, torch.Tensor)
    case.assertIsInstance(want, torch.Tensor)
    case.assertEqual(tuple(got.shape), tuple(want.shape), "shape 不一致")
    case.assertEqual(got.dtype, want.dtype, f"dtype 不一致: {got.dtype} vs {want.dtype}")
    case.assertLessEqual(float((got.double() - want.double()).abs().max()), tol,
                         f"数值偏差超容差 {tol}")


class TestClampParity(unittest.TestCase):
    """clamp：numpy/torch × float/int × 界内/界外/等于界。"""

    def test_numpy_float(self):
        x = np.array([-1.5, 0.0, 0.25, 1.0, 2.5], dtype=np.float32)
        _assert_np_close(self, LocalMath.clamp(x, 0.0, 1.0),
                         UpstreamMath.clamp(x, 0.0, 1.0))

    def test_numpy_int_bounds(self):
        x = np.array([300, -5, 0, 128, 255], dtype=np.int32)
        got = LocalMath.clamp(x, 0, 255)
        want = UpstreamMath.clamp(x, 0, 255)
        _assert_np_close(self, got, want)
        self.assertTrue(np.array_equal(got, want))

    def test_numpy_uint8_input(self):
        x = np.array([0, 128, 255], dtype=np.uint8)
        _assert_np_close(self, LocalMath.clamp(x, 10, 200),
                         UpstreamMath.clamp(x, 10, 200))

    def test_torch_float(self):
        x = torch.tensor([-1.5, 0.0, 0.25, 1.0, 2.5], dtype=torch.float32)
        _assert_torch_close(self, LocalMath.clamp(x, 0.0, 1.0),
                            UpstreamMath.clamp(x, 0.0, 1.0))

    def test_torch_int(self):
        x = torch.tensor([300, -5, 0, 128, 255], dtype=torch.int64)
        got = LocalMath.clamp(x, 0, 255)
        want = UpstreamMath.clamp(x, 0, 255)
        _assert_torch_close(self, got, want)
        self.assertTrue(torch.equal(got, want))


class TestLinearMappingParity(unittest.TestCase):
    """linear_mapping：典型对 + 同范围恒等。"""

    def test_numpy_uint8_to_pixel(self):
        x = np.array([0, 64, 128, 192, 255], dtype=np.uint8)
        _assert_np_close(self, LocalMath.linear_mapping(
            x, src_range_name="uint8", dst_range_name="pixel"),
            UpstreamMath.linear_mapping(x, src_range_name="uint8", dst_range_name="pixel"))

    def test_numpy_pixel_to_uint8_exact(self):
        x = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
        got = LocalMath.linear_mapping(x, src_range_name="pixel", dst_range_name="uint8")
        want = UpstreamMath.linear_mapping(x, src_range_name="pixel", dst_range_name="uint8")
        _assert_np_close(self, got, want)
        self.assertTrue(np.array_equal(got, want), "整数目标映射须逐元素精确相等")

    def test_torch_sample_to_int16_exact(self):
        x = torch.linspace(-1.0, 1.0, 9, dtype=torch.float32)
        got = LocalMath.linear_mapping(x, src_range_name="sample", dst_range_name="int16")
        want = UpstreamMath.linear_mapping(x, src_range_name="sample", dst_range_name="int16")
        _assert_torch_close(self, got, want)
        self.assertTrue(torch.equal(got, want), "整数目标映射须逐元素精确相等")

    def test_same_range_identity(self):
        x = np.array([1, 2, 3], dtype=np.uint8)
        self.assertIs(LocalMath.linear_mapping(
            x, src_range_name="uint8", dst_range_name="uint8"), x)
        self.assertIs(UpstreamMath.linear_mapping(
            x, src_range_name="uint8", dst_range_name="uint8"), x)


class TestAdaptiveMappingParity(unittest.TestCase):
    """adaptive_mapping：uint8↔float32、float32↔int16 等典型对。"""

    def test_numpy_float_data_uint8_ref_dst_uint8(self):
        data = np.linspace(0.0, 1.0, 9, dtype=np.float32)
        ref = np.array([0, 100, 200, 255], dtype=np.uint8)
        _assert_np_close(self, LocalMath.adaptive_mapping(
            data, ref, ref_range_name="uint8", dst_range_name="uint8"),
            UpstreamMath.adaptive_mapping(
                data, ref, ref_range_name="uint8", dst_range_name="uint8"))

    def test_numpy_sample_to_int16(self):
        data = np.linspace(-1.0, 1.0, 9, dtype=np.float32)
        ref = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
        got = LocalMath.adaptive_mapping(data, ref, ref_range_name="sample",
                                         dst_range_name="int16")
        want = UpstreamMath.adaptive_mapping(data, ref, ref_range_name="sample",
                                             dst_range_name="int16")
        _assert_np_close(self, got, want)
        self.assertTrue(np.array_equal(got, want))

    def test_numpy_uint8_data_float_ref_dst_pixel(self):
        data = np.array([0, 85, 170, 255], dtype=np.uint8)
        ref = np.linspace(0.0, 1.0, 5, dtype=np.float32)
        _assert_np_close(self, LocalMath.adaptive_mapping(
            data, ref, ref_range_name="pixel", dst_range_name="pixel"),
            UpstreamMath.adaptive_mapping(
                data, ref, ref_range_name="pixel", dst_range_name="pixel"))

    def test_torch_sample_to_int16(self):
        data = torch.linspace(-1.0, 1.0, 9, dtype=torch.float32)
        ref = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32)
        got = LocalMath.adaptive_mapping(data, ref, ref_range_name="sample",
                                         dst_range_name="int16")
        want = UpstreamMath.adaptive_mapping(data, ref, ref_range_name="sample",
                                             dst_range_name="int16")
        _assert_torch_close(self, got, want)
        self.assertTrue(torch.equal(got, want))

    def test_torch_uint8_range_to_pixel(self):
        data = torch.tensor([0.0, 64.0, 128.0, 255.0], dtype=torch.float32)
        ref = torch.tensor([0.0, 255.0], dtype=torch.float32)
        _assert_torch_close(self, LocalMath.adaptive_mapping(
            data, ref, ref_range_name="uint8", dst_range_name="pixel"),
            UpstreamMath.adaptive_mapping(
                data, ref, ref_range_name="uint8", dst_range_name="pixel"))

    def test_constant_data_both_backends(self):
        # data 全相等 → 第二段 linear_mapping 源范围为常量，走常量映射分支。
        data_np = np.full((4,), 0.5, dtype=np.float32)
        ref_np = np.array([0, 255], dtype=np.uint8)
        _assert_np_close(self, LocalMath.adaptive_mapping(
            data_np, ref_np, ref_range_name="uint8", dst_range_name="uint8"),
            UpstreamMath.adaptive_mapping(
                data_np, ref_np, ref_range_name="uint8", dst_range_name="uint8"))
        data_t = torch.full((4,), 0.5, dtype=torch.float32)
        ref_t = torch.tensor([0.0, 255.0], dtype=torch.float32)
        _assert_torch_close(self, LocalMath.adaptive_mapping(
            data_t, ref_t, ref_range_name="uint8", dst_range_name="uint8"),
            UpstreamMath.adaptive_mapping(
                data_t, ref_t, ref_range_name="uint8", dst_range_name="uint8"))


class TestOverflowBoundary(unittest.TestCase):
    """overflow=0.15 边界：恰好放行，超出抛 ValueError（双边一致）。

    以 uint8 源范围 (0, 255) 为例：sym_diff = 0.15 * 255 = 38.25，
    允许上限 293.25；下限 -38.25。
    """

    def test_numpy_boundary_exact_ok(self):
        ref = np.array([0.0, 293.25], dtype=np.float32)
        data = np.array([0.0, 1.0], dtype=np.float32)
        for fn in (LocalMath, UpstreamMath):
            fn.adaptive_mapping(data, ref, ref_range_name="uint8", dst_range_name="pixel")

    def test_numpy_beyond_raises(self):
        ref = np.array([0.0, 294.0], dtype=np.float32)
        data = np.array([0.0, 1.0], dtype=np.float32)
        for fn in (LocalMath, UpstreamMath):
            with self.assertRaises(ValueError):
                fn.adaptive_mapping(data, ref, ref_range_name="uint8",
                                    dst_range_name="pixel")

    def test_torch_boundary_exact_ok(self):
        ref = torch.tensor([0.0, 293.25], dtype=torch.float32)
        data = torch.tensor([0.0, 1.0], dtype=torch.float32)
        for fn in (LocalMath, UpstreamMath):
            fn.adaptive_mapping(data, ref, ref_range_name="uint8", dst_range_name="pixel")

    def test_torch_beyond_raises(self):
        ref = torch.tensor([0.0, 294.0], dtype=torch.float32)
        data = torch.tensor([0.0, 1.0], dtype=torch.float32)
        for fn in (LocalMath, UpstreamMath):
            with self.assertRaises(ValueError):
                fn.adaptive_mapping(data, ref, ref_range_name="uint8",
                                    dst_range_name="pixel")

    def test_linear_mapping_overflow_raises_both(self):
        x = np.array([0.0, 300.0], dtype=np.float32)
        for fn in (LocalMath, UpstreamMath):
            with self.assertRaises(ValueError):
                fn.linear_mapping(x, src_range_name="uint8", dst_range_name="pixel")


class TestGetRangeParity(unittest.TestCase):
    """get_range 子集：含 float 名返回 (None, None) 的上游原行为。"""

    def test_subset(self):
        cases = {
            "uint8": (0.0, 255.0),
            "int16": (-32768.0, 32767.0),
            "float32": (None, None),
            "float64": (None, None),
            "pixel": (0.0, 1.0),
            "unit": (1.0, 1024.0),
            "sample": (-1.0, 1.0),
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(LocalMath.get_range(name), expected)
                self.assertEqual(UpstreamMath.get_range(name), expected)


if __name__ == "__main__":
    unittest.main()
