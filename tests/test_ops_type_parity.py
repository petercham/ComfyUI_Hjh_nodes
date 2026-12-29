"""P2-C 对拍测试：本地 `utils.ops_type.OpsType` vs 上游 `custom_nodes.opvision.Type`。

覆盖（与 P2-C 票一致）：
- convert 全部实测 dtype 规格形态（np.dtype / torch.dtype / "numpy" 框架名 /
  np.ndarray·torch.Tensor 框架类 / device 位置参数 / normalize False·None）
  逐元素精确相等（整数）或 float32 max|Δ| ≤ 1e-6；
- normalize=True 四组对（uint8↔float32、int8↔float32、float32↔uint8、
  uint8↔int16）：本地按语义表断言；上游涉浮点对崩溃登记为已知分歧
  （断言上游抛 TypeError，不以此为失败）；uint8↔int16 上游存活，双边相等；
- unify_inputs：原生 list/tuple → torch 本地成功（上游预期 AttributeError，
  仅断言本地）、kps (5,2) ndim=1 保持 2D、单参返回裸值、device 三种形态；
- operations 三子类导入冒烟：OpsBox/OpsCoord/OpsShape 可导入且继承本地 OpsType。

夹具全部确定性合成，不用随机数。运行（自 ComfyUI 根用 python_embeded）：
    ./python_embeded/python.exe -m pytest custom_nodes/ComfyUI_Hjh_nodes/tests/test_ops_type_parity.py -q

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
    from custom_nodes.opvision import Type as UpstreamType
except ImportError as exc:  # 不在 ComfyUI 根运行等环境问题：硬失败，不跳过
    raise RuntimeError(
        f"上游 custom_nodes.opvision.Type 无法导入（需自 ComfyUI 根以 python_embeded 运行）: {exc}"
    ) from exc

try:
    from custom_nodes.ComfyUI_Hjh_nodes.utils.ops_type import OpsType as LocalType
except ImportError as exc:
    raise RuntimeError(f"本地 utils.ops_type.OpsType 无法导入: {exc}") from exc

FLOAT_TOL = 1e-6


def _as_numpy(data):
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    return np.asarray(data)


def _assert_same(testcase, got, want, label):
    testcase.assertEqual(type(got), type(want), f"{label}: 框架类型不一致")
    testcase.assertEqual(np.asarray(_as_numpy(got)).shape,
                         np.asarray(_as_numpy(want)).shape, f"{label}: shape 不一致")
    got_np, want_np = _as_numpy(got), _as_numpy(want)
    testcase.assertEqual(str(got_np.dtype), str(want_np.dtype), f"{label}: dtype 不一致")
    if np.issubdtype(want_np.dtype, np.floating):
        diff = float(np.max(np.abs(got_np.astype(np.float64) - want_np.astype(np.float64)))) \
            if got_np.size else 0.0
        testcase.assertLessEqual(diff, FLOAT_TOL, f"{label}: float max|Δ|={diff} > {FLOAT_TOL}")
    else:
        testcase.assertTrue(np.array_equal(got_np, want_np), f"{label}: 整数逐元素不等")


class TestConvertParity(unittest.TestCase):
    def test_np_uint8_to_torch_float32(self):
        src = np.array([[0, 127], [255, 64]], dtype=np.uint8)
        _assert_same(self, LocalType.convert(src, torch.float32),
                     UpstreamType.convert(src, torch.float32), "np.uint8→torch.float32")

    def test_np_to_np_dtype_object(self):
        src = np.array([0, 128, 255], dtype=np.uint8)
        _assert_same(self, LocalType.convert(src, np.dtype("float32")),
                     UpstreamType.convert(src, np.dtype("float32")), "np.dtype('float32')")

    def test_torch_float32_to_np_uint8_normalize_false(self):
        src = torch.tensor([[0.0, 0.5], [1.0, 0.25]], dtype=torch.float32)
        _assert_same(self, LocalType.convert(src, np.uint8, normalize=False),
                     UpstreamType.convert(src, np.uint8, normalize=False), "torch.float32→np.uint8")

    def test_framework_name_string_keeps_dtype(self):
        src = torch.tensor([1.0, 2.0], dtype=torch.float32)
        _assert_same(self, LocalType.convert(src, "numpy"),
                     UpstreamType.convert(src, "numpy"), 'dtype="numpy" 框架名')
        src_np = np.array([1, 2], dtype=np.int32)
        _assert_same(self, LocalType.convert(src_np, "torch"),
                     UpstreamType.convert(src_np, "torch"), 'dtype="torch" 框架名')

    def test_framework_class_keeps_dtype(self):
        src = np.array([1.5, 2.5], dtype=np.float32)
        _assert_same(self, LocalType.convert(src, np.ndarray),
                     UpstreamType.convert(src, np.ndarray), "np.ndarray 框架类")
        _assert_same(self, LocalType.convert(src, torch.Tensor),
                     UpstreamType.convert(src, torch.Tensor), "torch.Tensor 框架类")

    def test_np_generic_class_dtype(self):
        src = np.array([[0, 255]], dtype=np.uint8)
        _assert_same(self, LocalType.convert(src, np.float32),
                     UpstreamType.convert(src, np.float32), "np.float32 generic 类")

    def test_device_positional_arg(self):  # image_nodes.py:4098 形态
        src = np.array([0, 128, 255], dtype=np.uint8)
        _assert_same(self, LocalType.convert(src, torch.float32, "cpu"),
                     UpstreamType.convert(src, torch.float32, "cpu"), 'device 位置参数 "cpu"')

    def test_device_keyword_torch_device_obj(self):
        src = np.array([1, 2, 3], dtype=np.int32)
        _assert_same(self, LocalType.convert(src, torch.int64, device=torch.device("cpu")),
                     UpstreamType.convert(src, torch.int64, device=torch.device("cpu")),
                     "device=torch.device('cpu')")

    def test_list_input(self):
        _assert_same(self, LocalType.convert([1, 2, 3], np.float32),
                     UpstreamType.convert([1, 2, 3], np.float32), "原生 list→np.float32")

    def test_torch_to_np_dtype_object(self):
        src = torch.tensor([1.5, -2.5], dtype=torch.float32)
        _assert_same(self, LocalType.convert(src, np.dtype("float64")),
                     UpstreamType.convert(src, np.dtype("float64")), "torch→np.dtype('float64')")

    def test_dtype_none_device_none_fast_exit(self):
        src = np.array([1, 2], dtype=np.int32)
        self.assertIs(LocalType.convert(src), src)


class TestNormalizeTrueSemantics(unittest.TestCase):
    """normalize=True：本地语义表断言；上游涉浮点对崩溃登记为已知分歧。"""

    def test_uint8_to_float32_pixel(self):
        src = np.array([0, 127, 255], dtype=np.uint8)
        got = _as_numpy(LocalType.convert(src, torch.float32, normalize=True))
        want = np.array([0.0, 127 / 255, 1.0], dtype=np.float64)
        self.assertLessEqual(float(np.max(np.abs(got.astype(np.float64) - want))), FLOAT_TOL)
        with self.assertRaises(TypeError):  # 上游已知崩溃（get_range float 返回 None）
            UpstreamType.convert(src, torch.float32, normalize=True)

    def test_int8_to_float32_pixel(self):
        src = np.array([-128, -64, 0, 127], dtype=np.int8)
        got = _as_numpy(LocalType.convert(src, torch.float32, normalize=True))
        want = np.array([-1 + (int(v) + 128) * 2 / 255 for v in src], dtype=np.float64)
        self.assertLessEqual(float(np.max(np.abs(got.astype(np.float64) - want))), FLOAT_TOL)
        with self.assertRaises(TypeError):
            UpstreamType.convert(src, torch.float32, normalize=True)

    def test_float32_to_uint8_pixel(self):
        src = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)
        got = _as_numpy(LocalType.convert(src, np.uint8, normalize=True))
        self.assertTrue(np.array_equal(got, np.array([0, 128, 255], dtype=np.uint8)),
                        f"float32→uint8 pixel: {got}")
        with self.assertRaises(TypeError):
            UpstreamType.convert(src, np.uint8, normalize=True)

    def test_uint8_to_int16_full_range_both_sides(self):
        src = np.array([0, 127, 255], dtype=np.uint8)
        local = _as_numpy(LocalType.convert(src, np.int16, normalize=True))
        upstream = _as_numpy(UpstreamType.convert(src, np.int16, normalize=True))
        self.assertTrue(np.array_equal(local, upstream), f"int↔int 双边不等 local={local} up={upstream}")
        self.assertEqual(int(local[0]), -32768)
        self.assertEqual(int(local[-1]), 32767)

    def test_normalize_sample_pure_cast_local(self):
        src = np.array([0, 255], dtype=np.uint8)
        got = _as_numpy(LocalType.convert(src, torch.float32, normalize="sample"))
        self.assertTrue(np.array_equal(got, np.array([0.0, 255.0], dtype=np.float32)))


class TestUnifyInputs(unittest.TestCase):
    def test_native_list_tuple_to_torch(self):
        out = LocalType.unify_inputs([1, 2, 3], (4, 5), dtype=torch.float32, ndim=1)
        self.assertIsInstance(out, tuple)
        self.assertIsInstance(out[0], torch.Tensor)
        self.assertIsInstance(out[1], torch.Tensor)
        self.assertTrue(torch.equal(out[0], torch.tensor([1.0, 2.0, 3.0])))
        self.assertTrue(torch.equal(out[1], torch.tensor([4.0, 5.0])))

    def test_kps_5x2_ndim1_keeps_2d(self):
        kps = np.arange(10, dtype=np.float32).reshape(5, 2)
        box = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
        out = LocalType.unify_inputs(box, kps, dtype=torch.float32, ndim=1)
        self.assertEqual(tuple(out[1].shape), (5, 2))

    def test_single_arg_returns_bare_value(self):
        out = LocalType.unify_inputs(np.array([1, 2], dtype=np.float32),
                                     dtype=torch.float32, ndim=1)
        self.assertIsInstance(out, torch.Tensor)
        self.assertFalse(isinstance(out, tuple))

    def test_device_three_forms(self):
        for device in ("cpu", torch.device("cpu"), None):
            out = LocalType.unify_inputs(np.array([1.0, 2.0], dtype=np.float32),
                                         dtype=torch.float32, ndim=1, device=device)
            self.assertEqual(str(out.device), "cpu", f"device={device!r}")


class TestSubclassSmoke(unittest.TestCase):
    def test_operations_subclasses_inherit_local_ops_type(self):
        from custom_nodes.ComfyUI_Hjh_nodes.operations.box import OpsBox
        from custom_nodes.ComfyUI_Hjh_nodes.operations.coord import OpsCoord
        from custom_nodes.ComfyUI_Hjh_nodes.operations.shape import OpsShape
        for cls in (OpsBox, OpsCoord, OpsShape):
            self.assertTrue(issubclass(cls, LocalType), f"{cls.__name__} 未继承本地 OpsType")

    def test_module_identity_via_common_utils(self):
        from custom_nodes.ComfyUI_Hjh_nodes.utils.common_utils import OpsType
        self.assertIs(OpsType, LocalType)
        self.assertEqual(OpsType.__module__, "custom_nodes.ComfyUI_Hjh_nodes.utils.ops_type")


if __name__ == "__main__":
    unittest.main()
