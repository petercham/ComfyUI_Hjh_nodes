"""MF-SIG：MakeForeground ``INPUT_TYPES`` ↔ ``run`` 签名对齐回归门。

验收口径（票面 §6）：
- 门 1 声明↔签名对齐：required ∪ optional ⊆ run 参数；required 中除
  ``debug`` 外无缺省（``debug`` 带缺省 False 与家族
  CompositionOptimization / ImageCompositionOptimization 同惯例——两者
  ``debug`` 同为 required 声明 + run 缺省）；前七个必填参数同名同序；
  ``layout_mode`` 声明已移除且不在签名；无 ``birefnet_model``。
- 门 2 ``_resolve_target_size`` 与 ``OpsShape.by_res_ratio`` 对拍相等。
- 门 3 声明 kwargs 直调 ``run`` 端到端冒烟：含 ``mask_1`` / 不含
  ``mask_1`` 两路（非零 fixture）+ 全零 mask 退化路径 + 混合批次，
  四返回值形状/类型断言，不抛异常。

运行（自 ComfyUI 根用 python_embeded，分文件运行）：
    ./python_embeded/python.exe -m pytest \\
        custom_nodes/ComfyUI_Hjh_nodes/tests/test_makeforeground_signature.py -q
"""

import importlib
import inspect
import sys
from pathlib import Path

import torch

_COMFY_ROOT = Path(__file__).resolve().parents[3]
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))

image_nodes = importlib.import_module("custom_nodes.ComfyUI_Hjh_nodes.image_nodes")
MakeForeground = image_nodes.MakeForeground

from custom_nodes.ComfyUI_Hjh_nodes.operations.shape import OpsShape  # noqa: E402


def _declared():
    types = MakeForeground.INPUT_TYPES()
    return set(types.get("required", {})), set(types.get("optional", {}))


def _params():
    return inspect.signature(MakeForeground.run).parameters


class TestSignatureAlignment:
    def test_declared_subset_of_run_params(self):
        required, optional = _declared()
        assert required | optional <= set(_params())

    def test_required_order_and_no_default_except_debug(self):
        required, _ = _declared()
        params = _params()
        names = list(params)[1:]  # 去 self
        # 前七个必填参数同名同序（声明顺序）
        assert names[:7] == [
            "image_1", "megapixels", "aspect_ratio", "orientation",
            "fit_to_edge", "width_limit", "height_limit",
        ]
        for name in required - {"debug"}:
            assert params[name].default is inspect.Parameter.empty, name
        # debug / mask_1 / edges 为带缺省的尾参
        assert params["debug"].default is False
        assert params["mask_1"].default is None
        assert params["edges"].default is None

    def test_no_dead_declarations(self):
        required, optional = _declared()
        assert "layout_mode" not in required | optional
        assert "layout_mode" not in _params()
        assert "birefnet_model" not in required | optional
        assert "birefnet_model" not in _params()


class TestResolveTargetSize:
    @staticmethod
    def _expected(megapixels, aspect_ratio, orientation, height, width):
        h, w = OpsShape.by_res_ratio(
            int(megapixels * 1e6), aspect_ratio,
            ref_shape=(height, width), orientation=orientation, unit=32)
        return w, h

    def test_matches_by_res_ratio(self):
        cases = [
            (1.0, "1:1", "auto", 32, 48),
            (1.0, "16:9", "horizontal", 32, 48),
            (0.5, "4:3", "vertical", 48, 32),
            (0.001, "1:1", "auto", 32, 32),
            (2.0, "3:2", "auto", 100, 50),
        ]
        for megapixels, ratio, orientation, h, w in cases:
            got = MakeForeground._resolve_target_size(
                torch.zeros((1, h, w, 3)), megapixels, ratio, orientation)
            assert got == self._expected(megapixels, ratio, orientation, h, w), (
                megapixels, ratio, orientation, h, w)


def _fixture_image(batch=1, value=0.5):
    return torch.full((batch, 32, 32, 3), value, dtype=torch.float32)


def _block_mask(batch=1):
    mask = torch.zeros((batch, 32, 32), dtype=torch.float32)
    mask[:, 8:24, 8:24] = 1.0
    return mask


_COMMON = dict(
    megapixels=0.001, aspect_ratio="1:1", orientation="auto",
    fit_to_edge="auto", width_limit=0.75, height_limit=0.62,
)


def _assert_returns(out, batch, target_h, target_w):
    assert len(out) == 4
    sliced, sub_mask, convex_mask, box = out
    assert sliced.ndim == 4 and sliced.shape[0] == batch and sliced.shape[-1] == 3
    assert sliced.dtype == torch.float32
    assert tuple(sub_mask.shape) == (batch, target_h, target_w)
    assert tuple(convex_mask.shape) == (batch, target_h, target_w)
    assert tuple(box.shape) == (batch, 4)


class TestRunSmoke:
    def test_with_mask_1(self):
        node = MakeForeground()
        out = node.run(image_1=_fixture_image(), mask_1=_block_mask(), **_COMMON)
        _assert_returns(out, 1, 32, 32)

    def test_without_mask_1(self):
        node = MakeForeground()
        out = node.run(image_1=_fixture_image(), **_COMMON)
        _assert_returns(out, 1, 32, 32)

    def test_all_zero_mask_degenerate(self):
        node = MakeForeground()
        out = node.run(
            image_1=torch.zeros((1, 32, 32, 3), dtype=torch.float32),
            mask_1=torch.zeros((1, 32, 32), dtype=torch.float32), **_COMMON)
        _assert_returns(out, 1, 32, 32)

    def test_mixed_batch_one_empty(self):
        node = MakeForeground()
        mask = _block_mask(batch=2)
        mask[0] = 0.0  # 首图空、次图有非零区域
        out = node.run(image_1=_fixture_image(batch=2), mask_1=mask, **_COMMON)
        _assert_returns(out, 2, 32, 32)
