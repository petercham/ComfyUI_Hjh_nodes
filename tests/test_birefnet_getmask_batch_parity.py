"""B5/P1-③ §5.1 随机权重结构对拍 + §3.3(a) 位级测试（不依赖 checkpoint）。

口径（票面 §5.1 + 审计判词 B4(i)）：
- 逐图参考实现内联复刻 HEAD ``get_mask`` 旧循环：逐图
  ``unsqueeze(0).to(device, dtype)`` 前向 -> ``torch.cat`` ->
  ``common_upscale`` -> ``filter_mask``；**禁调用被测新 ``get_mask``
  逐图化**（否则对拍空转）。
- batch-2 / batch-3：形状一致 + ``max abs diff <= 1e-5``；后处理保真
  各一例（``mask_threshold > 0``、``upscale_method`` 非默认 bicubic）。
- batch-1：同模型实例、``eval()``、同输入张量对象，``max abs diff == 0.0``。
- §3.3(a)：随机权重模型固定种子输入，断言
  ``RembgByBiRefNet().rem_bg((model, "v1"), images)[1]`` 与
  ``GetMaskByBiRefNet().get_mask((model, "v1"), images)`` 的 mask
  ``max abs diff == 0.0``（默认 ``mask_threshold=0.000``）。
  本票**不切换** mask-only（审计 A4 未预授权切换）；本测试仅坐实
  (a) 构造性前提，切换须另行预审。

仅在 ComfyUI 根运行::

    ./python_comfy_env/python.exe -m pytest \\
        custom_nodes/ComfyUI_Hjh_nodes/tests/test_birefnet_getmask_batch_parity.py -q
"""

import importlib
import sys
from pathlib import Path

import torch

_COMFY_ROOT = Path(__file__).resolve().parents[3]
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))

import comfy.utils  # noqa: E402

nodes = importlib.import_module(
    "custom_nodes.ComfyUI_Hjh_nodes.predict.birefnet.nodes")
birefnet_models = importlib.import_module(
    "custom_nodes.ComfyUI_Hjh_nodes.predict.birefnet.models.birefnet")
from custom_nodes.ComfyUI_Hjh_nodes.predict.birefnet.nodes import (  # noqa: E402
    GetMaskByBiRefNet,
    ImagePreprocessor,
    RembgByBiRefNet,
)
from custom_nodes.ComfyUI_Hjh_nodes.predict.birefnet.util import filter_mask  # noqa: E402

VERSION = "v1"
TOL = 1e-5


def _make_model(seed=20261228):
    torch.manual_seed(seed)
    model = birefnet_models.BiRefNet(bb_pretrained=False, bb_index=6)
    model.eval()
    return model


def _make_images(batch, seed=7):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand((batch, 64, 64, 3), generator=generator, dtype=torch.float32)


def _reference_get_mask_per_image(model, images, width=1024, height=1024,
                                 upscale_method="bilinear", mask_threshold=0.000):
    """HEAD 旧循环内联复刻：逐图前向 -> cat -> common_upscale -> filter_mask。

    只复用 ``ImagePreprocessor`` / ``comfy.utils.common_upscale`` /
    ``filter_mask`` 三个被测未改动组件；前向循环为本文件独立复刻，
    不调用 ``GetMaskByBiRefNet.get_mask``（B4(i)）。
    """
    model_param = next(model.parameters())
    model_device_type = model_param.device.type
    model_dtype = model_param.dtype
    b, h, w, c = images.shape
    image_bchw = images.permute(0, 3, 1, 2)
    image_preproc = ImagePreprocessor(resolution=(height, width), upscale_method=upscale_method)
    im_tensor = image_preproc.proc(image_bchw)
    del image_preproc

    _mask_bchw = []
    for each_image in im_tensor:
        with torch.no_grad():
            each_mask = model(each_image.unsqueeze(0).to(model_device_type, dtype=model_dtype))[-1].sigmoid().cpu().float()
        _mask_bchw.append(each_mask)
        del each_mask
    mask_bchw = torch.cat(_mask_bchw, dim=0)
    del _mask_bchw
    mask = comfy.utils.common_upscale(mask_bchw, w, h, upscale_method, "disabled")
    if mask_threshold > 0:
        mask = filter_mask(mask, threshold=mask_threshold)
    return mask.squeeze(1),


def _max_abs_diff(a, b):
    return float((a - b).abs().max())


def test_batch2_parity_within_1e5():
    model = _make_model()
    images = _make_images(2)
    got, = GetMaskByBiRefNet().get_mask((model, VERSION), images, width=64, height=64)
    ref, = _reference_get_mask_per_image(model, images, width=64, height=64)
    assert tuple(got.shape) == (2, 64, 64), got.shape
    diff = _max_abs_diff(got, ref)
    print(f"[batch-2] max abs diff = {diff:.3e}")
    assert diff <= TOL


def test_batch3_parity_within_1e5():
    model = _make_model()
    images = _make_images(3)
    got, = GetMaskByBiRefNet().get_mask((model, VERSION), images, width=64, height=64)
    ref, = _reference_get_mask_per_image(model, images, width=64, height=64)
    assert tuple(got.shape) == (3, 64, 64), got.shape
    diff = _max_abs_diff(got, ref)
    print(f"[batch-3] max abs diff = {diff:.3e}")
    assert diff <= TOL


def test_batch1_bitwise_zero_same_instance_same_tensor():
    model = _make_model()
    images = _make_images(1)
    got, = GetMaskByBiRefNet().get_mask((model, VERSION), images, width=64, height=64)
    ref, = _reference_get_mask_per_image(model, images, width=64, height=64)
    diff = _max_abs_diff(got, ref)
    print(f"[batch-1] max abs diff = {diff:.3e}")
    assert diff == 0.0


def test_postprocess_mask_threshold_branch_parity():
    model = _make_model()
    images = _make_images(2)
    got, = GetMaskByBiRefNet().get_mask(
        (model, VERSION), images, width=64, height=64, mask_threshold=0.5)
    ref, = _reference_get_mask_per_image(
        model, images, width=64, height=64, mask_threshold=0.5)
    diff = _max_abs_diff(got, ref)
    print(f"[mask_threshold=0.5] max abs diff = {diff:.3e}")
    assert diff <= TOL


def test_postprocess_upscale_method_branch_parity():
    model = _make_model()
    images = _make_images(2)
    got, = GetMaskByBiRefNet().get_mask(
        (model, VERSION), images, width=64, height=64, upscale_method="bicubic")
    ref, = _reference_get_mask_per_image(
        model, images, width=64, height=64, upscale_method="bicubic")
    diff = _max_abs_diff(got, ref)
    print(f"[upscale_method=bicubic] max abs diff = {diff:.3e}")
    assert diff <= TOL


def test_rem_bg_mask_bitwise_vs_get_mask_default_threshold():
    """§3.3(a) 构造性位级测试：rem_bg 第二返回值与 get_mask 逐值相等。

    仅坐实 (a) 前提；本票不切换 mask-only（审计 A4 未预授权）。
    """
    model = _make_model()
    images = _make_images(2)
    _, rem_bg_mask = RembgByBiRefNet().rem_bg((model, VERSION), images)
    get_mask_out, = GetMaskByBiRefNet().get_mask((model, VERSION), images)
    assert tuple(rem_bg_mask.shape) == tuple(get_mask_out.shape)
    diff = _max_abs_diff(rem_bg_mask, get_mask_out)
    print(f"[rem_bg vs get_mask] max abs diff = {diff:.3e}")
    assert diff == 0.0
