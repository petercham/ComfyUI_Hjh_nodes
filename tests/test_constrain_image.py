"""P1-① ConstrainImage 改走 OpsResize 分组整批插值验收门。

门口径（票面 §五 + 审计判词 C1–C7，冲突处以判词为准）：
- 门 1 尺寸表全等：期望由本文件独立复算的旧公式给出（非调用新实现）。
- 门 2a 分组 vs 逐图 just_resize('lanczos')：max|Δ| == 0.0 硬门。
- 门 2b vs PIL 旧路径：仅信息性监测（记录实测值，不设 1/255 硬门，
  不得宣称像素等价；判词 C1：插值核差异使 1/255 对 PIL 对拍不可达）。
- 门 3 float 直算无 uint8 量化：亚量化相邻常量 0.5/255 与 1.5/255
  输出不等；bicubic 参照钉死为逐图 OpsResize.just_resize(...,'bicubic')。
- 门 4 输出形态：(list,)、每项 [1,H,W,C] float32、空 batch ([],)、顺序。
- 门 5 通道双向：3 通道保持 3、4 通道保持 4（不截断、不补齐）；
  crop 最终尺寸逐字复算；PIL crop 对拍仅监测。
- 门 6 分组调用次数：monkeypatch image_nodes 命名空间内
  OpsResize.just_resize，次数 == 不同 (w,h) 组数，单图 == 1。
- 门 1 夹具显式排除产出 0 尺寸的参数组合（C6）：max/min 全 0 时旧公式
  在 resize 前先抛 ZeroDivisionError，新实现不加守卫；本表全部组合
  经独立复算确认产出尺寸 > 0。

运行（自 ComfyUI 根用 python_embeded，分文件运行）：
    ./python_embeded/python.exe -m pytest \\
        custom_nodes/ComfyUI_Hjh_nodes/tests/test_constrain_image.py -q
"""

import importlib
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

# ---- sys.path 引导：确保 ComfyUI 根在路径上（custom_nodes.* 可导入） ----
_COMFY_ROOT = Path(__file__).resolve().parents[3]
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))

# 包导入取 image_nodes（惯例见 test_image_nodes_hygiene.py:30-33），
# 禁照搬 test_ops_resize_parity.py 的上游 opvision 硬依赖 import（C7）。
image_nodes = importlib.import_module("custom_nodes.ComfyUI_Hjh_nodes.image_nodes")
ConstrainImage = image_nodes.ConstrainImage
OpsResize = image_nodes.OpsResize


# ---------------- 独立期望复算（旧公式，非调用新实现） ----------------
def _expected_size(current_width, current_height, max_width, max_height,
                   min_width, min_height, crop):
    """逐字复算票面 §二尺寸链 + crop 整数数学，返回最终 (W, H)。"""
    ratio = current_width / current_height
    constrained_width = max(min(current_width, min_width), max_width)
    constrained_height = max(min(current_height, min_height), max_height)
    if constrained_width / constrained_height > ratio:
        constrained_width = max(int(constrained_height * ratio), min_width)
        if crop:
            constrained_height = int(current_height / (current_width / constrained_width))
    else:
        constrained_height = max(int(constrained_width / ratio), min_height)
        if crop:
            constrained_width = int(current_width / (current_height / constrained_height))
    if crop and (constrained_width > max_width or constrained_height > max_height):
        left = max((constrained_width - max_width) // 2, 0)
        top = max((constrained_height - max_height) // 2, 0)
        right = min(constrained_width, max_width) + left
        bottom = min(constrained_height, max_height) + top
        return right - left, bottom - top
    return constrained_width, constrained_height


# ---------------- 确定性夹具 ----------------
def _gradient(w, h, c, phase=0):
    """HWC float32 线性渐变，值域 [0, 1]，phase 区分同尺寸不同图。"""
    yy, xx = np.mgrid[0:h, 0:w]
    arr = np.empty((h, w, c), dtype=np.float32)
    for ch in range(c):
        arr[:, :, ch] = ((xx * 3 + yy * 5 + ch * 7 + phase) % 64) / 63.0
    return torch.from_numpy(arr)[None,]


def _const(w, h, c, value):
    return torch.full((1, h, w, c), value, dtype=torch.float32)


def _call(images, max_width=1024, max_height=1024, min_width=0, min_height=0,
          crop_if_required="no"):
    return ConstrainImage().constrain_image(
        images, max_width, max_height, min_width, min_height, crop_if_required)


def _pil_old_resize(image, w, h):
    """旧 PIL 路径监测参照：uint8 量化 -> PIL LANCZOS -> /255。"""
    arr = np.clip(255. * image[0].cpu().numpy(), 0, 255).astype(np.uint8)
    pil = Image.fromarray(arr).convert("RGB").resize((w, h), Image.LANCZOS)
    return torch.from_numpy(np.array(pil).astype(np.float32) / 255.0)[None,]


# 门 1 夹具：(label, w, h, max_w, max_h, min_w, min_h, crop)
# 全部经 _expected_size 复算确认产出尺寸 > 0（C6 排除 0 尺寸组合）。
SIZE_CASES = [
    ("横图-默认", 64, 32, 1024, 1024, 0, 0, "no"),
    ("横图-默认-crop", 64, 32, 1024, 1024, 0, 0, "yes"),
    ("竖图-默认", 32, 64, 1024, 1024, 0, 0, "no"),
    ("竖图-默认-crop", 32, 64, 1024, 1024, 0, 0, "yes"),
    ("方图-默认", 48, 48, 1024, 1024, 0, 0, "no"),
    ("min>0", 64, 32, 100, 80, 16, 12, "no"),
    ("min>0-crop", 64, 32, 100, 80, 16, 12, "yes"),
    ("需放大", 16, 16, 64, 64, 0, 0, "no"),
    ("需缩小", 200, 100, 50, 40, 0, 0, "no"),
    ("需缩小-crop", 200, 100, 50, 40, 0, 0, "yes"),
    ("min-max内", 40, 30, 100, 80, 16, 12, "no"),
    ("crop触发", 200, 100, 50, 40, 0, 60, "yes"),
    ("crop触发-no", 200, 100, 50, 40, 0, 60, "no"),
    ("竖图-min>0", 32, 64, 100, 80, 16, 12, "no"),
    ("竖图-min>0-crop", 32, 64, 100, 80, 16, 12, "yes"),
]


def test_gate1_size_table_exact():
    for label, w, h, max_w, max_h, min_w, min_h, crop in SIZE_CASES:
        exp_w, exp_h = _expected_size(w, h, max_w, max_h, min_w, min_h, crop == "yes")
        assert exp_w > 0 and exp_h > 0, f"{label}: 夹具产出 0 尺寸，违反 C6 排除声明"
        (out,) = _call([_gradient(w, h, 3)], max_w, max_h, min_w, min_h, crop)
        assert len(out) == 1
        assert tuple(out[0].shape) == (1, exp_h, exp_w, 3), (
            f"{label}: 期望 (1,{exp_h},{exp_w},3)，实得 {tuple(out[0].shape)}")
        assert out[0].dtype == torch.float32
        assert float(out[0].min()) >= -1e-6 and float(out[0].max()) <= 1.0 + 1e-6


def test_gate1_batch_mixed_sizes_same_params():
    imgs = [_gradient(64, 32, 3, phase=0), _gradient(32, 64, 3, phase=9),
            _gradient(48, 48, 3, phase=17)]
    (out,) = _call(imgs)  # 默认参数
    assert len(out) == 3
    for img, got in zip(imgs, out):
        exp_w, exp_h = _expected_size(img.shape[2], img.shape[1], 1024, 1024, 0, 0, False)
        assert tuple(got.shape) == (1, exp_h, exp_w, 3)


def test_gate2a_grouped_matches_per_image_just_resize_exactly():
    # 同尺寸两图 -> 同一 (w,h) 组；分组输出须与逐图 just_resize('lanczos') 逐元素相等。
    a, b = _gradient(12, 8, 3, phase=0), _gradient(12, 8, 3, phase=23)
    exp_w, exp_h = _expected_size(12, 8, 16, 11, 0, 0, False)
    (out,) = _call([a, b], 16, 11, 0, 0, "no")
    assert len(out) == 2
    for got, src in zip(out, (a, b)):
        ref = OpsResize.just_resize(src, exp_w, exp_h, "lanczos")
        assert tuple(got.shape) == tuple(ref.shape)
        assert float((got - ref).abs().max()) == 0.0


def test_gate2b_pil_old_path_monitoring_only():
    # 信息性监测（C1）：记录实测 max|Δ|，不设 1/255 硬门，不宣称像素等价。
    a = _gradient(12, 8, 3, phase=5)
    exp_w, exp_h = _expected_size(12, 8, 16, 11, 0, 0, False)
    (out,) = _call([a], 16, 11, 0, 0, "no")
    delta = float((out[0] - _pil_old_resize(a, exp_w, exp_h)).abs().max())
    print(f"gate2b max|delta| vs PIL old path = {delta:.6f} (monitoring only, C1)")
    assert 0.0 <= delta < 1.0


def test_gate3_subquantization_preserved():
    # 亚量化相邻常量 0.5/255 与 1.5/255：uint8 量化会塌缩为 0 与 1/255，
    # float 直算须保持两者输出不等；bicubic 参照钉死为逐图 just_resize('bicubic')。
    a = _const(9, 5, 3, 0.5 / 255.0)  # H/W 均不在通道集合 {1,3,4} 内，格式无歧义
    b = _const(9, 5, 3, 1.5 / 255.0)
    exp_w, exp_h = _expected_size(9, 5, 18, 11, 0, 0, False)  # (18, 10)
    (out,) = _call([a, b], 18, 11, 0, 0, "no")
    assert tuple(out[0].shape) == (1, exp_h, exp_w, 3) and tuple(out[1].shape) == (1, exp_h, exp_w, 3)
    assert abs(float(out[0].mean()) - 0.5 / 255.0) < 1e-6
    assert abs(float(out[1].mean()) - 1.5 / 255.0) < 1e-6
    assert abs(float(out[1].mean()) - float(out[0].mean())) > 0.5 / 255.0
    ref = OpsResize.just_resize(a[0], exp_w, exp_h, "bicubic")[None,]
    assert float((out[0] - ref).abs().max()) < 1.0 / 255.0
    assert out[0].dtype == torch.float32
    assert float(out[0].min()) >= -1e-6 and float(out[0].max()) <= 1.0 + 1e-6


def test_gate4_output_form_and_order():
    imgs = [_const(8, 8, 3, 0.1), _const(8, 16, 3, 0.5), _const(16, 8, 3, 0.9)]
    result = _call(imgs, 32, 32, 0, 0, "no")
    assert isinstance(result, tuple) and len(result) == 1
    out = result[0]
    assert isinstance(out, list) and len(out) == 3
    for img, got, value in zip(imgs, out, (0.1, 0.5, 0.9)):
        exp_w, exp_h = _expected_size(img.shape[2], img.shape[1], 32, 32, 0, 0, False)
        assert tuple(got.shape) == (1, exp_h, exp_w, 3)
        assert got.dtype == torch.float32
        assert abs(float(got.mean()) - value) < 1e-6  # 顺序：均值与输入一一对应


def test_gate4_empty_batch():
    assert _call([]) == ([],)


def test_gate5_channel_preservation_bidirectional():
    # 3 通道保持 3（防通道归一化副作用），4 通道保持 4（不截断、不补齐）。
    exp_w, exp_h = _expected_size(12, 8, 16, 11, 0, 0, False)
    (out3,) = _call([_gradient(12, 8, 3)], 16, 11, 0, 0, "no")
    assert tuple(out3[0].shape) == (1, exp_h, exp_w, 3)
    (out4,) = _call([_gradient(12, 8, 4)], 16, 11, 0, 0, "no")
    assert tuple(out4[0].shape) == (1, exp_h, exp_w, 4)


def test_gate5_crop_final_size_and_pil_monitoring():
    # crop 触发夹具：200x100, max 50/40, min 0/60, crop=yes
    # 独立复算：中间 120x60，crop 框 (35,10,85,50) -> 最终 (50,40)。
    exp_w, exp_h = _expected_size(200, 100, 50, 40, 0, 60, True)
    assert (exp_w, exp_h) == (50, 40)
    img = _gradient(200, 100, 3)
    (out,) = _call([img], 50, 40, 0, 60, "yes")
    assert tuple(out[0].shape) == (1, exp_h, exp_w, 3)
    # crop=no 时无裁剪：最终尺寸为中间尺寸 (50,60)。
    exp_w_nc, exp_h_nc = _expected_size(200, 100, 50, 40, 0, 60, False)
    assert (exp_w_nc, exp_h_nc) == (50, 60)
    (out_nc,) = _call([img], 50, 40, 0, 60, "no")
    assert tuple(out_nc[0].shape) == (1, exp_h_nc, exp_w_nc, 3)
    # PIL crop 对拍仅监测（C1）：中间 120x60 LANCZOS 后 crop (35,10,85,50)。
    arr = np.clip(255. * img[0].cpu().numpy(), 0, 255).astype(np.uint8)
    pil = Image.fromarray(arr).convert("RGB").resize((120, 60), Image.LANCZOS)
    ref = torch.from_numpy(
        np.array(pil.crop((35, 10, 85, 50))).astype(np.float32) / 255.0)[None,]
    delta = float((out[0] - ref).abs().max())
    print(f"gate5 crop max|delta| vs PIL old path = {delta:.6f} (monitoring only, C1)")
    assert 0.0 <= delta < 1.0


def test_gate6_grouping_call_count():
    # monkeypatch image_nodes 命名空间内 OpsResize.just_resize（C7 钉死点）。
    orig = OpsResize.just_resize
    calls = []

    def counting(source, *args, **kwargs):
        calls.append((tuple(source.shape), args, kwargs))
        return orig(source, *args, **kwargs)

    # 8x12 与 12x8 -> max 16/11 下分别为 16x10 与 7x11：两组，8x12 出现两次。
    imgs = [_gradient(12, 8, 3, phase=0), _gradient(12, 8, 3, phase=11),
            _gradient(8, 12, 3, phase=3)]
    with mock.patch.object(OpsResize, "just_resize", counting):
        _call(imgs, 16, 11, 0, 0, "no")
        assert len(calls) == 2, f"期望 2 组调用，实得 {len(calls)}: {calls}"
        assert sorted(c[0] for c in calls) == [(1, 12, 8, 3), (2, 8, 12, 3)]
        calls.clear()
        _call([imgs[0]], 16, 11, 0, 0, "no")
        assert len(calls) == 1, f"单图 batch 期望 1 次调用，实得 {len(calls)}"
