"""P3 PasteTobox 按 (w, h) 分组批量对齐验收门。

门口径（票 `p3-per-image-loop-ticket.md` §五）：
- 门 1 功能等价（硬门，逐位）：新实现 vs 本文件内逐字复刻的旧逐帧实现
  （HEAD 07f7905 施工前 `PasteTobox.run`），final_image 与 final_mask 均须
  `torch.equal`。组合覆盖：batch=1 / 单框广播 batch>=3 / 框尺寸各异 /
  混合两组 / fg_mask 有无 / mode 两值 / 前景小于与大于框（填充与裁剪两路）/
  batch=0 空批次。上述组合全部用 3 通道输入；4 通道 / H=4 无 mask
  场景由 PASTE-ALPHA-TRUNCATION 门 1 / 门 2 覆盖（见文件下文 alpha 门段落）。
- 门 2 分组证据：monkeypatch 计数 `OpsResize.align_topleft` 调用次数——
  单框广播 batch N 时 fg 侧 1 次（有 fg_mask 时 mask 侧亦 1 次）；两组
  尺寸时各侧 2 次；全异尺寸退化为 N 次。
- 门 3 探针前置：整批 `align_topleft` vs 逐帧调用逐位对拍（fg 与 mask，
  填充与裁剪两路），dtype/shape 一致。

夹具全部确定性合成（arange 取模渐变），不用随机数。尺寸取 h/w >= 5 的
无歧义范围：`_prepare` 的形状检测依赖此范围（见门 3 注释），真实工作流
前景尺寸亦远在此之上。

运行（自 ComfyUI 根用 python_embeded，分文件运行）：
    ./python_embeded/python.exe -m pytest \\
        custom_nodes/ComfyUI_Hjh_nodes/tests/test_paste_tobox_batch_grouping.py -q
"""

import importlib
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import torch

# ---- sys.path 引导：确保 ComfyUI 根在路径上（custom_nodes.* 可导入） ----
_COMFY_ROOT = Path(__file__).resolve().parents[3]
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))

image_nodes = importlib.import_module("custom_nodes.ComfyUI_Hjh_nodes.image_nodes")
PasteTobox = image_nodes.PasteTobox
OpsResize = image_nodes.OpsResize
box_into_shape = image_nodes.box_into_shape

BG_H, BG_W = 12, 13
BOX_A = (1, 1, 9, 8)     # w=8, h=7
BOX_B = (2, 2, 7, 10)    # w=5, h=8
BOX_C = (1, 2, 11, 9)    # w=10, h=7
BOX_D = (3, 1, 8, 7)     # w=5, h=6


# ---------------- 确定性夹具 ----------------
def _pattern(batch, h, w, c, phase=0):
    """BHWC float32 取模渐变，值域 [0, 1]，每帧相位不同。"""
    count = batch * h * w * c
    arr = ((np.arange(count, dtype=np.int64) * 5 + phase) % 64).astype(np.float32) / 63.0
    return torch.from_numpy(arr.reshape(batch, h, w, c))


def _mask_pattern(batch, h, w, phase=0):
    """BH W float32 0/1 二值图案，每帧相位不同。"""
    count = batch * h * w
    arr = (((np.arange(count, dtype=np.int64) * 3 + phase) % 4) != 0).astype(np.float32)
    return torch.from_numpy(arr.reshape(batch, h, w))


def _boxes(*boxes):
    return torch.tensor([list(b) for b in boxes], dtype=torch.float32)


# ---------------- 旧逐帧实现（施工前 HEAD 原文复刻，仅作对拍基准） ----------------
def _reference_run(fg_image, bg_image, box, threshold, mode, fg_mask=None):
    # alpha 支路与生产代码同修：末维判据 + 去通道维切片，表达应有语义。
    if fg_image.ndim == 4 and fg_image.shape[-1] == 4:
        fg_mask = fg_image[..., 3]
        fg_image = fg_image[..., :3]
    if fg_image.shape[0] == 1 and bg_image.shape[0] != 1:
        fg_image = fg_image.repeat(bg_image.shape[0], 1, 1, 1)
    elif fg_image.shape[0] != 1 and bg_image.shape[0] == 1:
        bg_image = bg_image.repeat(fg_image.shape[0], 1, 1, 1)
    elif fg_image.shape[0] != bg_image.shape[0]:
        min_batch = min(fg_image.shape[0], bg_image.shape[0])
        fg_image = fg_image[:min_batch]
        bg_image = bg_image[:min_batch]

    batch_size, height, width, channale = bg_image.shape
    if box.shape[0] == 1 or box.shape[0] < batch_size:
        box = box[0][None, ...].repeat(batch_size, 1)
    elif box.shape[0] > batch_size:
        box = box[:batch_size]
    box = box_into_shape(box, bg_image.shape[1:3]).to(torch.int32)

    if fg_mask is not None:
        if fg_mask.shape[0] == 1 or fg_mask.shape[0] < batch_size:
            fg_mask = fg_mask.repeat(fg_image.shape[0], 1, 1)
        elif fg_mask.shape[0] > batch_size:
            fg_mask = fg_mask[:batch_size]

    final_image = bg_image.clone()
    final_mask = torch.zeros(final_image.shape[:3], dtype=torch.float32)
    for i in range(batch_size):
        w, h = int(box[i, 2] - box[i, 0]), int(box[i, 3] - box[i, 1])
        fg_i = OpsResize.align_topleft(fg_image[i], w, h)
        fg_im = torch.mean(fg_i, dim=-1) >= threshold
        fg_im = fg_im.to(torch.float32)
        if fg_mask is not None:
            fg_m = OpsResize.align_topleft(fg_mask[i], w, h)
            final_mask[i][box[i, 1]:box[i, 3], box[i, 0]:box[i, 2]] = fg_m
            fg_m = (fg_m * fg_im)[..., None]
        else:
            final_mask[i][box[i, 1]:box[i, 3], box[i, 0]:box[i, 2]] = fg_im
            fg_m = fg_im[..., None]
        if "2nd" in mode:
            ge = final_image[i][box[i, 1]:box[i, 3], box[i, 0]:box[i, 2]] * (1 - fg_i) + fg_i
        else:
            ge = final_image[i][box[i, 1]:box[i, 3], box[i, 0]:box[i, 2]] * (1 - fg_m) + fg_i * fg_m
        final_image[i][box[i, 1]:box[i, 3], box[i, 0]:box[i, 2]] = ge
    return final_image, final_mask


def _assert_equal_to_reference(fg, bg, box, threshold, mode, fg_mask=None):
    new_img, new_mask = PasteTobox().run(fg.clone(), bg.clone(), box.clone(),
                                         threshold, mode,
                                         None if fg_mask is None else fg_mask.clone())
    ref_img, ref_mask = _reference_run(fg.clone(), bg.clone(), box.clone(),
                                       threshold, mode,
                                       None if fg_mask is None else fg_mask.clone())
    assert new_img.shape == ref_img.shape and new_img.dtype == ref_img.dtype, \
        f"final_image shape/dtype 不一致: {new_img.shape}/{new_img.dtype} vs {ref_img.shape}/{ref_img.dtype}"
    assert new_mask.shape == ref_mask.shape and new_mask.dtype == ref_mask.dtype, \
        f"final_mask shape/dtype 不一致: {new_mask.shape}/{new_mask.dtype} vs {ref_mask.shape}/{ref_mask.dtype}"
    assert torch.equal(new_img, ref_img), "final_image 与旧逐帧实现不 torch.equal"
    assert torch.equal(new_mask, ref_mask), "final_mask 与旧逐帧实现不 torch.equal"


# ---------------- 门 3：align_topleft 整批探针 ----------------
def test_probe_align_topleft_batch_equals_per_frame():
    # 填充路：输入 5x6 -> 目标 8x7；裁剪路：输入 8x9 -> 目标 5x6。
    # 输入 h/w 取 >= 5 的无歧义范围（_prepare 按 shape[-1] / shape[1] 判形态）。
    for shape, target in [((3, 5, 6, 3), (8, 7)), ((3, 8, 9, 3), (5, 6))]:
        data = _pattern(shape[0], shape[1], shape[2], shape[3])
        batched = OpsResize.align_topleft(data, *target)
        singles = torch.stack([OpsResize.align_topleft(data[i], *target)
                               for i in range(shape[0])])
        assert batched.shape == singles.shape == torch.Size([shape[0], target[1], target[0], shape[3]])
        assert batched.dtype == singles.dtype
        assert torch.equal(batched, singles), f"fg 探针不等价 shape={shape} target={target}"
    for shape, target in [((3, 5, 6), (8, 7)), ((3, 8, 9), (5, 6))]:
        data = _mask_pattern(shape[0], shape[1], shape[2])
        batched = OpsResize.align_topleft(data, *target)
        singles = torch.stack([OpsResize.align_topleft(data[i], *target)
                               for i in range(shape[0])])
        assert batched.shape == singles.shape == torch.Size([shape[0], target[1], target[0]])
        assert batched.dtype == singles.dtype
        assert torch.equal(batched, singles), f"mask 探针不等价 shape={shape} target={target}"


# ---------------- 门 1：功能等价组合 ----------------
def test_gate1_batch1_normal_no_mask_pad():
    _assert_equal_to_reference(_pattern(1, 5, 6, 3), _pattern(1, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A), 0.004, "normal")


def test_gate1_batch1_second_exposure_with_mask_crop():
    _assert_equal_to_reference(_pattern(1, 8, 9, 3), _pattern(1, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A), 0.004, "2nd_exposure",
                               _mask_pattern(1, 8, 9))


def test_gate1_broadcast_batch3_no_mask_pad():
    _assert_equal_to_reference(_pattern(3, 5, 6, 3), _pattern(3, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A), 0.004, "normal")


def test_gate1_broadcast_batch3_with_mask_crop_second_exposure():
    _assert_equal_to_reference(_pattern(3, 8, 9, 3), _pattern(3, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A), 0.004, "2nd_exposure",
                               _mask_pattern(3, 8, 9))


def test_gate1_distinct_sizes_batch3_no_mask():
    _assert_equal_to_reference(_pattern(3, 6, 7, 3), _pattern(3, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A, BOX_B, BOX_C), 0.5, "normal")


def test_gate1_two_groups_interleaved_with_mask():
    _assert_equal_to_reference(_pattern(3, 5, 6, 3), _pattern(3, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A, BOX_B, BOX_A), 0.004, "normal",
                               _mask_pattern(3, 5, 6))


def test_gate1_distinct_sizes_batch4_second_exposure_no_mask():
    _assert_equal_to_reference(_pattern(4, 8, 9, 3), _pattern(4, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A, BOX_B, BOX_C, BOX_D), 0.004, "2nd_exposure")


def test_gate1_two_groups_batch4_with_mask():
    _assert_equal_to_reference(_pattern(4, 6, 7, 3), _pattern(4, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A, BOX_B, BOX_A, BOX_B), 0.004, "normal",
                               _mask_pattern(4, 6, 7))


def test_gate1_fg_larger_than_box_crop_batch2():
    _assert_equal_to_reference(_pattern(2, 9, 10, 3), _pattern(2, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_D, BOX_B), 0.004, "normal",
                               _mask_pattern(2, 9, 10))


def test_gate1_empty_batch():
    fg = torch.zeros(0, 6, 7, 3, dtype=torch.float32)
    bg = torch.zeros(0, BG_H, BG_W, 3, dtype=torch.float32)
    new_img, new_mask = PasteTobox().run(fg.clone(), bg.clone(), _boxes(BOX_A), 0.004, "normal")
    assert new_img.shape == (0, BG_H, BG_W, 3)
    assert new_mask.shape == (0, BG_H, BG_W)
    ref_img, ref_mask = _reference_run(fg.clone(), bg.clone(), _boxes(BOX_A), 0.004, "normal")
    assert torch.equal(new_img, ref_img) and torch.equal(new_mask, ref_mask)


# ---------------- 门 2：分组调用计数 ----------------
def _count_align_calls(fg, bg, box, threshold, mode, fg_mask=None):
    orig = OpsResize.align_topleft
    calls = []

    def counting(data, width, height, resample_method=None):
        # ndim==4 为 fg（BHWC），ndim==3 为 mask（BHW）。
        calls.append((len(data.shape), tuple(data.shape), (width, height)))
        return orig(data, width, height, resample_method)

    with mock.patch.object(OpsResize, "align_topleft", counting):
        PasteTobox().run(fg, bg, box, threshold, mode, fg_mask)
    return calls


def test_gate2_broadcast_batch4_no_mask_one_fg_call():
    calls = _count_align_calls(_pattern(4, 5, 6, 3), _pattern(4, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A), 0.004, "normal")
    assert len(calls) == 1, f"单框广播 batch=4 期望 fg 调用 1 次，实得 {calls}"
    assert calls[0][0] == 4 and calls[0][1] == (4, 5, 6, 3) and calls[0][2] == (8, 7), calls


def test_gate2_broadcast_batch4_with_mask_one_call_per_side():
    calls = _count_align_calls(_pattern(4, 5, 6, 3), _pattern(4, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A), 0.004, "normal", _mask_pattern(4, 5, 6))
    assert len(calls) == 2, f"单框广播 + mask 期望各 1 次（共 2），实得 {calls}"
    fg_calls = [c for c in calls if c[0] == 4]
    mask_calls = [c for c in calls if c[0] == 3]
    assert len(fg_calls) == 1 and fg_calls[0][1] == (4, 5, 6, 3), calls
    assert len(mask_calls) == 1 and mask_calls[0][1] == (4, 5, 6), calls


def test_gate2_two_groups_batch4_two_fg_calls():
    calls = _count_align_calls(_pattern(4, 6, 7, 3), _pattern(4, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A, BOX_B, BOX_A, BOX_B), 0.004, "normal")
    assert len(calls) == 2, f"两组尺寸期望 fg 调用 2 次，实得 {calls}"
    assert sorted(c[1] for c in calls) == [(2, 6, 7, 3), (2, 6, 7, 3)]
    assert sorted(c[2] for c in calls) == [(5, 8), (8, 7)]


def test_gate2_two_groups_with_mask_two_calls_per_side():
    calls = _count_align_calls(_pattern(4, 6, 7, 3), _pattern(4, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A, BOX_B, BOX_A, BOX_B), 0.004, "normal",
                               _mask_pattern(4, 6, 7))
    assert len(calls) == 4, f"两组 + mask 期望各侧 2 次（共 4），实得 {calls}"
    assert len([c for c in calls if c[0] == 4]) == 2
    assert len([c for c in calls if c[0] == 3]) == 2


def test_gate2_all_distinct_degenerate_equals_batch():
    calls = _count_align_calls(_pattern(3, 6, 7, 3), _pattern(3, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A, BOX_B, BOX_C), 0.004, "normal")
    assert len(calls) == 3, f"全异尺寸退化期望 N=3 次调用，实得 {calls}"
    assert all(c[1] == (1, 6, 7, 3) for c in calls), calls


def test_gate2_batch1_single_call():
    calls = _count_align_calls(_pattern(1, 5, 6, 3), _pattern(1, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A), 0.004, "normal")
    assert len(calls) == 1 and calls[0][1] == (1, 5, 6, 3), calls


# ---------------- 门 4：小尺寸歧义回退（PASTE-SMALL-SIZE-FALLBACK） ----------------
# 按侧全局预判、按组执行：fg 高（支路归一化后）∈ {1,3,4} 或显式 BHW
# mask 宽 ∈ {1,3,4} 时该侧全部组逐帧；安全侧仍按 (w, h) 分组批量。
# 等价基准仍为 _reference_run（逐帧实现）；计数按调用入参精确 shape
# 区分整批 / 单帧（逐帧 fg 入参为 (h, w, 3)、逐帧 mask 为 (h, w)，
# 与整批 shape 不可混淆），不以 ndim 猜侧。验收范围限 3 通道输入 +
# 显式 BHW mask；H=4 无 mask（3 通道与 4 通道）由 PASTE-ALPHA-TRUNCATION
# 门 1 的 torch.equal 用例覆盖（见下文 alpha 门段落）。
def _count_align_call_shapes(fg, bg, box, threshold, mode, fg_mask=None):
    """记录 align_topleft 每次调用的 (入参 shape, (width, height))。"""
    orig = OpsResize.align_topleft
    calls = []

    def counting(data, width, height, resample_method=None):
        calls.append((tuple(data.shape), (width, height)))
        return orig(data, width, height, resample_method)

    with mock.patch.object(OpsResize, "align_topleft", counting):
        PasteTobox().run(fg, bg, box, threshold, mode, fg_mask)
    return calls


def test_small_size_fg_height_no_mask_all_trigger_values():
    # fg 高 ∈ {1,3} × batch>=2，无 mask，前景小于框（填充路）。
    # H=4 无 mask 由下文 PASTE-ALPHA-TRUNCATION 门 1 的 torch.equal
    # 用例覆盖（alpha 支路修复后不再误触发）。
    for h in (1, 3):
        _assert_equal_to_reference(_pattern(2, h, 6, 3), _pattern(2, BG_H, BG_W, 3, phase=7),
                                   _boxes(BOX_A), 0.5, "normal")


# ---------------- PASTE-ALPHA-TRUNCATION：alpha 支路修复门 ----------------
# 门 1（H=4 无 mask 双场景 torch.equal 门）：相对修订后的逐帧参考实现
# _reference_run（alpha 支路已同步末维判据 + 去通道维切片），
# final_image 与 final_mask 均须 torch.equal。场景 A 为 (b, 4, w, 4)
# 真实 RGBA；场景 B 为 (b, 4, w, 3) 的 h=4 误触发回归覆盖。
# 门 2（alpha 通道提取正确性）：独立于 _reference_run 直接断言，
# 硬性前置四项——前景恰为框尺寸（对齐无填充无裁剪）、仅 mode="normal"、
# RGB 三通道取互不触及 0/1 的不同线性斜坡使每像素均值 ≥ 0.3 > threshold
# 从而 fg_im 全 1、三通道互不相同非常量且 alpha 取常量全 1 / 全 0。
def _alpha_ramp_fg(batch, h, w, alpha_value):
    """确定性 BHWC 4 通道夹具：r ∈ [0.2, 0.9] 沿列、g ∈ [0.3, 0.8]
    沿行、b ∈ [0.4, 0.7] 沿对角线，三通道斜坡互不相同非常量；
    alpha 通道为常量 alpha_value（门 2 用 1.0 / 0.0）。"""
    ii, jj = np.meshgrid(np.arange(h, dtype=np.float32),
                         np.arange(w, dtype=np.float32), indexing="ij")
    frame = np.stack([
        0.2 + 0.7 * (jj / max(w - 1, 1)),
        0.3 + 0.5 * (ii / max(h - 1, 1)),
        0.4 + 0.3 * ((ii + jj) / max(h + w - 2, 1)),
        np.full((h, w), alpha_value, dtype=np.float32),
    ], axis=-1)
    return torch.from_numpy(np.broadcast_to(frame, (batch, h, w, 4)).copy())


def test_alpha_gate1_rgba_h4_no_mask_normal():
    # 门 1 场景 A：fg_image (2, 4, 6, 4)，h=4 且真实通道数 4，batch>=2，
    # fg_mask=None，mode="normal"。
    _assert_equal_to_reference(_pattern(2, 4, 6, 4), _pattern(2, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A), 0.004, "normal")


def test_alpha_gate1_rgba_h4_no_mask_second_exposure():
    # 门 1 场景 A：同上，mode="2nd_exposure"。
    _assert_equal_to_reference(_pattern(2, 4, 6, 4), _pattern(2, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A), 0.004, "2nd_exposure")


def test_alpha_gate1_rgb_h4_no_mask_pad():
    # 门 1 场景 B 填充路：fg_image (2, 4, 6, 3)，h=4、通道数 3，
    # 前景小于框（w=8, h=7），fg_mask=None。
    _assert_equal_to_reference(_pattern(2, 4, 6, 3), _pattern(2, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A), 0.004, "normal")


def test_alpha_gate1_rgb_h4_no_mask_crop():
    # 门 1 场景 B 裁剪路：fg_image (2, 4, 10, 3)，前景大于框
    # （w=8, h=2），双维裁剪，fg_mask=None。
    _assert_equal_to_reference(_pattern(2, 4, 10, 3), _pattern(2, BG_H, BG_W, 3, phase=7),
                               _boxes((1, 1, 9, 3)), 0.004, "2nd_exposure")


def test_alpha_gate2_extract_all_ones_normal():
    # 门 2 alpha 全 1：前景恰为框尺寸 (2, 4, 6, 4) 配 box (1, 1, 7, 5)
    # （w=6, h=4），对齐后前景即原始 fg_image 本身，仅 normal。
    fg = _alpha_ramp_fg(2, 4, 6, 1.0)
    bg = _pattern(2, BG_H, BG_W, 3, phase=7)
    out_img, out_mask = PasteTobox().run(fg.clone(), bg.clone(),
                                         _boxes((1, 1, 7, 5)), 0.004, "normal")
    assert torch.all(out_mask[:, 1:5, 1:7] == 1.0), \
        "alpha 全 1 时断言区域内 final_mask 应全 1"
    assert torch.equal(out_img[:, 1:5, 1:7], fg[..., :3]), \
        "alpha 全 1 时断言区域内输出应逐位等于对齐后前景"


def test_alpha_gate2_extract_all_zeros_normal():
    # 门 2 alpha 全 0：几何与 mode 前置同上，仅 alpha 常量改为全 0。
    fg = _alpha_ramp_fg(2, 4, 6, 0.0)
    bg = _pattern(2, BG_H, BG_W, 3, phase=7)
    out_img, out_mask = PasteTobox().run(fg.clone(), bg.clone(),
                                         _boxes((1, 1, 7, 5)), 0.004, "normal")
    assert torch.all(out_mask[:, 1:5, 1:7] == 0.0), \
        "alpha 全 0 时断言区域内 final_mask 应全 0"
    assert torch.equal(out_img[:, 1:5, 1:7], bg[:, 1:5, 1:7]), \
        "alpha 全 0 时断言区域内输出应与 bg 逐位相等"


def test_small_size_fg_height_no_mask_crop_both_dims():
    # fg 高 3、宽 10 > 框宽 8、高 > 框高 2：双维裁剪路。
    _assert_equal_to_reference(_pattern(2, 3, 10, 3), _pattern(2, BG_H, BG_W, 3, phase=7),
                               _boxes((1, 1, 9, 3)), 0.004, "2nd_exposure")


def test_small_size_fg_height_with_explicit_mask():
    # 显式 BHW mask 宽 6 安全，只 fg 侧歧义；归一化高取 {1, 3}。
    for h in (1, 3):
        _assert_equal_to_reference(_pattern(3, h, 6, 3), _pattern(3, BG_H, BG_W, 3, phase=7),
                                   _boxes(BOX_A), 0.004, "normal",
                                   _mask_pattern(3, 5, 6))
    # 第二 mode：fg 高 3 + 显式 mask。
    _assert_equal_to_reference(_pattern(2, 3, 6, 3), _pattern(2, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A), 0.004, "2nd_exposure",
                               _mask_pattern(2, 5, 6))


def test_small_size_mask_width_fg_safe_all_trigger_values():
    # mask 宽 ∈ {1,3,4} × fg 高 6 安全，两组交错框。
    for w in (1, 3, 4):
        _assert_equal_to_reference(_pattern(3, 6, 7, 3), _pattern(3, BG_H, BG_W, 3, phase=7),
                                   _boxes(BOX_A, BOX_B, BOX_A), 0.004, "normal",
                                   _mask_pattern(3, 5, w))


def test_small_size_mask_width_crop_second_exposure():
    # mask 宽 4、高 8 > 框高 7：裁剪路；第二 mode。
    _assert_equal_to_reference(_pattern(2, 6, 7, 3), _pattern(2, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A), 0.004, "2nd_exposure",
                               _mask_pattern(2, 8, 4))


def test_small_size_dual_group_fg_ambiguous_only_equivalence():
    # 双 (w, h) 组 + 单侧（fg 高 3）歧义，mask 宽 6 安全。
    _assert_equal_to_reference(_pattern(4, 3, 6, 3), _pattern(4, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A, BOX_B, BOX_A, BOX_B), 0.004, "normal",
                               _mask_pattern(4, 5, 6))


def test_small_size_dual_group_mask_ambiguous_only_equivalence():
    # 双组 + 单侧（mask 宽 3）歧义，fg 高 6 安全。
    _assert_equal_to_reference(_pattern(4, 6, 7, 3), _pattern(4, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A, BOX_B, BOX_A, BOX_B), 0.004, "normal",
                               _mask_pattern(4, 5, 3))


def test_small_size_dual_group_both_sides_ambiguous_equivalence():
    # 双组 + 两侧皆歧义（fg 高 3、mask 宽 3），mode 第二值。
    _assert_equal_to_reference(_pattern(4, 3, 6, 3), _pattern(4, BG_H, BG_W, 3, phase=7),
                               _boxes(BOX_A, BOX_B, BOX_A, BOX_B), 0.004, "2nd_exposure",
                               _mask_pattern(4, 5, 3))


def test_small_size_count_fg_ambiguous_broadcast_no_mask():
    # 单框广播 batch=4、fg 高 3：fg 逐帧 4 次（非 1 次整批）。
    calls = _count_align_call_shapes(_pattern(4, 3, 6, 3), _pattern(4, BG_H, BG_W, 3, phase=7),
                                     _boxes(BOX_A), 0.004, "normal")
    assert len(calls) == 4, f"fg 高 3 期望逐帧 4 次，实得 {calls}"
    assert all(shape == (3, 6, 3) and target == (8, 7) for shape, target in calls), calls


def test_small_size_count_mask_ambiguous_broadcast_fg_batched():
    # 单框广播 batch=4、mask 宽 1：mask 逐帧 4 次，fg 仍整批 1 次。
    calls = _count_align_call_shapes(_pattern(4, 6, 7, 3), _pattern(4, BG_H, BG_W, 3, phase=7),
                                     _boxes(BOX_A), 0.004, "normal", _mask_pattern(4, 5, 1))
    assert sorted(shape for shape, _ in calls) == [(4, 6, 7, 3)] + [(5, 1)] * 4, calls
    assert sum(1 for shape, _ in calls if shape == (4, 6, 7, 3)) == 1, calls


def test_small_size_count_dual_group_fg_ambiguous_mask_batched():
    # 双组 + fg 高 3 歧义：fg 两组全部逐帧（共 batch=4 次），mask 按组批量 2 次。
    calls = _count_align_call_shapes(_pattern(4, 3, 6, 3), _pattern(4, BG_H, BG_W, 3, phase=7),
                                     _boxes(BOX_A, BOX_B, BOX_A, BOX_B), 0.004, "normal",
                                     _mask_pattern(4, 5, 6))
    assert sorted(shape for shape, _ in calls) == [(2, 5, 6)] * 2 + [(3, 6, 3)] * 4, calls
    assert sorted(target for shape, target in calls if shape == (3, 6, 3)) == \
        [(5, 8), (5, 8), (8, 7), (8, 7)], calls


def test_small_size_count_dual_group_mask_ambiguous_fg_batched():
    # 双组 + mask 宽 3 歧义：mask 两组全部逐帧（共 4 次），fg 按组批量 2 次。
    calls = _count_align_call_shapes(_pattern(4, 6, 7, 3), _pattern(4, BG_H, BG_W, 3, phase=7),
                                     _boxes(BOX_A, BOX_B, BOX_A, BOX_B), 0.004, "normal",
                                     _mask_pattern(4, 5, 3))
    assert sorted(shape for shape, _ in calls) == [(2, 6, 7, 3)] * 2 + [(5, 3)] * 4, calls
    assert sorted(target for shape, target in calls if shape == (5, 3)) == \
        [(5, 8), (5, 8), (8, 7), (8, 7)], calls


def test_small_size_count_dual_group_all_safe_batched_per_side():
    # 对照：双组全安全时各侧均按组批量（各 2 次，无逐帧化）。
    calls = _count_align_call_shapes(_pattern(4, 6, 7, 3), _pattern(4, BG_H, BG_W, 3, phase=7),
                                     _boxes(BOX_A, BOX_B, BOX_A, BOX_B), 0.004, "normal",
                                     _mask_pattern(4, 5, 6))
    assert sorted(shape for shape, _ in calls) == [(2, 5, 6)] * 2 + [(2, 6, 7, 3)] * 2, calls
