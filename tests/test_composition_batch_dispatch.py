"""B5/P1-③ §5.4 分组/散回正确性（fake ``seg_func``）。

口径（票面 §5.4 + 审计判词 B1/B4(ii)）：
- fake ``seg_func`` 返回 2-元组 ``(image, mask)``：``image`` 形制
  ``(n, H, W, 3)``、``mask`` 形制 ``(n, H, W)``；mask 逐图填组内序号
  常数（非零互异），使散回错序即失败；调用登记 ``(n, H, W)``。
- ``CompositionOptimization``：同 ``(pre_h, pre_w)`` 多图恰好一次调用；
  异尺寸永不混堆；有有效 raw mask 的图不进入 seg 集合；尺寸不符图
  落入 seg 集合（警告文案保留由 QA grep 复核）。
- ``ImageCompositionOptimization``：保真 B1 死分支——首次轮次全部图像
  进入分组集合（不按 raw mask 排除），调用数 == 组数；``match_ratio > 1``
  二次轮次仍为逐图调用（调用计数区分两轮）。

测试形态（分层，非端到端 ``run()``）：
- HEAD 现状：``OptiComp.get_keypoints`` 不存在（``image_nodes.py`` 调用
  点在 HEAD 即缺失定义，预存缺陷、禁区外，不得顺手修复），端到端
  ``run()`` 在主循环第 4 步必崩。故本文件：
  (a) 以 ``unittest.mock.patch`` 截断 ``CompositionOptimization.run``
      在 ``_get_sub_mask`` 之后的首个预存缺口 ``_get_align_coord``
      （stub 返回 ``None``），并以 ``_calculate_adjusted_shape`` /
      ``_get_reference_coord`` / ``_calculate_crop_box`` / ``_post_process``
      stub 推进主循环至返回，观测预取阶段 seg_func 调用序列与散回值；
  (b) ``ImageCompositionOptimization`` 以 stub ``calc_match_data``
      控制 ``match_ratio``，以 stub ``process_subject`` 透传真实
      ``_get_sub_data``（旁路参数 ``pre_mask_prefetched`` 时跳过 seg），
      观测首次轮次组调用与二次轮次逐图调用的计数区分；
  (c) ``_get_sub_data`` / ``_get_sub_mask`` 旁路语义直测：旁路命中时
      seg_func 零调用，派生量 ``sub_box/sub_w/sub_h/sub_area`` 逐字不变。

运行（自 ComfyUI 根）::

    ./python_comfy_env/python.exe -m pytest \\
        custom_nodes/ComfyUI_Hjh_nodes/tests/test_composition_batch_dispatch.py -q
"""

import importlib
import sys
from pathlib import Path
from unittest import mock

import torch

_COMFY_ROOT = Path(__file__).resolve().parents[3]
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))

image_nodes = importlib.import_module("custom_nodes.ComfyUI_Hjh_nodes.image_nodes")
composition_mod = importlib.import_module(
    "custom_nodes.ComfyUI_Hjh_nodes.vision_algorithm.composition")
CompositionOptimization = image_nodes.CompositionOptimization
ImageCompositionOptimization = image_nodes.ImageCompositionOptimization
VisionComposition = composition_mod.VisionComposition


class _RecordingSegFunc:
    """记录型假 seg_func：按调用形状登记 (n, H, W)，返回按组内序号常数 mask。"""

    def __init__(self):
        self.calls = []  # list of (n, H, W)

    def __call__(self, seg_model, batch):
        n, h, w = batch.shape[0], batch.shape[1], batch.shape[2]
        self.calls.append((n, h, w))
        # 组内序号常数：非零且互异（0.25/0.5/0.75...），错序即失败；
        # 避开 0.0 常数使下游 mass_center 除零崩溃（真实 seg mask 不全零）。
        masks = torch.stack([
            torch.full((h, w), 0.25 + 0.25 * slot, dtype=torch.float32)
            for slot in range(n)
        ])
        return batch, masks


def _img(h, w, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand((1, h, w, 3), generator=generator, dtype=torch.float32)


def _mask(h, w, value=0.5):
    return torch.full((1, h, w), value, dtype=torch.float32)


def _run_composition(node, seg_func, *args, **kwargs):
    """以记录型 seg_func 替换 ``_birefnet_rem_bg`` 后调用 ``run``。

    主循环第 4 步起依赖 HEAD 预存缺失的 ``OptiComp.get_keypoints``，
    以 stub 截断并以最小合法返回值推进至返回（仅观测预取/分组/散回）。
    """
    with (
        mock.patch.object(image_nodes, "_birefnet_rem_bg", return_value=seg_func),
        mock.patch.object(CompositionOptimization, "_get_align_coord",
                          staticmethod(lambda *a, **k: (
                              torch.zeros((1, 2)), torch.zeros((1, 2)),
                              torch.zeros((1, 2)), torch.zeros((1, 2))))),
        mock.patch.object(CompositionOptimization, "_calculate_adjusted_shape",
                          staticmethod(lambda *a, **k: (32, 32))),
        mock.patch.object(CompositionOptimization, "_get_reference_coord",
                          staticmethod(lambda *a, **k: torch.tensor([[0.0, 0.0]]))),
        mock.patch.object(CompositionOptimization, "_calculate_crop_box",
                          staticmethod(lambda *a, **k: torch.tensor([[0.0, 0.0, 32.0, 32.0]]))),
        mock.patch.object(CompositionOptimization, "_post_process",
                          staticmethod(lambda **k: (
                              torch.zeros((1, 32, 32, 3)),
                              torch.zeros((1, 32, 32))))),
    ):
        return node.run(*args, **kwargs)


def _run_image_composition(node, seg_func, *args, match_ratio=0.5, **kwargs):
    """以记录型 seg_func 替换 ``_birefnet_rem_bg`` 后调用 ``run``。

    ``calc_match_data`` stub 固定 ``match_ratio``（>1 触发二次逐图
    ``process_subject``）；``process_subject`` stub 透传真实
    ``_get_sub_data`` 旁路参数并以预处理尺寸返回合法派生量。
    """

    def _fake_process_subject(self, pre_img, norm_mode_kps, seg_model, seg_func,
                              mask, img_shape, face_det_func, face_box_scale,
                              pre_mask=None, pre_mask_prefetched=False):
        sub_mask, sub_box, sub_w, sub_h, sub_area = self._get_sub_data(
            pre_img, seg_model, seg_func, mask, img_shape,
            pre_mask=pre_mask, pre_mask_prefetched=pre_mask_prefetched)
        pre_h, pre_w = pre_img.shape[1], pre_img.shape[2]
        return (
            sub_mask, sub_box, sub_w, sub_h, sub_area,
            torch.tensor([[pre_w / 2.0, pre_h / 2.0]]),
            torch.tensor([[0.5, 0.5]]), torch.tensor([[0.5, 0.5]]), None)

    def _fake_calc_match_data(self, *args, **kwargs):
        # 命中尺寸 (pre_h, pre_w) = (32, 32)：denorm 命中 [0,1] 框恰为
        # [0,0,32,32]，步骤 5 裁剪/粘贴尺寸自洽；match_paste_box 同尺寸。
        return (0.5, match_ratio, (32, 32),
                torch.tensor([[0.0, 0.0, 32.0, 32.0]]),
                torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
                torch.tensor([[0.0, 0.0, 32.0, 32.0]]))

    with (
        mock.patch.object(image_nodes, "_birefnet_rem_bg", return_value=seg_func),
        mock.patch.object(ImageCompositionOptimization, "process_subject",
                          _fake_process_subject),
        mock.patch.object(ImageCompositionOptimization, "calc_match_data",
                          _fake_calc_match_data),
        mock.patch.object(ImageCompositionOptimization, "pre_process",
                          VisionComposition.pre_process),
        # OpsBox.denorm 在 HEAD 缺 BASE_TYPES 定义（预存缺陷），以
        # [0,1] 框 -> [0,0,H,W] 的等价 denorm 推进至返回。
        mock.patch.object(image_nodes.OpsBox, "denorm",
                          staticmethod(lambda box, shape: torch.tensor(
                              [[0.0, 0.0, float(shape[1]), float(shape[0])]]))),
    ):
        return node.run(*args, **kwargs)


# ---------------------------------------------------------------------------
# CompositionOptimization
# ---------------------------------------------------------------------------

def test_composition_same_pre_size_groups_into_one_call_and_scatters_by_index():
    """同预处理尺寸的多图恰好一次调用，散回按组内序号对应。"""
    seg_func = _RecordingSegFunc()
    images = [_img(64, 64, seed=1), _img(64, 64, seed=2), _img(64, 64, seed=3)]
    node = CompositionOptimization()
    seen = []
    orig_get_sub_mask = CompositionOptimization._get_sub_mask

    def _spy(*args, **kwargs):
        result = orig_get_sub_mask(*args, **kwargs)
        seen.append(float(result[0, 0, 0].item()))
        return result

    with mock.patch.object(CompositionOptimization, "_get_sub_mask", staticmethod(_spy)):
        _run_composition(
            node, seg_func,
            birefnet_model="seg-model",
            image_1=images[0], megapixels=0.001, aspect_ratio="1:1",
            orientation="landscape", layout_shot_scale="auto", layout_mode="auto",
            image_2=images[1], image_3=images[2],
        )
    assert len(seg_func.calls) == 1, seg_func.calls
    n, h, w = seg_func.calls[0]
    assert n == 3, seg_func.calls
    assert seen == [0.25, 0.5, 0.75], seen


def test_composition_different_sizes_never_mixed_in_one_call():
    """异预处理尺寸图永不混入同一 seg_func 调用。

    夹具：pre_resolution=min(4 * megapixels*1e6, min_resolution, ...) 由
    min_shape 决定；三图含两张 64x64 与一张 64x32 时 min_shape=(32,32)
    -> pre_resolution=1024；``by_res_ratio(1024, ref_shape)`` 对 64x64 与
    64x32 分别产出 (32, 32) 与 (32, 63)（aspect_ratio 取源图宽高比）。
    同尺寸两图组 (n==2)、异尺寸图组 (n==1)，调用数 == 组数 2 且无混堆。
    """
    seg_func = _RecordingSegFunc()
    images = [_img(64, 64, seed=1), _img(64, 64, seed=2), _img(64, 32, seed=3)]
    node = CompositionOptimization()
    _run_composition(
        node, seg_func,
        birefnet_model="seg-model",
        image_1=images[0], megapixels=0.001, aspect_ratio="1:1",
        orientation="landscape", layout_shot_scale="auto", layout_mode="auto",
        image_2=images[1], image_3=images[2],
    )
    assert len(seg_func.calls) == 2, seg_func.calls
    assert sorted(n for n, _h, _w in seg_func.calls) == [1, 2], seg_func.calls
    shapes = {(h, w) for (_n, h, w) in seg_func.calls}
    assert len(shapes) == 2, seg_func.calls  # 两组尺寸互异，无混堆


def test_composition_valid_raw_mask_excluded_and_mismatched_mask_enters_seg():
    """有效 raw mask 不进入 seg 集合；尺寸不符图落入 seg 集合（B4(ii)）。"""
    seg_func = _RecordingSegFunc()
    img1 = _img(64, 64, seed=1)          # 尺寸不符 mask -> 进 seg
    img2 = _img(64, 64, seed=2)          # 有效 raw mask -> 不进 seg
    node = CompositionOptimization()
    _run_composition(
        node, seg_func,
        birefnet_model="seg-model",
        image_1=img1, megapixels=0.001, aspect_ratio="1:1",
        orientation="landscape", layout_shot_scale="auto", layout_mode="auto",
        mask_1=_mask(32, 32),  # 与 img1 尺寸不符
        image_2=img2,
        mask_2=_mask(64, 64),  # 与 img2 尺寸相符
    )
    # 仅 img1 进入分组：一次调用、n == 1
    assert seg_func.calls and all(n == 1 for n, _h, _w in seg_func.calls), seg_func.calls
    assert len(seg_func.calls) == 1, seg_func.calls


# ---------------------------------------------------------------------------
# ImageCompositionOptimization（B1 保真：首次轮次全部图像入分组）
# ---------------------------------------------------------------------------

def test_image_composition_first_round_all_images_grouped_regardless_of_raw_mask():
    """B1：raw-mask 优先分支为死代码，首次轮次全部图像进入分组集合。"""
    seg_func = _RecordingSegFunc()
    images = [_img(64, 64, seed=1), _img(64, 64, seed=2)]
    node = ImageCompositionOptimization()
    _run_image_composition(
        node, seg_func,
        birefnet_model="seg-model",
        image_1=images[0], megapixels=0.001, aspect_ratio="1:1",
        orientation="landscape", layout_mode="auto", layout_shot_scale=0.5,
        ultimate_strategy="auto",
        image_2=images[1],
        mask_1=_mask(64, 64),  # 尺寸相符的 raw mask：HEAD 仍调用 seg_func
        match_ratio=0.5,
    )
    # 首次轮次：全部图像入同一组（同尺寸）恰好一次调用、n == 2；
    # match_ratio <= 1 无二次轮次，调用总数 == 1。
    assert seg_func.calls == [(2, seg_func.calls[0][1], seg_func.calls[0][2])], seg_func.calls
    assert len(seg_func.calls) == 1, seg_func.calls


def test_image_composition_second_round_stays_per_image():
    """match_ratio > 1 二次轮次逐图调用，不并入首次分组（A3）。"""
    seg_func = _RecordingSegFunc()
    images = [_img(64, 64, seed=1), _img(64, 64, seed=2)]
    node = ImageCompositionOptimization()
    _run_image_composition(
        node, seg_func,
        birefnet_model="seg-model",
        image_1=images[0], megapixels=0.001, aspect_ratio="1:1",
        orientation="landscape", layout_mode="auto", layout_shot_scale=0.5,
        ultimate_strategy="auto",
        image_2=images[1],
        match_ratio=2.0,
    )
    assert seg_func.calls, "未观测到 seg_func 调用"
    # 首次轮次恰好一次组调用（n == 2）；二次轮次每图一次（n == 1）
    assert seg_func.calls[0][0] == 2, seg_func.calls
    second_round = seg_func.calls[1:]
    assert len(second_round) == 2, seg_func.calls
    assert all(n == 1 for n, _h, _w in second_round), seg_func.calls


# ---------------------------------------------------------------------------
# 旁路语义直测
# ---------------------------------------------------------------------------

def test_get_sub_data_bypass_skips_seg_and_keeps_derivations():
    """旁路命中：seg_func 零调用，sub_box/sub_w/sub_h/sub_area 逐字派生。"""
    seg_func = _RecordingSegFunc()
    vc = VisionComposition()
    pre_img = _img(32, 32, seed=1)
    pre_mask = torch.full((1, 32, 32), 0.5, dtype=torch.float32)
    sub_mask, sub_box, sub_w, sub_h, sub_area = vc._get_sub_data(
        pre_img, "seg-model", seg_func, None, (32, 32),
        pre_mask=pre_mask, pre_mask_prefetched=True)
    assert seg_func.calls == []
    assert sub_mask.shape == (1, 32, 32)
    assert (sub_w, sub_h) == (31, 31)  # nonzero_box 宽高 = xmax - xmin（全满掩码）
    assert sub_area == 0.5 * 32 * 32


def test_get_sub_data_without_bypass_calls_seg_per_image():
    """未命中旁路：逐图调用 seg_func 一次（HEAD 行为保真）。"""
    seg_func = _RecordingSegFunc()
    vc = VisionComposition()
    pre_img = _img(32, 32, seed=1)
    vc._get_sub_data(pre_img, "seg-model", seg_func, None, (32, 32))
    assert seg_func.calls == [(1, 32, 32)], seg_func.calls


def test_get_sub_mask_bypass_skips_seg_and_crop():
    """_get_sub_mask 旁路命中：不调用 seg_function、不重算 crop_center。"""
    seg_func = _RecordingSegFunc()
    pre_mask = torch.full((1, 16, 16), 0.75, dtype=torch.float32)
    result = CompositionOptimization._get_sub_mask(
        _img(32, 32, seed=1), None, 16, 16, "seg-model", seg_func,
        pre_mask=pre_mask, pre_mask_prefetched=True)
    assert seg_func.calls == []
    assert result is pre_mask
