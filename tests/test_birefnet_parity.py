"""BR-4 对拍：吸收版 ``predict.birefnet`` 与上游 oracle 的 mask 输出位级一致。

判据（判定件 §6）：同一 safetensors 权重、同一固定输入张量、同设备同 dtype
下，吸收版 ``predict.birefnet.nodes.RembgByBiRefNet.rem_bg`` 与上游
``custom_nodes.ComfyUI_BiRefNet_ll.birefnetNode.RembgByBiRefNet.rem_bg``
的 mask 输出 ``max abs diff == 0.0``；两模型设备或 dtype 不一致时放宽至
``<= 1e-6``。测试不触发任何下载：无上游包、无权重、依赖缺失时以 skip
结束（oracle 不可用 ≠ 失败），skip 原因写明。

从 ComfyUI 根用 python_embeded 运行::

    ./python_embeded/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_birefnet_parity -v
"""

import importlib.util
import unittest
from pathlib import Path

BIREFNET_KEYS = (
    "AutoDownloadBiRefNetModel",
    "LoadRembgByBiRefNetModel",
    "GetMaskByBiRefNet",
    "BlurFusionForegroundEstimation",
    "RembgByBiRefNetAdvanced",
    "RembgByBiRefNet",
)

UPSTREAM_MODULE = "custom_nodes.ComfyUI_BiRefNet_ll"
UPSTREAM_NODES = "custom_nodes.ComfyUI_BiRefNet_ll.birefnetNode"


def _load_both_sides(test_case):
    """导入本仓与上游两边的 nodes 模块；任一不可用即 skip 并写明原因。"""
    if importlib.util.find_spec(UPSTREAM_MODULE) is None:
        test_case.skipTest(
            f"上游包 {UPSTREAM_MODULE} 未安装，oracle 不可用，跳过对拍")
    try:
        from custom_nodes.ComfyUI_Hjh_nodes.predict.birefnet import nodes as local_nodes
    except ImportError as exc:
        test_case.skipTest(f"本仓 predict.birefnet 依赖缺失，跳过对拍: {exc}")
    try:
        # 上游 __init__ 会做 folder_paths "birefnet" 注册并导入 birefnetNode；
        # 导入顺序无关（本仓 nodes 同样幂等注册同一键）。
        import custom_nodes.ComfyUI_BiRefNet_ll  # noqa: F401
        from custom_nodes.ComfyUI_BiRefNet_ll import birefnetNode as upstream_nodes
    except ImportError as exc:
        test_case.skipTest(f"上游 oracle 导入失败，跳过对拍: {exc}")
    return local_nodes, upstream_nodes


def _find_local_weights():
    """在已注册的 birefnet 目录下找本地 safetensors 权重；绝不下载。"""
    import folder_paths

    candidates = []
    for folder in folder_paths.get_folder_paths("birefnet"):
        candidates.extend(sorted(Path(folder).glob("*.safetensors")))
    return candidates


class TestBiRefNetParity(unittest.TestCase):
    def test_mapping_keys_match_upstream(self):
        local_nodes, upstream_nodes = _load_both_sides(self)
        self.assertEqual(
            sorted(local_nodes.NODE_CLASS_MAPPINGS),
            sorted(upstream_nodes.NODE_CLASS_MAPPINGS),
            "吸收版与上游 NODE_CLASS_MAPPINGS 键集不一致",
        )
        self.assertEqual(set(local_nodes.NODE_CLASS_MAPPINGS), set(BIREFNET_KEYS))
        self.assertEqual(
            local_nodes.NODE_DISPLAY_NAME_MAPPINGS,
            upstream_nodes.NODE_DISPLAY_NAME_MAPPINGS,
            "吸收版与上游 NODE_DISPLAY_NAME_MAPPINGS 不一致",
        )

    def test_rem_bg_mask_bitwise_parity(self):
        local_nodes, upstream_nodes = _load_both_sides(self)

        weights = _find_local_weights()
        if not weights:
            self.skipTest(
                "models/BiRefNet 下无本地 *.safetensors 权重；测试不触发下载，跳过对拍")
        weight_name = weights[0].name

        import torch

        # 同一权重、同设备（CPU）、同 dtype（float32）各独立装载一份模型，
        # 消除加载路径差异，只比 rem_bg 前向链。
        [(local_model, local_version)] = local_nodes.LoadRembgByBiRefNetModel().load_model(
            weight_name, "CPU", use_weight=False, dtype="float32")
        [(upstream_model, upstream_version)] = upstream_nodes.LoadRembgByBiRefNetModel().load_model(
            weight_name, "CPU", use_weight=False, dtype="float32")
        self.assertEqual(local_version, "v1")
        self.assertEqual(upstream_version, "v1")

        # 固定种子输入张量（BHWC float32），两边共用同一对象。
        generator = torch.Generator().manual_seed(20261228)
        images = torch.rand((1, 128, 128, 3), generator=generator, dtype=torch.float32)

        local_image, local_mask = local_nodes.RembgByBiRefNet().rem_bg(
            (local_model, local_version), images)
        upstream_image, upstream_mask = upstream_nodes.RembgByBiRefNet().rem_bg(
            (upstream_model, upstream_version), images)

        self.assertEqual(tuple(local_mask.shape), tuple(upstream_mask.shape))
        self.assertEqual(tuple(local_image.shape), tuple(upstream_image.shape))

        local_param = next(local_model.parameters())
        upstream_param = next(upstream_model.parameters())
        same_device_dtype = (
            local_param.device.type == upstream_param.device.type
            and local_param.dtype == upstream_param.dtype
        )
        max_abs_diff = float((local_mask - upstream_mask).abs().max())
        if same_device_dtype:
            self.assertEqual(
                max_abs_diff, 0.0,
                f"同设备同 dtype 下 mask 应位级一致，实测 max abs diff={max_abs_diff}")
        else:
            self.assertLessEqual(
                max_abs_diff, 1e-6,
                f"跨设备/dtype 对照放宽至 1e-6，实测 max abs diff={max_abs_diff}")


if __name__ == "__main__":
    unittest.main()
