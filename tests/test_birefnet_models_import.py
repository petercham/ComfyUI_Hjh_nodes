"""BR-1 自检：吸收的 BiRefNet v1 模型树可独立装载。

从 ComfyUI 根用 python_embeded 运行::

    ./python_embeded/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_birefnet_models_import -v

判据：``BiRefNet`` 与 ``Config`` 可导入并实例化构造（不加载权重）；
缺 timm/einops/kornia/huggingface_hub 时 skip（记理由，不算失败）；
``dataset_const.class_labels_TR_sorted`` 存在且为非空序列。
"""

import unittest


class TestBiRefNetModelsImport(unittest.TestCase):
    def test_config_and_birefnet_construct_without_weights(self):
        try:
            import torch  # noqa: F401
            import timm  # noqa: F401
            import einops  # noqa: F401
            import kornia  # noqa: F401
            import huggingface_hub  # noqa: F401
        except ImportError as exc:
            self.skipTest(f"BiRefNet 依赖缺失，跳过装载自检: {exc}")

        from custom_nodes.ComfyUI_Hjh_nodes.predict.birefnet.config import Config
        from custom_nodes.ComfyUI_Hjh_nodes.predict.birefnet.models.birefnet import BiRefNet

        cfg = Config()
        self.assertIsNotNone(cfg.bb)

        model = BiRefNet(bb_pretrained=False)
        self.assertIsInstance(model.config, Config)
        self.assertIsNotNone(model.bb)

    def test_dataset_const_labels_present(self):
        from custom_nodes.ComfyUI_Hjh_nodes.predict.birefnet.dataset_const import (
            class_labels_TR_sorted,
        )

        self.assertIsInstance(class_labels_TR_sorted, (list, tuple))
        self.assertGreater(len(class_labels_TR_sorted), 0)
        self.assertTrue(all(isinstance(x, str) and x for x in class_labels_TR_sorted))


if __name__ == "__main__":
    unittest.main()
