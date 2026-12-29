"""T8 hygiene：HjhLoadImage 图像过滤 + HjhSaveImage
filename_prefix token 展开 + metadata 双门控。

io_nodes 顶层依赖重（torch / image_loader 相对导入链），不能按
文件路径加载；本模块经包导入引用已由 ``__init__.py`` 装载的模块，仅在
ComfyUI 根下 embedded python 运行：
  python_embeded/python.exe -m unittest \\
      custom_nodes.ComfyUI_Hjh_nodes.tests.test_image_nodes_hygiene

§1 直接调真实 ``folder_paths.filter_files_content_types``（只依赖扩展名
MIME 表，不需宿主启动）验证过滤语义；§2/§3 以记录型假 ImageSaver 截获
config_dict，不落盘。
"""

import importlib
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

import folder_paths

# 包 __init__ 以同名变量 ``io_nodes`` 遮蔽注册表 dict，故以全限定
# 模块路径取真模块（sys.modules 中已由 __init__ 装载）。
io_nodes = importlib.import_module(
    "custom_nodes.ComfyUI_Hjh_nodes.io_nodes")

HjhLoadImage = io_nodes.HjhLoadImage
HjhSaveImage = io_nodes.HjhSaveImage


class _FakeSaver:
    """记录型 ImageSaver 替身：截获 config_dict，不写盘。"""

    def __init__(self, base_dir=None):
        self.base_dir = base_dir
        self.saved_config = None

    def normalize_image_and_get_hash(self, images):
        return None, "deadbeef"

    def save(self, images, config_dict):
        self.saved_config = config_dict
        out = Path(self.base_dir) / "ComfyUI_00001.png"
        return SimpleNamespace(saved_paths=[str(out)])


def _make_node(output_dir):
    node = HjhSaveImage.__new__(HjhSaveImage)
    node.output_dir = str(output_dir)
    node.type = "output"
    node.prefix_append = ""
    node.saver = _FakeSaver(node.output_dir)
    return node


class HjhLoadImageFilterTests(unittest.TestCase):
    def test_input_types_filters_to_images_only(self):
        mixed = ["z.png", "notes.txt", "clip.mp4", "a.jpg",
                 "sound.wav", "noext", "b.webp", "archive.zip"]
        # isfile 只对假 input 目录放行：无条件 True 会让真实
        # filter_files_content_types 的 mimetypes 初始化误开系统文件。
        with mock.patch.object(folder_paths, "get_input_directory",
                               return_value="/fake/input"), \
             mock.patch.object(os, "listdir", return_value=mixed), \
             mock.patch.object(
                 os.path, "isfile",
                 side_effect=lambda p: str(p).startswith("/fake/input")):
            types = HjhLoadImage.INPUT_TYPES()
        options, kwargs = types["required"]["image"]
        # 真实 filter_files_content_types 按 MIME 主类型过滤：仅剩图像，
        # 且保持 sorted 顺序与 {"image_upload": True} 不变。
        self.assertEqual(options, ["a.jpg", "b.webp", "z.png"])
        self.assertEqual(kwargs, {"image_upload": True})


class HjhSaveImageFiveTupleTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.node = _make_node(self.dir)
        self.recorder = self.node.saver
        self.images = torch.zeros((1, 48, 64, 3))  # H=48, W=64

    def _save(self, prefix, **overrides):
        kwargs = dict(
            images=self.images, filename_prefix=prefix, format="png",
            quality=1.0, need_hdr=False, keep_alpha=True,
            replace_white=False, hdr_mapping="linear", META=True,
            suffix_quality=False)
        kwargs.update(overrides)
        with mock.patch.object(io_nodes, "ImageSaver",
                               lambda base_dir=None, **kw: self.recorder):
            return self.node.save_image(**kwargs)

    def test_token_expansion_uses_normalized_prefix(self):
        five = ("OUT_DIR", "640x48", 7, "", "640x48")
        with mock.patch.object(folder_paths, "get_save_image_path",
                               return_value=five) as gsip:
            self._save("%width%x%height%")
        gsip.assert_called_once_with("%width%x%height%",
                                     str(self.dir), 64, 48)
        self.assertEqual(self.recorder.saved_config["filename_prefix"],
                         "640x48")

    def test_real_five_tuple_expands_tokens(self):
        year = time.localtime().tm_year
        self._save(f"%year%/shot_%width%")
        prefix = self.recorder.saved_config["filename_prefix"]
        self.assertEqual(prefix, f"{year}/shot_64")
        self.assertNotIn("%", prefix)

    def test_five_tuple_exception_propagates_without_fallback(self):
        factory = mock.Mock(side_effect=_FakeSaver)
        with mock.patch.object(folder_paths, "get_save_image_path",
                               side_effect=Exception("outside output dir")), \
             mock.patch.object(io_nodes, "ImageSaver", factory):
            with self.assertRaises(Exception):
                self._save("../escape")
        factory.assert_not_called()
        self.assertIsNone(self.recorder.saved_config)


class HjhSaveImageMetadataGateTests(unittest.TestCase):
    def setUp(self):
        try:
            from comfy.cli_args import args as host_args
        except Exception:  # noqa: BLE001 - 宿主缺席时本组不适用
            self.skipTest("comfy.cli_args unavailable")
        self.host_args = host_args
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.node = _make_node(self.dir)
        self.recorder = self.node.saver
        self.images = torch.zeros((1, 48, 64, 3))

    def _save(self):
        with mock.patch.object(io_nodes, "ImageSaver",
                               lambda base_dir=None, **kw: self.recorder):
            return self.node.save_image(
                self.images, "ComfyUI", "png", 1.0, False, True, False,
                "linear", True, False, prompt={"nodes": {}})

    def test_host_disable_metadata_blocks_meta(self):
        with mock.patch.object(self.host_args, "disable_metadata", True):
            self._save()
        self.assertNotIn("meta", self.recorder.saved_config)

    def test_host_metadata_enabled_keeps_meta(self):
        with mock.patch.object(self.host_args, "disable_metadata", False):
            self._save()
        meta = self.recorder.saved_config.get("meta")
        self.assertIsInstance(meta, dict)
        self.assertIn("prompt", meta)


if __name__ == "__main__":
    unittest.main()
