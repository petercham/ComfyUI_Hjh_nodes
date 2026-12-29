"""NG-4 清理回归门：五项死声明/未注册类/孤儿目录不存在性断言。

纯源码扫描，无宿主依赖。基线 main @ 1135de9 起草票面见
.collab/architect/ng4-cleanup-ticket.md。
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


class TestNG4Cleanup(unittest.TestCase):
    def test_makeforeground_no_birefnet_model_declaration(self):
        src = _text("image_nodes.py")
        start = src.index("class MakeForeground")
        end = src.index("\nclass ", start + 1)
        block = src[start:end]
        self.assertNotIn('"birefnet_model"', block)

    def test_inspect_any_object_node_removed(self):
        self.assertIsNone(re.search(r"\bInspectAnyObjectNode\b", _text("util_nodes.py")))
        self.assertNotIn("from .utils.develop import ObjectInspector", _text("util_nodes.py"))
        # 相邻已注册实现保留
        self.assertIn("class InspectAnyObject:", _text("util_nodes.py"))

    def test_dlib_detector_model_comment_block_removed(self):
        self.assertIsNone(re.search(r"\bDlibDetectorModel\b", _text("model_nodes.py")))
        self.assertIn("class GenderAgeModel:", _text("model_nodes.py"))
        self.assertIn("class InswapperModel:", _text("model_nodes.py"))

    def test_match_face_person_removed(self):
        self.assertIsNone(re.search(r"\bMatchFacePerson\b", _text("face_nodes.py")))
        # 共享 helper 未被连带删除
        for helper in ("format_box", "box_to_mask", "get_mask_max_inter"):
            self.assertIn(helper, _text("face_nodes.py"))

    def test_integrate_directory_removed(self):
        self.assertFalse((ROOT / "integrate").exists())


if __name__ == "__main__":
    unittest.main()
