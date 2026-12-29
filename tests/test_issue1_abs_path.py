"""Issue #1：HjhLoadImage IS_CHANGED / VALIDATE_INPUTS 绝对路径分流。

判定件 ``.collab/architect/issue-1-abs-path-ticket.md`` §6 判据 1–6。

加载策略与 ``test_default_alignment.py`` 一致：优先真实宿主
``folder_paths``；宿主不可用时注入桩后重试包导入，仍不可用则
image 用例整体 skip。绝对路径用例不依赖 annotated 域内检查，
在桩宿主下亦可真实落盘验证；相对名 / ``[input]`` 用例以修前
基线期望值为锚（判定件 §2.5：标注形态走 annotated 分支逐字不变），
以桩 + mock 隔离分流决策，不以"应然正确"为锚。
"""

import hashlib
import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import folder_paths  # noqa: F401 - 真实宿主优先
except Exception:  # noqa: BLE001 - 宿主缺席回退桩
    sys.modules.setdefault(
        "folder_paths",
        SimpleNamespace(
            get_annotated_filepath=lambda name, default_dir=None: name,
            exists_annotated_filepath=lambda name, default_dir=None: False,
            get_input_directory=lambda: str(Path.cwd()),
            get_output_directory=lambda: str(Path.cwd()),
        ),
    )
    import folder_paths  # noqa: F401,E402

try:
    io_nodes = importlib.import_module(
        "custom_nodes.ComfyUI_Hjh_nodes.io_nodes")
    HjhLoadImage = io_nodes.HjhLoadImage
except Exception:  # noqa: BLE001 - 宿主链缺席时整体 skip
    io_nodes = None
    HjhLoadImage = None


def _expected_fingerprint(content: bytes) -> str:
    """与 IS_CHANGED 同构的独立期望值：md5(sha256(content) 十六进制)。"""
    return hashlib.md5(hashlib.sha256(content).hexdigest().encode()).hexdigest()


@unittest.skipUnless(io_nodes is not None, "io_nodes 宿主链不可用")
class AbsPathAcceptTests(unittest.TestCase):
    """判据 1：绝对路径存在放行（真实文件系统，不打桩）。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.abs_path = str(self.dir / "abs.png")
        Path(self.abs_path).write_bytes(b"\x89PNG fake-content-v1")

    def test_validate_accepts_existing_absolute_via_image_paths(self):
        self.assertIs(
            HjhLoadImage.VALIDATE_INPUTS("", self.abs_path), True)

    def test_is_changed_stable_real_hash_not_err(self):
        first = HjhLoadImage.IS_CHANGED("", self.abs_path)
        second = HjhLoadImage.IS_CHANGED("", self.abs_path)
        self.assertEqual(first, second)
        self.assertEqual(first, _expected_fingerprint(b"\x89PNG fake-content-v1"))
        self.assertNotIn("ERR_", first)


@unittest.skipUnless(io_nodes is not None, "io_nodes 宿主链不可用")
class AbsPathRejectTests(unittest.TestCase):
    """判据 2：绝对路径不存在 / 目录形态拒收，文案逐字比对。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_validate_rejects_missing_absolute_verbatim(self):
        missing = str(self.dir / "does-not-exist.png")
        result = HjhLoadImage.VALIDATE_INPUTS("", missing)
        self.assertEqual(result, f"Invalid image path: '{missing}'")

    def test_validate_rejects_absolute_directory_via_json_list(self):
        # JSON 列表分支不展开目录，条目原样进入校验：isfile(目录)=False。
        result = HjhLoadImage.VALIDATE_INPUTS("", json.dumps([str(self.dir)]))
        self.assertEqual(result, f"Invalid image path: '{self.dir}'")

    def test_is_changed_missing_absolute_falls_back_to_err_fingerprint(self):
        missing = str(self.dir / "gone.png")
        fp = HjhLoadImage.IS_CHANGED("", missing)
        self.assertEqual(fp, hashlib.md5(f"ERR_{missing}".encode()).hexdigest())


@unittest.skipUnless(io_nodes is not None, "io_nodes 宿主链不可用")
class AbsPathContentChangeTests(unittest.TestCase):
    """判据 3：同一绝对路径内容改写后指纹改变，未改写时稳定。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.abs_path = str(Path(self._tmp.name) / "mutable.png")

    def test_content_rewrite_changes_fingerprint(self):
        Path(self.abs_path).write_bytes(b"version-one")
        fp_v1 = HjhLoadImage.IS_CHANGED("", self.abs_path)
        self.assertEqual(fp_v1, _expected_fingerprint(b"version-one"))
        self.assertEqual(HjhLoadImage.IS_CHANGED("", self.abs_path), fp_v1)

        Path(self.abs_path).write_bytes(b"version-two-changed")
        fp_v2 = HjhLoadImage.IS_CHANGED("", self.abs_path)
        self.assertNotEqual(fp_v1, fp_v2)
        self.assertEqual(fp_v2, _expected_fingerprint(b"version-two-changed"))


@unittest.skipUnless(io_nodes is not None, "io_nodes 宿主链不可用")
class SourcePriorityTests(unittest.TestCase):
    """判据 5：取源优先级不变——image_paths 非空优先，空白回落 image。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.good = str(Path(self._tmp.name) / "good.png")
        Path(self.good).write_bytes(b"good")
        self.bad = str(Path(self._tmp.name) / "bad.png")

    def test_image_paths_wins_over_image(self):
        self.assertIs(HjhLoadImage.VALIDATE_INPUTS(self.bad, self.good), True)

    def test_blank_image_paths_falls_back_to_image(self):
        self.assertIs(HjhLoadImage.VALIDATE_INPUTS(self.good, "   "), True)
        self.assertEqual(
            HjhLoadImage.VALIDATE_INPUTS(self.bad, "  "),
            f"Invalid image path: '{self.bad}'",
        )


@unittest.skipUnless(io_nodes is not None, "io_nodes 宿主链不可用")
class RelativeAndAnnotatedDispatchTests(unittest.TestCase):
    """判据 4：相对名与 [input] 形态保持 annotated 分支（修前基线锚）。

    以 mock 隔离 resolve_input_to_paths 后直接验分流决策：
    相对名 / 标注形态必须经 folder_paths 的 annotated 函数，
    不得直查文件系统。
    """

    def _patch_resolve(self, paths):
        return mock.patch.object(
            io_nodes, "resolve_input_to_paths", return_value=list(paths))

    def test_relative_validate_uses_exists_annotated(self):
        with self._patch_resolve(["rel.png"]), \
                mock.patch.object(
                    io_nodes.folder_paths, "exists_annotated_filepath",
                    return_value=True) as exists_mock:
            self.assertIs(HjhLoadImage.VALIDATE_INPUTS("", "rel.png"), True)
        exists_mock.assert_called_once_with("rel.png")

    def test_relative_validate_rejects_when_annotated_missing(self):
        with self._patch_resolve(["rel.png"]), \
                mock.patch.object(
                    io_nodes.folder_paths, "exists_annotated_filepath",
                    return_value=False):
            self.assertEqual(
                HjhLoadImage.VALIDATE_INPUTS("", "rel.png"),
                "Invalid image path: 'rel.png'")

    def test_annotated_form_goes_through_annotated_branch(self):
        # 基线锚（判定件 §2.5）：'[input]' 形态仍走 annotated；
        # 上游域内检查对该形态判不存在时按原文案拒收，不在本票修复。
        with self._patch_resolve(["x.png[input]"]), \
                mock.patch.object(
                    io_nodes.folder_paths, "exists_annotated_filepath",
                    return_value=False) as exists_mock:
            self.assertEqual(
                HjhLoadImage.VALIDATE_INPUTS("", "x.png[input]"),
                "Invalid image path: 'x.png[input]'")
        exists_mock.assert_called_once_with("x.png[input]")

    def test_relative_is_changed_uses_get_annotated_filepath(self):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
        tmp.write(b"relative-content")
        tmp.close()
        self.addCleanup(os.unlink, tmp.name)
        with self._patch_resolve(["rel.png"]), \
                mock.patch.object(
                    io_nodes.folder_paths, "get_annotated_filepath",
                    return_value=tmp.name) as annotated_mock:
            fp = HjhLoadImage.IS_CHANGED("", "rel.png")
        annotated_mock.assert_called_once_with("rel.png")
        self.assertEqual(fp, _expected_fingerprint(b"relative-content"))

    def test_relative_is_changed_annotated_error_keeps_err_fallback(self):
        with self._patch_resolve(["missing.png"]), \
                mock.patch.object(
                    io_nodes.folder_paths, "get_annotated_filepath",
                    side_effect=ValueError("Invalid file path")):
            fp = HjhLoadImage.IS_CHANGED("", "missing.png")
        self.assertEqual(
            fp, hashlib.md5(b"ERR_missing.png").hexdigest())

    def test_drive_relative_is_explicitly_excluded_from_direct_branch(self):
        # 盘符相对 C:foo（isabs=False）走 annotated 分支，与执行臂
        # resolve_comfyui_path 同谓词，不得放行直查（判定件 §3.4）。
        self.assertFalse(os.path.isabs(r"C:foo\bar.png"))
        with mock.patch.object(
                io_nodes.folder_paths, "get_annotated_filepath",
                return_value="ANNOTATED_RESOLVED") as annotated_mock:
            self.assertEqual(
                HjhLoadImage._effective_fs_path(r"C:foo\bar.png"),
                "ANNOTATED_RESOLVED")
        annotated_mock.assert_called_once_with(r"C:foo\bar.png")


@unittest.skipUnless(io_nodes is not None, "io_nodes 宿主链不可用")
class UncPredicateTests(unittest.TestCase):
    """判据 6：UNC 判据级用例（无真实网络共享，以谓词/分支断言兜底）。"""

    UNC = r"\\server\share\x.png"

    def test_unc_is_absolute_predicate(self):
        self.assertTrue(os.path.isabs(self.UNC))
        self.assertTrue(os.path.isabs(r"\\?\C:\foo\bar.png"))

    def test_effective_fs_path_returns_unc_without_annotated_call(self):
        with mock.patch.object(
                io_nodes.folder_paths, "get_annotated_filepath") as mock_fn:
            self.assertEqual(HjhLoadImage._effective_fs_path(self.UNC), self.UNC)
        mock_fn.assert_not_called()

    def test_validate_unc_uses_isfile_branch(self):
        with mock.patch.object(
                io_nodes, "resolve_input_to_paths", return_value=[self.UNC]), \
                mock.patch.object(os.path, "isfile", return_value=True), \
                mock.patch.object(
                    io_nodes.folder_paths, "exists_annotated_filepath") as mock_fn:
            self.assertIs(HjhLoadImage.VALIDATE_INPUTS("", self.UNC), True)
        mock_fn.assert_not_called()

    def test_validate_unc_missing_rejected_via_isfile(self):
        with mock.patch.object(
                io_nodes, "resolve_input_to_paths", return_value=[self.UNC]), \
                mock.patch.object(os.path, "isfile", return_value=False):
            self.assertEqual(
                HjhLoadImage.VALIDATE_INPUTS("", self.UNC),
                f"Invalid image path: '{self.UNC}'")


if __name__ == "__main__":
    unittest.main()
