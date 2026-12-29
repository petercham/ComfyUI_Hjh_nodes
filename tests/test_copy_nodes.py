"""CopyAudio / CopyVideo 对称补齐测试（COPY-SYMMETRIC）。

以文件路径加载 ``io_nodes.py``，注入最小 ``folder_paths`` 桩
（``get_output_directory`` 与二参 ``get_save_image_path`` 返回五元组），
绕开父包重依赖链；与 ``CopyImage`` 逐项同构断言 + 真实文件字节往返。
注册身份组在宿主链可用时实测，否则 skip。

仅在装有 torch 的 embedded python 下运行::

    ./python_embeded/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_copy_nodes -v
"""

import hashlib
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parent.parent
_COMFY_ROOT = Path(__file__).resolve().parents[3]

# folder_paths 桩：output_dir 由测试用例切换；get_save_image_path 返回五元组，
# filename 取 prefix 本身，使目标名为 ``<prefix>_<源文件名>``。
_STUB_STATE = {"output_dir": None}


def _stub_get_output_directory():
    return _STUB_STATE["output_dir"]


def _stub_get_save_image_path(prefix, output_dir):
    return (str(output_dir), prefix, 1, "", prefix)


_prev_folder_paths = sys.modules.get("folder_paths", None)
sys.modules["folder_paths"] = SimpleNamespace(
    get_output_directory=_stub_get_output_directory,
    get_save_image_path=_stub_get_save_image_path,
)

try:
    _spec = importlib.util.spec_from_file_location(
        "io_nodes_under_test_copy", _ROOT / "io_nodes.py")
    io_nodes = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = io_nodes
    _spec.loader.exec_module(io_nodes)
finally:
    if _prev_folder_paths is None:
        sys.modules.pop("folder_paths", None)
    else:
        sys.modules["folder_paths"] = _prev_folder_paths

CopyAudio = io_nodes.CopyAudio
CopyVideo = io_nodes.CopyVideo
CopyImage = io_nodes.CopyImage

CASES = (
    # (类, 输入键名, ui 键, display name)
    (CopyAudio, "audio_path", "audio", "HJH Copy Audio From Path"),
    (CopyVideo, "video_path", "images", "HJH Copy Video From Path"),
)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class InputShapeTests(unittest.TestCase):
    def test_required_keys_defaults_and_force_input(self):
        for cls, path_key, _ui_key, _name in CASES:
            with self.subTest(cls=cls.__name__):
                required = cls.INPUT_TYPES()["required"]
                self.assertEqual(set(required), {path_key, "filename_prefix"})
                self.assertEqual(required[path_key][0], "STRING")
                self.assertEqual(required[path_key][1]["default"], "")
                self.assertTrue(required[path_key][1].get("forceInput"))
                self.assertEqual(required["filename_prefix"][0], "STRING")
                self.assertEqual(required["filename_prefix"][1]["default"], "copy")
                self.assertNotIn("forceInput", required["filename_prefix"][1])

    def test_class_attributes_mirror_copy_image(self):
        for cls, *_rest in CASES:
            with self.subTest(cls=cls.__name__):
                self.assertEqual(cls.FUNCTION, "copyfile")
                self.assertIs(cls.OUTPUT_NODE, True)
                self.assertEqual(cls.RETURN_TYPES, ())
                self.assertEqual(cls.RETURN_NAMES, ())
                self.assertEqual(cls.CATEGORY, "HJH-Tools 🎨/IO")
                self.assertEqual(cls.FUNCTION, CopyImage.FUNCTION)
                self.assertEqual(cls.CATEGORY, CopyImage.CATEGORY)


class RoundTripTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.output_dir = Path(self._tmp.name) / "output"
        self.output_dir.mkdir()
        _STUB_STATE["output_dir"] = str(self.output_dir)

    def _write_source(self, name, payload):
        src = Path(self._tmp.name) / name
        src.write_bytes(payload)
        return src

    def _run_case(self, cls, path_key, ui_key, source_name, payload, prefix="copy"):
        src = self._write_source(source_name, payload)
        node = cls()
        result = node.copyfile(str(src), prefix)
        dest = self.output_dir / f"{prefix}_{source_name}"
        self.assertTrue(dest.is_file(), f"目标未落盘：{dest}")
        self.assertEqual(dest.stat().st_size, len(payload))
        self.assertEqual(_sha256(dest), _sha256(src))
        self.assertEqual(set(result), {"ui"})
        entries = result["ui"][ui_key]
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(set(entry), {"filename", "subfolder", "type"})
        self.assertEqual(entry["filename"], dest.name)
        self.assertIsInstance(entry["subfolder"], str)
        self.assertEqual(entry["type"], "output")
        return result

    def test_audio_roundtrip_byte_equal(self):
        payload = os.urandom(4096) + b"fake-audio-header"
        self._run_case(CopyAudio, "audio_path", "audio", "sample.wav", payload)

    def test_video_roundtrip_byte_equal(self):
        payload = os.urandom(8192) + b"fake-video-header"
        self._run_case(CopyVideo, "video_path", "images", "clip.mp4", payload)

    def test_missing_source_raises_file_not_found(self):
        for cls, *_rest in CASES:
            with self.subTest(cls=cls.__name__):
                node = cls()
                with self.assertRaises(FileNotFoundError):
                    node.copyfile(str(Path(self._tmp.name) / "missing.bin"), "copy")


class RegistrationTests(unittest.TestCase):
    """宿主链可用时实测包级注册身份；不可用则 skip。"""

    @classmethod
    def _import_package(cls):
        if not (_COMFY_ROOT / "custom_nodes").is_dir():
            raise ImportError("宿主链不可用：ComfyUI 根缺 custom_nodes")
        import importlib

        return importlib.import_module("custom_nodes.ComfyUI_Hjh_nodes")

    def _package_or_skip(self):
        try:
            return self._import_package()
        except Exception as exc:  # noqa: BLE001 - 宿主链缺席按 skip 口径
            self.skipTest(f"宿主链不可用，跳过注册实测：{exc}")

    def test_registration_identity(self):
        pkg = self._package_or_skip()
        import importlib

        pkg_io_nodes = importlib.import_module(
            "custom_nodes.ComfyUI_Hjh_nodes.io_nodes")
        mappings = pkg.NODE_CLASS_MAPPINGS
        display = pkg.NODE_DISPLAY_NAME_MAPPINGS
        self.assertEqual(len(mappings), 147)
        for cls, _path_key, _ui_key, name in CASES:
            with self.subTest(cls=cls.__name__):
                self.assertIn(cls.__name__, mappings)
                registered = mappings[cls.__name__]
                # 包内 io_nodes 的类对象（与本文件 by-path 加载实例不同模块，
                # 故按包内模块取类比对身份，而非本文件加载的 cls）。
                self.assertIs(registered, getattr(pkg_io_nodes, cls.__name__))
                self.assertTrue(
                    registered.__module__.endswith("io_nodes"),
                    registered.__module__)
                self.assertEqual(display[cls.__name__], name)
                self.assertEqual(registered.CATEGORY, "HJH-Tools 🎨/IO")
        self.assertIn("CopyAudio", pkg_io_nodes.__all__)
        self.assertIn("CopyVideo", pkg_io_nodes.__all__)
        self.assertIn("CopyAudio", io_nodes.__all__)
        self.assertIn("CopyVideo", io_nodes.__all__)


if __name__ == "__main__":
    unittest.main()
