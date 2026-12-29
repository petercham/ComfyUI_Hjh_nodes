"""path_resolver 单条目路径解析层测试。

宿主环境无 folder_paths 模块，导入前向 sys.modules 注入轻量假桩，
断言真实代码的标注解析调用经此桩。仅用标准库，可独立运行：
python -m pytest tests/test_path_resolver.py
或 python -m unittest discover -s tests -v
"""

import ast
import http.server
import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


class _FakeFolderPaths:
    def __init__(self):
        self.calls = []

    def get_annotated_filepath(self, name, default_dir=None):
        self.calls.append(name)
        return os.path.join("/fake/input", name)


_FAKE_FOLDER_PATHS = _FakeFolderPaths()

_MODULE_PATH = Path(__file__).resolve().parent.parent / "utils" / "path_resolver.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("path_resolver_under_test", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# unittest discover 会先导入全部测试模块再运行用例：若导入期无条件把
# folder_paths 换成无 models_dir 的假桩、不恢复，后续模块导入即被污染
# （test_image_nodes_hygiene 等）。改为仅在加载 path_resolver 期间临时
# 注入假桩并立刻还原：path_resolver 的 ``import folder_paths`` 已绑定到
# 假桩实例，用例内的调用记录不受还原影响；宿主其余模块导入时看到的
# 仍是真实 folder_paths（或缺席时的无绑定）。
_ORIGINAL_FOLDER_PATHS = sys.modules.get("folder_paths")
sys.modules["folder_paths"] = _FAKE_FOLDER_PATHS
try:
    pr = _load_module()
finally:
    if _ORIGINAL_FOLDER_PATHS is None:
        sys.modules.pop("folder_paths", None)
    else:
        sys.modules["folder_paths"] = _ORIGINAL_FOLDER_PATHS

# 禁词清单以拼接方式构造，避免本测试文件自身命中禁词闸。
_BANNED_TOKENS = ("seq" + "uence", "fra" + "me", "bat" + "ch", "pa" + "ge")


class ResolveComfyuiPathTests(unittest.TestCase):
    def setUp(self):
        _FAKE_FOLDER_PATHS.calls.clear()

    def test_http_and_https_returned_as_is(self):
        self.assertEqual(pr.resolve_comfyui_path("http://example.test/a.mp3"), "http://example.test/a.mp3")
        self.assertEqual(pr.resolve_comfyui_path("https://example.test/a.mp4"), "https://example.test/a.mp4")
        self.assertEqual(_FAKE_FOLDER_PATHS.calls, [])

    def test_absolute_path_returned_as_is(self):
        absolute = os.path.join(tempfile.gettempdir(), "abs-a.mp3")
        self.assertTrue(os.path.isabs(absolute))
        self.assertEqual(pr.resolve_comfyui_path(absolute), absolute)
        self.assertEqual(_FAKE_FOLDER_PATHS.calls, [])

    @unittest.skipUnless(os.name == "nt", "UNC 路径仅 Windows isabs 识别")
    def test_unc_path_returned_as_is(self):
        unc = r"\\server\share\a.mp3"
        self.assertTrue(os.path.isabs(unc))
        self.assertEqual(pr.resolve_comfyui_path(unc), unc)
        self.assertEqual(_FAKE_FOLDER_PATHS.calls, [])

    def test_relative_path_goes_through_stub(self):
        result = pr.resolve_comfyui_path("rel-song.mp3")
        self.assertEqual(_FAKE_FOLDER_PATHS.calls, ["rel-song.mp3"])
        self.assertTrue(result.endswith(os.sep + "rel-song.mp3"))
        self.assertIn("fake", result)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            pr.resolve_comfyui_path("")


class ResolveSingleInputTests(unittest.TestCase):
    def setUp(self):
        _FAKE_FOLDER_PATHS.calls.clear()

    def test_single_path_success(self):
        result = pr.resolve_single_input("song.mp3")
        self.assertEqual(_FAKE_FOLDER_PATHS.calls, ["song.mp3"])
        self.assertTrue(result.endswith(os.sep + "song.mp3"))

    def test_json_length_one_unpacked(self):
        result = pr.resolve_single_input('["only.mp3"]')
        self.assertEqual(_FAKE_FOLDER_PATHS.calls, ["only.mp3"])
        self.assertTrue(result.endswith(os.sep + "only.mp3"))

    def test_json_empty_raises(self):
        with self.assertRaises(ValueError):
            pr.resolve_single_input("[]")

    def test_json_two_or_more_raises_and_lists_all_entries(self):
        entries = ["a.mp3", "b.mp4", "c.wav"]
        with self.assertRaises(ValueError) as ctx:
            pr.resolve_single_input(json.dumps(entries))
        message = str(ctx.exception)
        for entry in entries:
            self.assertIn(entry, message)

    def test_malformed_json_degenerates_to_single_entry(self):
        # 缺右括号：不构成 JSON 数组字符串，按单条目处理。
        result = pr.resolve_single_input("[bad")
        self.assertEqual(_FAKE_FOLDER_PATHS.calls, ["[bad"])
        self.assertTrue(result.endswith("[bad"))
        # 解析失败但首尾形似数组：退化为单条目处理，不静默吞掉。
        _FAKE_FOLDER_PATHS.calls.clear()
        result = pr.resolve_single_input('[bad]')
        self.assertEqual(_FAKE_FOLDER_PATHS.calls, ["[bad]"])
        self.assertTrue(result.endswith("[bad]"))

    def test_existing_directory_raises_and_names_directory(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaises(ValueError) as ctx:
                pr.resolve_single_input(tmp_dir)
            self.assertIn(tmp_dir, str(ctx.exception))

    def test_extensions_case_insensitive_hit_and_miss(self):
        result = pr.resolve_single_input("song.MP3", extensions=(".mp3", ".wav"))
        self.assertTrue(result.endswith(os.sep + "song.MP3"))
        with self.assertRaises(ValueError) as ctx:
            pr.resolve_single_input("song.mp4", extensions=(".mp3", ".wav"))
        self.assertIn(".mp3", str(ctx.exception))
        self.assertIn(".wav", str(ctx.exception))

    def test_extensions_without_dot_accepted(self):
        result = pr.resolve_single_input("song.Mp3", extensions=("mp3",))
        self.assertTrue(result.endswith(os.sep + "song.Mp3"))

    def test_url_without_suffix_kept_despite_extensions(self):
        url = "https://example.test/media"
        self.assertEqual(pr.resolve_single_input(url, extensions=(".mp3",)), url)

    def test_url_with_suffix_checked_via_url_path(self):
        url = "https://example.test/x.mp3?token=1"
        self.assertEqual(pr.resolve_single_input(url, extensions=(".MP3",)), url)
        with self.assertRaises(ValueError):
            pr.resolve_single_input("https://example.test/x.mp4", extensions=(".mp3",))

    def test_empty_and_whitespace_raise_empty_input(self):
        for value in ("", "   ", "\t\n"):
            with self.assertRaises(ValueError) as ctx:
                pr.resolve_single_input(value)
            self.assertEqual(str(ctx.exception), "empty input")


class WaitFileStableTests(unittest.TestCase):
    def test_url_raises_value_error(self):
        with self.assertRaises(ValueError):
            pr.wait_file_stable("https://example.test/a.mp3")

    def test_check_disabled_returns_true_immediately(self):
        missing = os.path.join(tempfile.gettempdir(), "definitely-missing-xyz-12345.mp3")
        with mock.patch.dict(os.environ, {"FILE_STABLE_CHECK": "false"}):
            self.assertTrue(pr.wait_file_stable(missing))

    def test_real_file_unchanged_returns_true(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as handle:
            handle.write(b"abcd")
            path = handle.name
        try:
            with mock.patch.dict(
                os.environ, {"FILE_STABLE_CHECK": "true", "FILE_STABLE_WAIT_SEC": "0"}
            ):
                self.assertTrue(pr.wait_file_stable(path))
        finally:
            os.remove(path)

    def test_size_growth_raises_io_error(self):
        growing = [SimpleNamespace(st_size=10), SimpleNamespace(st_size=20)]
        with mock.patch.dict(
            os.environ, {"FILE_STABLE_CHECK": "true", "FILE_STABLE_WAIT_SEC": "0"}
        ), mock.patch.object(os, "stat", side_effect=list(growing)), mock.patch("time.sleep"):
            with self.assertRaises(IOError):
                pr.wait_file_stable("some-local-file.mp3")

    def test_missing_file_returns_false(self):
        missing = os.path.join(tempfile.gettempdir(), "no-such-file-avp-98765.mp3")
        self.assertFalse(os.path.exists(missing))
        with mock.patch.dict(
            os.environ, {"FILE_STABLE_CHECK": "true", "FILE_STABLE_WAIT_SEC": "0"}
        ):
            self.assertFalse(pr.wait_file_stable(missing))

    def test_invalid_wait_seconds_falls_back(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as handle:
            handle.write(b"x")
            path = handle.name
        try:
            with mock.patch.dict(
                os.environ,
                {"FILE_STABLE_CHECK": "true", "FILE_STABLE_WAIT_SEC": "not-a-number"},
            ):
                self.assertTrue(pr.wait_file_stable(path))
        finally:
            os.remove(path)


class FetchToTempTests(unittest.TestCase):
    def _start_server(self, handler_cls):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        # addCleanup 按后进先出执行：先停服务循环，再关套接字，避免收尾噪声。
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def _ok_handler(self, body, content_length=None):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                declared = len(body) if content_length is None else content_length
                self.send_response(200)
                self.send_header("Content-Length", str(declared))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args, **kwargs):
                pass

        return Handler

    def test_roundtrip_content_and_cleanup_on_exit(self):
        # 超过 256KB，覆盖分块写入路径。
        body = bytes(range(256)) * 3000
        url = self._start_server(self._ok_handler(body))
        with pr.fetch_to_temp(url, suffix_hint=".mp3") as tmp_path:
            self.assertTrue(os.path.isabs(tmp_path))
            self.assertTrue(tmp_path.endswith(".mp3"))
            self.assertTrue(os.path.isfile(tmp_path))
            with open(tmp_path, "rb") as handle:
                self.assertEqual(handle.read(), body)
        self.assertFalse(os.path.exists(tmp_path))

    def test_exception_inside_context_still_deletes(self):
        body = b"hello-avp"
        url = self._start_server(self._ok_handler(body))
        captured = {}
        with self.assertRaises(RuntimeError):
            with pr.fetch_to_temp(url) as tmp_path:
                captured["path"] = tmp_path
                self.assertTrue(os.path.isfile(tmp_path))
                raise RuntimeError("caller boom")
        self.assertFalse(os.path.exists(captured["path"]))

    def test_non_http_url_raises_value_error(self):
        with self.assertRaises(ValueError):
            with pr.fetch_to_temp("file:///tmp/a.mp3"):
                pass

    def test_content_length_mismatch_raises_io_error(self):
        body = b"short-body"
        url = self._start_server(self._ok_handler(body, content_length=len(body) + 5))
        with self.assertRaises(IOError):
            with pr.fetch_to_temp(url):
                pass

    def test_non_200_raises_io_error(self):
        class MissingHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_error(404)

            def log_message(self, *args, **kwargs):
                pass

        url = self._start_server(MissingHandler)
        with self.assertRaises(IOError):
            with pr.fetch_to_temp(url + "/missing.mp3"):
                pass


class SourceGateTests(unittest.TestCase):
    def test_module_source_has_no_banned_tokens(self):
        text = _MODULE_PATH.read_text(encoding="utf-8").lower()
        for token in _BANNED_TOKENS:
            self.assertNotIn(token, text, f"banned token present: {token!r}")

    def test_test_file_itself_has_no_banned_tokens(self):
        text = Path(__file__).read_text(encoding="utf-8").lower()
        for token in _BANNED_TOKENS:
            self.assertNotIn(token, text, f"banned token present in tests: {token!r}")

    def test_imports_only_stdlib_and_folder_paths(self):
        tree = ast.parse(_MODULE_PATH.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertIn("folder_paths", imported)
        allowed = set(sys.stdlib_module_names) | {"folder_paths"}
        self.assertLessEqual(imported, allowed, f"disallowed imports: {sorted(imported - allowed)}")


if __name__ == "__main__":
    unittest.main()
