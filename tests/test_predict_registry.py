"""PU-2：predict/registry.py 惰性发现面测试。

口径（审计关口必改点 2）：
- registry 仅作发现与工厂加速面：惰性导入、缺依赖返回 None + warning
  不抛异常；配置本体留在子类。
- 不替换 model_nodes.py 三工厂；不被任何节点文件引用。
- 本文件只验发现 / 降级行为，不验 runtime 推理（权重 BLOCKED）。

运行（自 ComfyUI 根用 python_embeded）::

    ./python_embeded/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_predict_registry -v
"""

import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

_COMFY_ROOT = Path(__file__).resolve().parents[3]
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))

from custom_nodes.ComfyUI_Hjh_nodes.predict import registry  # noqa: E402
from custom_nodes.ComfyUI_Hjh_nodes.predict import bg_remove  # noqa: E402
from custom_nodes.ComfyUI_Hjh_nodes.predict.bg_remove import RemoveBackground  # noqa: E402
from custom_nodes.ComfyUI_Hjh_nodes.predict.face_parsing import FaceParsing  # noqa: E402
from custom_nodes.ComfyUI_Hjh_nodes.predict.gender_age_analyzer import GA_Analyzer  # noqa: E402

_PKG_DIR = Path(__file__).resolve().parents[1]


class TestRegistrySpecs(unittest.TestCase):
    def test_keys_aligned_with_node_return_types(self):
        self.assertEqual(set(registry.BACKEND_SPECS), {"REMBG", "VITSeg", "VITCLS"})

    def test_entry_shape_no_config_body(self):
        for key, spec in registry.BACKEND_SPECS.items():
            self.assertEqual(set(spec), {"module", "attr", "deps", "factory"}, key)
            self.assertTrue(callable(spec["factory"]), key)
            # 配置本体（predict_config 等）不得搬入注册表
            self.assertNotIn("predict_config", spec, key)

    def test_config_stays_in_subclasses(self):
        self.assertIn("source", RemoveBackground.predict_config)
        self.assertIn("source", FaceParsing.predict_config)
        self.assertIn("source", GA_Analyzer.predict_config)


class TestRegistryDiscovery(unittest.TestCase):
    def test_get_backend_resolves_all_three(self):
        self.assertIs(registry.get_backend("REMBG"), RemoveBackground)
        self.assertIs(registry.get_backend("VITSeg"), FaceParsing)
        self.assertIs(registry.get_backend("VITCLS"), GA_Analyzer)

    def test_unknown_key_returns_none_without_raising(self):
        self.assertIsNone(registry.get_backend("NOPE"))
        self.assertFalse(registry.is_available("NOPE"))

    def test_available_keys_and_discover(self):
        self.assertEqual(
            set(registry.available_keys()), {"REMBG", "VITSeg", "VITCLS"}
        )
        found = registry.discover()
        self.assertEqual(set(found), {"REMBG", "VITSeg", "VITCLS"})
        self.assertIs(found["REMBG"], RemoveBackground)
        self.assertIs(found["VITCLS"], GA_Analyzer)

    def test_missing_dep_degrades_to_none(self):
        real_find_spec = importlib.util.find_spec

        def fake_find_spec(name, *args, **kwargs):
            if name in ("transformers", "torch"):
                return None
            return real_find_spec(name, *args, **kwargs)

        with mock.patch.object(importlib.util, "find_spec", side_effect=fake_find_spec):
            self.assertIsNone(registry.get_backend("VITSeg"))
            self.assertFalse(registry.is_available("VITSeg"))
            self.assertNotIn("VITSeg", registry.available_keys())
            self.assertIsNone(registry.create("VITCLS", "g", "a", "cpu"))
            # onnxruntime 未被屏蔽，REMBG 仍可发现
            self.assertIs(registry.get_backend("REMBG"), RemoveBackground)

    def test_top_level_imports_are_lazy_only(self):
        source = (_PKG_DIR / "predict" / "registry.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        top_level_modules = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_level_modules.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level_modules.add(node.module.split(".")[0])
        self.assertTrue(
            top_level_modules.isdisjoint({"onnxruntime", "transformers", "torch", "cv2"}),
            f"顶层不应导入重型推理依赖，实测: {sorted(top_level_modules)}",
        )

    def test_no_node_file_references_registry(self):
        for name in (
            "image_nodes.py",
            "segment_nodes.py",
            "face_nodes.py",
            "model_nodes.py",
        ):
            text = (_PKG_DIR / name).read_text(encoding="utf-8")
            self.assertNotIn("predict.registry", text, name)
            self.assertNotIn("from .predict import registry", text, name)
            self.assertNotIn("import registry", text, name)


class _FakeOrtInput:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class _FakeOrtSession:
    def get_inputs(self):
        return [_FakeOrtInput("input", [1, 3, 320, 320])]

    def get_outputs(self):
        return [SimpleNamespace(name="output")]

    def run(self, output_names, inputs):
        return [np.zeros((1, 1, 2, 2), dtype=np.float32)]


class TestRegistryCreate(unittest.TestCase):
    def test_create_rembg_constructs_via_factory(self):
        fake_ort = SimpleNamespace(InferenceSession=lambda *a, **k: _FakeOrtSession())
        with mock.patch.object(bg_remove, "onnxruntime", fake_ort):
            model = registry.create(
                "REMBG", "models/u2net.onnx", provider="CPUExecutionProvider"
            )
        self.assertIsInstance(model, RemoveBackground)
        self.assertEqual(model.input_size, (320, 320))

    def test_create_unknown_key_raises_keyerror(self):
        with self.assertRaises(KeyError) as ctx:
            registry.create("NOPE")
        self.assertEqual(ctx.exception.args[0], "NOPE")

    def test_create_does_not_replace_factories(self):
        # 三工厂仍是 model_nodes 内的惰性直构路径（AST 结构核查，非源文本匹配）：
        # 各 load 方法体内唯一后端构造 Call 位于 _cached_load(...) 的 lambda
        # builder 内、参数按位置顺序全等，且不经 registry.create 转手。
        tree = ast.parse((_PKG_DIR / "model_nodes.py").read_text(encoding="utf-8"))
        class_defs = {
            node.name: node for node in tree.body if isinstance(node, ast.ClassDef)
        }

        def find_load(class_name):
            self.assertIn(class_name, class_defs, f"缺少工厂类 {class_name}")
            loads = [
                node
                for node in class_defs[class_name].body
                if isinstance(node, ast.FunctionDef) and node.name == "load"
            ]
            self.assertEqual(len(loads), 1, f"{class_name} 应有唯一 load 方法")
            return loads[0]

        def backend_calls_in(scope, backend_name):
            return [
                node
                for node in ast.walk(scope)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == backend_name
            ]

        def assert_no_registry_create(load, class_name):
            for node in ast.walk(load):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "create"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "registry"
                ):
                    self.fail(f"{class_name}.load 不得经 registry.create 构造后端")

        factories = (
            ("FaceParsingModel", "FaceParsing", ["models_dir", "device"]),
            (
                "GenderAgeModel",
                "GA_Analyzer",
                ["gender_models_dir", "age_models_dir", "device"],
            ),
            ("RembgONNXModel", "RemoveBackground", ["rembg_model", "provider", "device"]),
        )
        for class_name, backend_name, expected_args in factories:
            with self.subTest(factory=class_name):
                load = find_load(class_name)
                assert_no_registry_create(load, class_name)

                cached_calls = [
                    node
                    for node in ast.walk(load)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "_cached_load"
                ]
                self.assertEqual(
                    len(cached_calls),
                    1,
                    f"{class_name}.load 应有唯一 _cached_load 调用",
                )
                self.assertGreaterEqual(
                    len(cached_calls[0].args),
                    3,
                    f"{class_name}.load 的 _cached_load 应带 builder 实参",
                )
                builder = cached_calls[0].args[2]
                self.assertIsInstance(
                    builder,
                    ast.Lambda,
                    f"{class_name}.load 的 _cached_load 第三实参应为 lambda builder",
                )

                builder_calls = backend_calls_in(builder, backend_name)
                self.assertEqual(
                    len(builder_calls),
                    1,
                    f"{class_name}.load 的 lambda builder 内应唯一直构 {backend_name}",
                )
                # 构造点不得落在 builder 之外（如直接 return 直构绕过缓存）
                self.assertEqual(
                    len(backend_calls_in(load, backend_name)),
                    1,
                    f"{class_name}.load 内 {backend_name} 构造点应唯一且在 builder 内",
                )

                call = builder_calls[0]
                self.assertTrue(
                    all(isinstance(arg, ast.Name) for arg in call.args),
                    f"{class_name}.load 直构 {backend_name} 的参数应均为变量名",
                )
                self.assertEqual(
                    [arg.id for arg in call.args],
                    expected_args,
                    f"{class_name}.load 直构 {backend_name} 的参数须按位置顺序全等",
                )
                self.assertEqual(
                    call.keywords,
                    [],
                    f"{class_name}.load 直构 {backend_name} 不应改用关键字传参",
                )

        # RembgONNXModel.load 保留函数级惰性导入（只查 Call 会丢失这一半意图）
        rembg_load = find_load("RembgONNXModel")
        lazy_imports = [
            node
            for node in rembg_load.body
            if isinstance(node, ast.ImportFrom)
            and node.level == 1
            and node.module == "predict.bg_remove"
            and any(alias.name == "RemoveBackground" for alias in node.names)
        ]
        self.assertEqual(
            len(lazy_imports),
            1,
            "RembgONNXModel.load 应保留函数级惰性导入 "
            "from .predict.bg_remove import RemoveBackground",
        )


if __name__ == "__main__":
    unittest.main()
