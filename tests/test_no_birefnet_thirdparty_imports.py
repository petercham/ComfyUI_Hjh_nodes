"""BR-4 导入门禁：生产代码对上游 ``ComfyUI_BiRefNet_ll`` 的直引归零终态固定。

仿 ``tests/test_no_opvision_imports.py`` 三层判据：

1. AST 实检：生产 ``*.py``（排除 ``tests/``、``.scratch/``、``.workbuddy/``、
   ``.collab/``）中任何 ``Import`` / ``ImportFrom`` 节点不得引用
   ``custom_nodes.ComfyUI_BiRefNet_ll``（含子模块深度）；动态导入
   ``__import__(...)`` / ``importlib.import_module(...)`` 的字符串常量实参
   亦不得含该根。
2. 动态拦截：子进程预置 ``sys.modules["custom_nodes.ComfyUI_BiRefNet_ll"] = None``
   阻止上游包导入后，``import custom_nodes.ComfyUI_Hjh_nodes`` 仍成功、核心域
   节点仍在，且无任何上游子模块被拉入 ``sys.modules``。自 BR-2/BR-3 起六个
   BiRefNet 节点由本仓 ``predict.birefnet`` 提供，故屏蔽上游不得使六键缺席
   （旧派发口径「屏蔽上游→六键降级缺席」系注册源仍在上游包时的表述，已被
   本地后端吸收取代）；正确不变量是六键（在场时）的类来源一律为
   ``custom_nodes.ComfyUI_Hjh_nodes.predict.birefnet.*``。
3. 文本提及审计：仅 COMMENT / STRING token 中的历史提及允许，且必须命中下方
   ``ALLOWED_TEXTUAL_MENTIONS`` 白名单（按文件 + 片段登记并注明原因）；白名单
   条目过期（对应提及已消失）亦判失败，防止登记腐烂。非 ``.py`` 提及（根目录
   ``THIRD-PARTY-NOTICES.md``、``.collab/`` / ``.scratch/`` 过程件）不在扫描
   范围内，由第 3 层之外的存在性断言与排除目录口径兜底。

运行（自 ComfyUI 根用 python_embeded；纯标准库，无需 torch）::

    ./python_embeded/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_no_birefnet_thirdparty_imports -v
"""

import ast
import io
import json
import subprocess
import sys
import tokenize
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = Path(__file__).resolve().parents[3]

BANNED_ROOT = "custom_nodes.ComfyUI_BiRefNet_ll"

EXCLUDED_DIRS = {"tests", ".scratch", ".workbuddy", ".collab"}

BIREFNET_KEYS = (
    "AutoDownloadBiRefNetModel",
    "LoadRembgByBiRefNetModel",
    "GetMaskByBiRefNet",
    "BlurFusionForegroundEstimation",
    "RembgByBiRefNetAdvanced",
    "RembgByBiRefNet",
)

# 文本提及白名单：（相对仓库根的 POSIX 路径，片段，原因）。
# 只允许出现在 COMMENT / STRING token 中；出现于真实代码即由第 1、2 层判失败。
# 全部条目均为吸收文件首行 SPDX 归属头注（BR-1/BR-2 搬运规范），非导入语句。
_SPDX_FRAGMENT = "adapted from ComfyUI_BiRefNet_ll v1.1.4"
_SPDX_REASON = "吸收文件首行 SPDX 归属头注（© 2024 lldacing, MIT），记录来源，非导入语句"
ALLOWED_TEXTUAL_MENTIONS = [
    ("predict/birefnet/config.py", _SPDX_FRAGMENT, _SPDX_REASON),
    ("predict/birefnet/util.py", _SPDX_FRAGMENT, _SPDX_REASON),
    ("predict/birefnet/dataset_const.py", _SPDX_FRAGMENT, _SPDX_REASON),
    ("predict/birefnet/nodes.py", _SPDX_FRAGMENT, _SPDX_REASON),
    ("predict/birefnet/models/birefnet.py", _SPDX_FRAGMENT, _SPDX_REASON),
    ("predict/birefnet/models/backbones/pvt_v2.py", _SPDX_FRAGMENT, _SPDX_REASON),
    ("predict/birefnet/models/backbones/build_backbone.py", _SPDX_FRAGMENT, _SPDX_REASON),
    ("predict/birefnet/models/backbones/swin_v1.py", _SPDX_FRAGMENT, _SPDX_REASON),
    ("predict/birefnet/models/modules/aspp.py", _SPDX_FRAGMENT, _SPDX_REASON),
    ("predict/birefnet/models/modules/decoder_blocks.py", _SPDX_FRAGMENT, _SPDX_REASON),
    ("predict/birefnet/models/modules/lateral_blocks.py", _SPDX_FRAGMENT, _SPDX_REASON),
    ("predict/birefnet/models/modules/deform_conv.py", _SPDX_FRAGMENT, _SPDX_REASON),
    ("predict/birefnet/models/modules/utils.py", _SPDX_FRAGMENT, _SPDX_REASON),
    ("predict/birefnet/models/refinement/refiner.py", _SPDX_FRAGMENT, _SPDX_REASON),
    ("predict/birefnet/models/refinement/stem_layer.py", _SPDX_FRAGMENT, _SPDX_REASON),
]


def _matches_banned(module_name):
    """模块名是否命中禁引根（含子模块深度）。"""
    if not module_name:
        return False
    return module_name == BANNED_ROOT or module_name.startswith(BANNED_ROOT + ".")


def _contains_banned(text):
    return BANNED_ROOT in text


# 文本提及审计用短名：SPDX 头注只写包名 ``ComfyUI_BiRefNet_ll``（无
# ``custom_nodes.`` 前缀）；AST / 动态导入层仍以完整模块根判定。
_TEXTUAL_NEEDLE = "ComfyUI_BiRefNet_ll"


def ast_violations(source, rel_path):
    """返回 AST 层违规清单（字符串），空列表表示通过。"""
    violations = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"{rel_path}: 无法解析（SyntaxError: {exc}）"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _matches_banned(alias.name):
                    violations.append(
                        f"{rel_path}:{node.lineno}: import {alias.name}"
                    )
        elif isinstance(node, ast.ImportFrom):
            # 相对导入（level > 0）不可能指向 custom_nodes.*，仅校绝对形式。
            if node.level == 0 and _matches_banned(node.module or ""):
                violations.append(
                    f"{rel_path}:{node.lineno}: from {node.module} import ..."
                )
        elif isinstance(node, ast.Call):
            func = node.func
            is_dynamic = (
                isinstance(func, ast.Name) and func.id == "__import__"
            ) or (
                isinstance(func, ast.Attribute) and func.attr == "import_module"
            )
            if is_dynamic and node.args and isinstance(node.args[0], ast.Constant) \
                    and isinstance(node.args[0].value, str) \
                    and _contains_banned(node.args[0].value):
                violations.append(
                    f"{rel_path}:{node.lineno}: 动态导入 {node.args[0].value!r}"
                )
    return violations


def textual_mentions(source, rel_path):
    """返回 COMMENT / STRING token 中的禁引文本提及（(命中文本, 行号)）。"""
    mentions = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tokens:
            if tok.type in (tokenize.COMMENT, tokenize.STRING):
                if _TEXTUAL_NEEDLE in tok.string:
                    mentions.append((tok.string, tok.start[0]))
    except (tokenize.TokenError, SyntaxError, IndentationError):
        # 解析失败已由 AST 层报出；此处不重复判错。
        pass
    return mentions


def production_py_files(root=_REPO_ROOT):
    files = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if any(part in EXCLUDED_DIRS or part == "__pycache__" for part in rel.parts[:-1]):
            continue
        files.append(path)
    return files


_CHILD_TEMPLATE = (
    "import json, sys\n"
    "sys.path.insert(0, @@ROOT@@)\n"
    "# 预置 None 阻止上游包及其子模块导入（import 即抛 ModuleNotFoundError）。\n"
    "sys.modules['custom_nodes.ComfyUI_BiRefNet_ll'] = None\n"
    "try:\n"
    "    import custom_nodes.ComfyUI_Hjh_nodes as m\n"
    "except ImportError as e:\n"
    "    print('IMPORT_FAILED ' + type(e).__name__ + ': ' + str(e))\n"
    "    sys.exit(3)\n"
    "print('RESULT_JSON:' + json.dumps({\n"
    "    'count': len(m.NODE_CLASS_MAPPINGS),\n"
    "    'birefnet': {k: (getattr(m.NODE_CLASS_MAPPINGS[k], '__module__', None)\n"
    "                     if k in m.NODE_CLASS_MAPPINGS else None)\n"
    "                 for k in @@KEYS@@},\n"
    "    'core_reps': {d: (k in m.NODE_CLASS_MAPPINGS)\n"
    "                  for d, k in @@REPS@@.items()},\n"
    # 排除 None 哨兵本身：只认真正加载成功的上游模块对象。\n"
    "    'upstream_loaded': any(\n"
    "        (name == 'custom_nodes.ComfyUI_BiRefNet_ll'\n"
    "         or name.startswith('custom_nodes.ComfyUI_BiRefNet_ll.'))\n"
    "        and sys.modules[name] is not None\n"
    "        for name in sys.modules),\n"
    "}))\n"
)
_CHILD_SRC = (
    _CHILD_TEMPLATE
    .replace("@@ROOT@@", repr(str(COMFY_ROOT)))
    .replace("@@KEYS@@", repr(list(BIREFNET_KEYS)))
    .replace("@@REPS@@", repr({
        "audio": "HjhLoadAudio",
        "video": "HjhLoadVideo",
        "crop": "BatchUncrop",
        "image": "HjhLoadImage",
        "logic": "ValsSum",
        "util": "FitStraightEdge",
        "workflow": "BBox",
    }))
)


def _run_blocked_upstream():
    """新子进程屏蔽上游包后导入本仓，返回 CompletedProcess。"""
    return subprocess.run(
        [sys.executable, "-c", _CHILD_SRC],
        cwd=str(COMFY_ROOT), capture_output=True, text=True,
        timeout=300, check=False,
    )


class TestNoBiRefNetThirdpartyImports(unittest.TestCase):
    def test_production_files_have_no_upstream_imports(self):
        files = production_py_files()
        self.assertGreater(len(files), 0, "未发现任何生产 *.py，扫描范围可能配置错误")
        all_violations = []
        for path in files:
            rel = path.relative_to(_REPO_ROOT).as_posix()
            with self.subTest(file=rel):
                source = path.read_text(encoding="utf-8", errors="replace")
                found = ast_violations(source, rel)
                if found:
                    all_violations.extend(found)
                self.assertEqual(found, [], f"发现上游直引：{found}")
        self.assertEqual(all_violations, [], f"共 {len(all_violations)} 处违规")

    def test_textual_mentions_are_whitelisted(self):
        matched_entries = set()
        unexpected = []
        for path in production_py_files():
            rel = path.relative_to(_REPO_ROOT).as_posix()
            source = path.read_text(encoding="utf-8", errors="replace")
            for text, lineno in textual_mentions(source, rel):
                hit = False
                for idx, (entry_rel, fragment, _reason) in enumerate(ALLOWED_TEXTUAL_MENTIONS):
                    if entry_rel == rel and fragment in text:
                        matched_entries.add(idx)
                        hit = True
                if not hit:
                    unexpected.append(f"{rel}:{lineno}: 未登记的文本提及 {text[:80]!r}")
        self.assertEqual(unexpected, [], f"存在未登记文本提及：{unexpected}")
        stale = [
            ALLOWED_TEXTUAL_MENTIONS[i]
            for i in range(len(ALLOWED_TEXTUAL_MENTIONS))
            if i not in matched_entries
        ]
        self.assertEqual(stale, [], f"白名单条目已过期（对应提及消失），请清理：{stale}")

    def test_gate_catches_synthetic_violations(self):
        """自检：门禁对典型违规形态必须咬合，防止空转放行。"""
        cases = {
            "from custom_nodes.ComfyUI_BiRefNet_ll.birefnetNode import RembgByBiRefNet": 1,
            "import custom_nodes.ComfyUI_BiRefNet_ll": 1,
            "import custom_nodes.ComfyUI_BiRefNet_ll.birefnetNode": 1,
            "__import__('custom_nodes.ComfyUI_BiRefNet_ll')": 1,
            "import importlib; importlib.import_module('custom_nodes.ComfyUI_BiRefNet_ll.birefnetNode')": 1,
        }
        for snippet, expected in cases.items():
            with self.subTest(snippet=snippet):
                self.assertEqual(len(ast_violations(snippet, "<synthetic>")), expected)

    def test_gate_allows_local_bindings_and_comments(self):
        """自检：本地绑定与纯注释/docstring 提及不得误伤。"""
        ok_source = (
            "from .predict.birefnet.nodes import RembgByBiRefNet\n"
            "# 历史提及 custom_nodes.ComfyUI_BiRefNet_ll，非导入\n"
            '"""docstring 提及 ComfyUI_BiRefNet_ll 非导入"""\n'
        )
        self.assertEqual(ast_violations(ok_source, "<synthetic>"), [])

    def test_third_party_notices_registered(self):
        """非 .py 提及的唯一正式落点：根目录 THIRD-PARTY-NOTICES.md 登记在册。"""
        notices = _REPO_ROOT / "THIRD-PARTY-NOTICES.md"
        self.assertTrue(notices.is_file(), "根目录缺少 THIRD-PARTY-NOTICES.md")
        self.assertIn("ComfyUI_BiRefNet_ll", notices.read_text(encoding="utf-8"))

    def test_blocking_upstream_does_not_break_package(self):
        """动态拦截：屏蔽上游包后整包可导入、核心域在场、上游零加载。"""
        proc = _run_blocked_upstream()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        result = None
        for line in (proc.stdout + "\n" + proc.stderr).splitlines():
            if line.startswith("RESULT_JSON:"):
                result = json.loads(line[len("RESULT_JSON:"):])
        self.assertIsNotNone(result, f"子进程未输出 RESULT_JSON\n{proc.stdout}\n{proc.stderr}")

        self.assertFalse(result["upstream_loaded"], "上游包被意外拉入 sys.modules")
        self.assertTrue(all(result["core_reps"].values()), result["core_reps"])

        # 六键来源一律为本仓 predict.birefnet；依赖缺失环境下允许整体缺席
        # （降级态由 test_birefnet_degraded_smoke 专门核验）。
        present = {k: v for k, v in result["birefnet"].items() if v is not None}
        for key, module in present.items():
            self.assertTrue(
                module.startswith("custom_nodes.ComfyUI_Hjh_nodes.predict.birefnet"),
                f"{key} 的类来源非本仓后端：{module}",
            )
        import importlib.util
        deps_ready = all(
            importlib.util.find_spec(m) is not None
            for m in ("timm", "einops", "kornia", "huggingface_hub")
        )
        if deps_ready:
            self.assertEqual(
                set(present), set(BIREFNET_KEYS),
                "推理链依赖齐备时屏蔽上游不应使任何 BiRefNet 键缺席",
            )


if __name__ == "__main__":
    unittest.main()
