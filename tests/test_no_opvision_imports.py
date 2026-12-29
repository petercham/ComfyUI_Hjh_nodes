"""P2-E 导入门禁：生产代码对上游 opvision 的直引归零终态固定。

扫描范围：仓库根下全部生产 ``*.py``，排除 ``tests/``、``.scratch/``、
``.workbuddy/``（tests 内保留上游对照 oracle 属预期；临时工作物不作门禁对象）。

三层判据：
1. AST 实检：``Import`` / ``ImportFrom`` 节点不得引用 ``custom_nodes.opvision``
   或 ``ops_vision``（任何子模块深度）。
2. 动态导入拦截：``__import__(...)`` / ``importlib.import_module(...)`` 的
   字符串常量实参不得含上述两根。
3. 文本提及审计：仅 COMMENT / STRING token 中的历史提及允许，但必须命中
   下方 ``ALLOWED_TEXTUAL_MENTIONS`` 白名单（按文件 + 片段登记并注明原因）；
   白名单条目过期（对应提及已消失）亦判失败，防止登记腐烂。

注释 / docstring 中的历史提及不构成导入，故第 1、2 层以 AST 为准，
第 3 层只做显式登记审计，不放行未登记的文本提及。

运行（自 ComfyUI 根用 python_embeded；本测试纯标准库，无需 torch）：
    ./python_embeded/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_no_opvision_imports -v
"""

import ast
import io
import tokenize
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]

BANNED_ROOTS = ("custom_nodes.opvision", "ops_vision")

EXCLUDED_DIRS = {"tests", ".scratch", ".workbuddy"}

# 文本提及白名单：（相对仓库根的 POSIX 路径，片段，原因）。
# 只允许出现在 COMMENT / STRING token 中；出现于真实代码即由第 1、2 层判失败。
ALLOWED_TEXTUAL_MENTIONS = [
    (
        "utils/image_loader.py",
        "收编自 custom_nodes.opvision",
        "本地 OpsResize 导入行尾注释，记录 OP-1 收编来源，非导入语句",
    ),
    (
        "utils/ops_math.py",
        "custom_nodes.opvision.Math",
        "类文档注释说明本地 OpsMath 与上游签名一致，非导入语句",
    ),
    (
        "utils/logger.py",
        '"ops_vision"',
        "已注释掉的历史硬编码 _PROJECT_ROOT，非有效代码",
    ),
]


def _matches_banned(module_name):
    """模块名是否命中禁引根（含子模块深度）。"""
    if not module_name:
        return False
    return any(
        module_name == root or module_name.startswith(root + ".")
        for root in BANNED_ROOTS
    )


def _contains_banned(text):
    return any(root in text for root in BANNED_ROOTS)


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
            if _matches_banned(node.module or ""):
                violations.append(
                    f"{rel_path}:{node.lineno}: from {node.module} import ..."
                )
            # 相对导入不可能指向 custom_nodes.opvision，此处仅校绝对形式。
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
    """返回 COMMENT / STRING token 中的禁引文本提及（(片段命中文本, 行号)）。"""
    mentions = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tokens:
            if tok.type in (tokenize.COMMENT, tokenize.STRING):
                if _contains_banned(tok.string):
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


class TestNoOpvisionImports(unittest.TestCase):
    def test_production_files_have_no_opvision_imports(self):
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
            "from custom_nodes.opvision import Resize": 1,
            "import ops_vision.api.resize": 1,
            "from ops_vision import Type": 1,
            "__import__('custom_nodes.opvision')": 1,
            "import importlib; importlib.import_module('ops_vision.api.format')": 1,
        }
        for snippet, expected in cases.items():
            with self.subTest(snippet=snippet):
                self.assertEqual(len(ast_violations(snippet, "<synthetic>")), expected)

    def test_gate_allows_local_bindings_and_comments(self):
        """自检：本地绑定与纯注释/docstring 提及不得误伤。"""
        ok_source = (
            "from .common_utils import OpsResize\n"
            "from .ops_type import OpsType\n"
            "# 历史提及 custom_nodes.opvision，非导入\n"
            '"""docstring 提及 ops_vision 非导入"""\n'
        )
        self.assertEqual(ast_violations(ok_source, "<synthetic>"), [])


if __name__ == "__main__":
    unittest.main()
