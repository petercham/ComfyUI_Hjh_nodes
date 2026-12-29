"""DEP-REG 按域降级注册：屏蔽重依赖的隔离实测（子进程）。

每个用例开新子进程，以 ``sys.modules[x] = None`` 屏蔽一个顶层重库后
导入包，断言六个正式节点与可选域的在场/缺席、计数与日志警告。
仅在 ComfyUI 根下 embedded python 运行::

    python_embeded/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_dep_reg_degradation

预期表（NG-0 注册收敛后子进程 RESULT_JSON 实跑核定，
缺席集合与计数一律按 ``147 - 缺席域条数`` 校验；BR-4 起可选域
新增 predict.birefnet 六个节点，全域在场基数由 139 变 145，各屏蔽
场景均不缺席 birefnet 域，故屏蔽计数较 BR-4 前各 +6；COPY-SYMMETRIC
起 CopyAudio / CopyVideo 两键入核心域 io_nodes，全域在场基数由 145
变 147，各屏蔽场景均不缺席这两键，故屏蔽计数各 +2；NG-0 将
CropBox/CropBoxList/FindMaxBox 三例由 face 字典移入 mask 字典，
域条数由 mask 16 / face 19 变为 mask 19 / face 16，全域总数不变）：

- 正常：全域在场；计数 147。
- 屏蔽 insightface：face、model 缺席（model 经 predict.face_analysis
  顶层导入 insightface）；segment、mask 在场；计数 147-16-14=117。
- 屏蔽 ultralytics：segment、model、face 缺席（face 跨域顶层导入
  segment_nodes）；mask 在场；计数 147-5-14-16=112。
- 屏蔽 skimage：mask、face、model 缺席。mask 经 mask_nodes 模块级
  skimage 导入；face 双重连带缺席——face_nodes 顶层直接从 mask_nodes
  导入 CropBox（:20）与 FindMaxIouMask/GaussianBlurMask（:277），且
  经 face_nodes→predict.face_predict 顶层 skimage 导入；model 亦缺席
  ——经 predict.face_analysis→insightface 内部 utils/face_align.py 的
  顶层 skimage 导入（第三方传递链，非本仓直引）。segment 在场；
  计数 147-19-16-14=98。（架构预测为 mask+face 缺席、计数 110；
  实测多缺 model 一域，按实测核定。）
- 屏蔽 onnxruntime：model、face 缺席（model_nodes 顶层导入
  onnxruntime；face 经 face_predict 顶层导入）；mask、segment 在场；
  计数 147-14-16=117。
"""

import ast
import json
import subprocess
import sys
import unittest
from pathlib import Path

COMFY_ROOT = Path(__file__).resolve().parents[3]
INIT_PY = Path(__file__).resolve().parents[1] / "__init__.py"

FORMAL_NODES = {
    "HjhLoadAudio": "HJH Load Audio",
    "HjhSaveAudio": "HJH Save Audio",
    "HjhLoadVideo": "HJH Load Video",
    "HjhSaveVideo": "HJH Save Video",
    "HjhLoadImage": "HJH Load Image",
    "HjhSaveImage": "HJH Save Image",
}
# 各域代表键：用单键在场/缺席判定整域（字典同处 try，整域一起进出）。
DOMAIN_REPS = {
    "audio": "HjhLoadAudio",
    "video": "HjhLoadVideo",
    "crop": "BatchUncrop",
    "image": "HjhLoadImage",
    "logic": "ValsSum",
    "util": "FitStraightEdge",
    "workflow": "BBox",
    "face": "FaceSwapper",
    "model": "SAMModel",
    "segment": "SegmentByYOLO",
    "mask": "MaskToBox",
}

_CHILD_TEMPLATE = (
    "import json, sys\n"
    "sys.path.insert(0, @@ROOT@@)\n"
    "blocked = sys.argv[1] if len(sys.argv) > 1 else None\n"
    "if blocked:\n"
    "    sys.modules[blocked] = None\n"
    "try:\n"
    "    import custom_nodes.ComfyUI_Hjh_nodes as m\n"
    "except ImportError as e:\n"
    "    print('IMPORT_FAILED ' + type(e).__name__ + ': ' + str(e))\n"
    "    sys.exit(3)\n"
    "print('RESULT_JSON:' + json.dumps({\n"
    "    'count': len(m.NODE_CLASS_MAPPINGS),\n"
    "    'formal': {k: m.NODE_DISPLAY_NAME_MAPPINGS.get(k)\n"
    "               for k in @@FORMAL@@},\n"
    "    'reps': {d: (k in m.NODE_CLASS_MAPPINGS)\n"
    "             for d, k in @@REPS@@.items()},\n"
    "}))\n"
)
_CHILD_SRC = (
    _CHILD_TEMPLATE
    .replace("@@ROOT@@", repr(str(COMFY_ROOT)))
    .replace("@@FORMAL@@", repr(list(FORMAL_NODES)))
    .replace("@@REPS@@", repr(DOMAIN_REPS))
)


def _run_blocked(blocked=None):
    """新子进程屏蔽 blocked 后导入包，返回 CompletedProcess。"""
    argv = [sys.executable, "-c", _CHILD_SRC]
    if blocked:
        argv.append(blocked)
    return subprocess.run(
        argv, cwd=str(COMFY_ROOT), capture_output=True, text=True,
        timeout=300, check=False,
    )


def _parse_result(proc):
    combined = proc.stdout + "\n" + proc.stderr
    for line in combined.splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):]), combined
    raise AssertionError(
        f"子进程未输出 RESULT_JSON（rc={proc.returncode}）\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")


class TestDegradationStructure(unittest.TestCase):
    """静态守卫：__init__.py 的降级结构本身符合票 §3.2。"""

    def test_static_structure(self):
        src = INIT_PY.read_text(encoding="utf-8")
        tree = ast.parse(src)

        # PRE-RED-1：守卫放宽仅限 _load_birefnet_nodes 辅助函数内的一处
        # except Exception；顶层可选域 try 的 ImportError 限定由下方
        # tree.body 循环检查兜底。
        funcs = [n for n in tree.body
                 if isinstance(n, ast.FunctionDef)
                 and n.name == "_load_birefnet_nodes"]
        self.assertEqual(len(funcs), 1)
        handlers = [h for node in ast.walk(funcs[0])
                    if isinstance(node, ast.Try) for h in node.handlers]
        self.assertEqual(len(handlers), 1)
        self.assertIsInstance(handlers[0].type, ast.Name)
        self.assertEqual(handlers[0].type.id, "Exception")
        self.assertIn("from pathlib import Path", src)
        # logger 导入须在第一个域星号导入之前（降级警告可用）。
        self.assertLess(
            src.index("from .utils.logger import logger"),
            src.index("from .io_nodes import *"))

        core, optional = [], []
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.level == 1 \
                    and node.module and node.module.endswith("_nodes") \
                    and any(a.name == "*" for a in node.names):
                core.append(node.module)
            elif isinstance(node, ast.Try):
                first = node.body[0]
                self.assertIsInstance(first, ast.ImportFrom)
                self.assertTrue(any(a.name == "*" for a in first.names))
                # 星号导入与字典字面量同处一个 try 内。
                self.assertTrue(
                    any(isinstance(s, ast.Assign) for s in node.body[1:]),
                    "可选域 try 内须有字典字面量赋值")
                self.assertEqual(len(node.handlers), 1)
                handler = node.handlers[0]
                self.assertIsInstance(handler.type, ast.Name)
                self.assertEqual(handler.type.id, "ImportError")
                optional.append(first.module)

        self.assertEqual(set(core), {
            "io_nodes", "crop_nodes", "image_nodes",
            "util_nodes", "logic_nodes", "workflow_nodes"})
        self.assertEqual(set(optional), {
            "mask_nodes", "segment_nodes", "model_nodes", "face_nodes"})


class TestNormalEnvironment(unittest.TestCase):
    def test_count_147_and_formal_names(self):
        proc = _run_blocked()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        result, _ = _parse_result(proc)
        self.assertEqual(result["count"], 147)
        self.assertEqual(result["formal"], FORMAL_NODES)
        self.assertTrue(all(result["reps"].values()), result["reps"])


class TestBlockInsightface(unittest.TestCase):
    def test_face_and_model_absent_rest_present(self):
        proc = _run_blocked("insightface")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        result, combined = _parse_result(proc)
        self.assertEqual(result["count"], 117)
        self.assertEqual(result["formal"], FORMAL_NODES)
        reps = result["reps"]
        self.assertFalse(reps["face"])
        self.assertFalse(reps["model"])
        for d in ("audio", "video", "crop", "image", "logic",
                  "util", "workflow", "segment", "mask"):
            self.assertTrue(reps[d], f"{d} 应在场")
        for domain in ("face_nodes", "model_nodes"):
            self.assertIn(f"ComfyUI_Hjh_nodes.{domain}", combined)
        self.assertIn("ModuleNotFoundError", combined)


class TestBlockUltralytics(unittest.TestCase):
    def test_segment_model_face_absent_mask_present(self):
        proc = _run_blocked("ultralytics")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        result, combined = _parse_result(proc)
        self.assertEqual(result["count"], 112)
        self.assertEqual(result["formal"], FORMAL_NODES)
        reps = result["reps"]
        for d in ("segment", "model", "face"):
            self.assertFalse(reps[d], f"{d} 应缺席")
        for d in ("audio", "video", "crop", "image", "logic",
                  "util", "workflow", "mask"):
            self.assertTrue(reps[d], f"{d} 应在场")
        for domain in ("segment_nodes", "model_nodes", "face_nodes"):
            self.assertIn(f"ComfyUI_Hjh_nodes.{domain}", combined)
        self.assertIn("ModuleNotFoundError", combined)


class TestBlockSkimageOnnxruntimeDegrades(unittest.TestCase):
    """DEP-YELLOW 后 skimage / onnxruntime 按域降级：rc=0、正式节点齐全。"""

    def _assert_degraded(self, blocked, expected_count, absent, present,
                         log_domains):
        proc = _run_blocked(blocked)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        result, combined = _parse_result(proc)
        self.assertEqual(result["count"], expected_count)
        self.assertEqual(result["formal"], FORMAL_NODES)
        reps = result["reps"]
        for d in absent:
            self.assertFalse(reps[d], f"{d} 应缺席")
        for d in present:
            self.assertTrue(reps[d], f"{d} 应在场")
        for domain in log_domains:
            self.assertIn(f"ComfyUI_Hjh_nodes.{domain}", combined)
        self.assertIn("ModuleNotFoundError", combined)

    def test_block_skimage_degrades_mask_face_model_absent(self):
        # 实测核定（NG-0 后 mask 19 / face 16）：147-19-16-14=98；segment 在场。
        self._assert_degraded(
            "skimage", 98,
            absent=("mask", "face", "model"),
            present=("audio", "video", "crop", "image", "logic",
                     "util", "workflow", "segment"),
            log_domains=("mask_nodes", "face_nodes", "model_nodes"))

    def test_block_onnxruntime_degrades_model_face_absent(self):
        # 实测核定（NG-0 后 face 16）：147-14(model)-16(face)=117；mask、segment 在场。
        self._assert_degraded(
            "onnxruntime", 117,
            absent=("model", "face"),
            present=("audio", "video", "crop", "image", "logic",
                     "util", "workflow", "segment", "mask"),
            log_domains=("model_nodes", "face_nodes"))


if __name__ == "__main__":
    unittest.main()
