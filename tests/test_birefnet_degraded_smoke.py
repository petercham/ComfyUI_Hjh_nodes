"""BR-4 降级冒烟：缺 BiRefNet 推理链依赖时仅六键缺席、整包照常可用。

每个用例开新子进程，以 ``sys.modules[x] = None`` 屏蔽一个推理链顶层依赖
后导入本仓，断言：导入不崩、核心七域代表键仍在场、BiRefNet 六键全部
缺席、总注册数恰比基线少 6（即只丢 BiRefNet 一个可选域）。屏蔽不真实
卸载任何东西——``None`` 哨兵只让本次子进程内的 ``import x`` 抛
``ModuleNotFoundError``。

实测分流（2026-12-28 python_embeded 探针）：

- ``timm`` / ``kornia``：仅 ``predict.birefnet`` 使用（``common_utils`` 的
  kornia 引用是 try/except 诊断打印），屏蔽后整包照常、只丢六键。
- ``einops``：宿主硬依赖——``comfy/utils.py:35`` 无条件导入 einops。
  屏蔽后整包导入在宿主帧失败，与本仓注册无关。故做双向断言：若宿主
  不再硬依赖则走降级断言；若仍硬依赖，则要求失败帧落在
  ``predict/birefnet`` 之外且报错点名该依赖。
- ``huggingface_hub``：宿主锚点 v0.50.0（``comfyui_version.py:3``）已
  解除硬依赖——宿主 ``comfy/`` 全树零命中 huggingface_hub，``logic_nodes
  → nodes`` 链不再拉 hidream_o1 的 huggingface_hub 链。屏蔽后 rc=0 走
  降级断言（仅 BiRefNet 六键缺席，model 域 transformers 消费惰性化后
  在场）；宿主回退到 v0.43.2 及更早（hidream_o1 链）时仍走 rc=3
  宿主帧分支，双向断言结构保留。

判据按当前环境自适应：若本机推理链依赖齐备，基线应含六键且计数为
``141 + 6``（DEP-REG 基线 141 + 本域 6）；若依赖缺失，基线即降级态，
屏蔽用例只断言计数不变、六键恒缺席（屏蔽已缺失依赖为 no-op）。

仅在 ComfyUI 根下 embedded python 运行::

    ./python_embeded/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_birefnet_degraded_smoke -v
"""

import importlib.util
import json
import subprocess
import sys
import unittest

from pathlib import Path

COMFY_ROOT = Path(__file__).resolve().parents[3]

BIREFNET_KEYS = (
    "AutoDownloadBiRefNetModel",
    "LoadRembgByBiRefNetModel",
    "GetMaskByBiRefNet",
    "BlurFusionForegroundEstimation",
    "RembgByBiRefNetAdvanced",
    "RembgByBiRefNet",
)

# 核心七域代表键：屏蔽 BiRefNet 依赖后必须全部在场。
CORE_REPS = {
    "audio": "HjhLoadAudio",
    "video": "HjhLoadVideo",
    "crop": "BatchUncrop",
    "image": "HjhLoadImage",
    "logic": "ValsSum",
    "util": "FitStraightEdge",
    "workflow": "BBox",
}

_CHILD_TEMPLATE = (
    "import json, sys, traceback\n"
    "sys.path.insert(0, @@ROOT@@)\n"
    "blocked = sys.argv[1] if len(sys.argv) > 1 else None\n"
    "if blocked:\n"
    "    sys.modules[blocked] = None\n"
    "try:\n"
    "    import custom_nodes.ComfyUI_Hjh_nodes as m\n"
    "except ImportError as e:\n"
    "    print('IMPORT_FAILED ' + type(e).__name__ + ': ' + str(e))\n"
    "    tb = traceback.extract_tb(sys.exc_info()[2])\n"
    "    print('FAILED_FRAME ' + (tb[-1].filename if tb else '?'))\n"
    "    sys.exit(3)\n"
    "print('RESULT_JSON:' + json.dumps({\n"
    "    'count': len(m.NODE_CLASS_MAPPINGS),\n"
    "    'birefnet_present': [k for k in @@KEYS@@ if k in m.NODE_CLASS_MAPPINGS],\n"
    "    'core_reps': {d: (k in m.NODE_CLASS_MAPPINGS)\n"
    "                  for d, k in @@REPS@@.items()},\n"
    "}))\n"
)
_CHILD_SRC = (
    _CHILD_TEMPLATE
    .replace("@@ROOT@@", repr(str(COMFY_ROOT)))
    .replace("@@KEYS@@", repr(list(BIREFNET_KEYS)))
    .replace("@@REPS@@", repr(CORE_REPS))
)


def _deps_available():
    return all(
        importlib.util.find_spec(m) is not None
        for m in ("timm", "einops", "kornia", "huggingface_hub")
    )


def _run(blocked=None):
    """新子进程屏蔽 blocked 后导入包，返回 CompletedProcess。"""
    argv = [sys.executable, "-c", _CHILD_SRC]
    if blocked:
        argv.append(blocked)
    return subprocess.run(
        argv, cwd=str(COMFY_ROOT), capture_output=True, text=True,
        timeout=300, check=False,
    )


def _parse_result(proc):
    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    raise AssertionError(
        f"子进程未输出 RESULT_JSON（rc={proc.returncode}）\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")


class TestBiRefNetDegradedSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 基线只跑一次：各屏蔽用例与之对比计数差。
        cls.baseline_proc = _run()
        if cls.baseline_proc.returncode != 0:
            raise AssertionError(
                "基线导入失败：\n" + cls.baseline_proc.stdout
                + cls.baseline_proc.stderr)
        cls.baseline = _parse_result(cls.baseline_proc)
        cls.baseline_has_six = set(cls.baseline["birefnet_present"]) == set(BIREFNET_KEYS)

    def test_baseline_registration(self):
        result = self.baseline
        self.assertTrue(all(result["core_reps"].values()), result["core_reps"])
        if _deps_available():
            self.assertEqual(set(result["birefnet_present"]), set(BIREFNET_KEYS),
                             "推理链依赖齐备时基线应注册全部六个 BiRefNet 节点")
            self.assertEqual(result["count"], 147,
                             "基线计数应为 DEP-REG 基线 141 + BiRefNet 六键 = 147")
        else:
            self.assertEqual(result["birefnet_present"], [],
                             "推理链依赖缺失时基线即降级态，六键应全部缺席")

    def _assert_blocked_degrades_only_birefnet(self, dep):
        proc = _run(dep)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        result = _parse_result(proc)
        # 核心七域不受影响。
        self.assertTrue(all(result["core_reps"].values()),
                        f"屏蔽 {dep} 后核心域不应缺席：{result['core_reps']}")
        # BiRefNet 六键全部缺席，且只丢这六个。
        self.assertEqual(result["birefnet_present"], [],
                         f"屏蔽 {dep} 后六键应全部缺席：{result['birefnet_present']}")
        if self.baseline_has_six:
            self.assertEqual(result["count"], self.baseline["count"] - 6,
                             f"屏蔽 {dep} 后计数应恰比基线少 6（仅 BiRefNet 域降级），"
                             f"基线={self.baseline['count']} 实测={result['count']}")
        else:
            self.assertEqual(result["count"], self.baseline["count"],
                             f"基线已降级时屏蔽 {dep} 应为 no-op，计数保持不变")

    def test_block_timm_degrades_only_birefnet(self):
        self._assert_blocked_degrades_only_birefnet("timm")

    def test_block_kornia_degrades_only_birefnet(self):
        self._assert_blocked_degrades_only_birefnet("kornia")

    def _assert_host_hard_dep_or_degrade(self, dep):
        """宿主硬依赖双向断言：整包能导入则走降级断言；导入失败须归因宿主。"""
        proc = _run(dep)
        if proc.returncode == 0:
            # 宿主不再硬依赖该包：与 timm/kornia 一样只丢 BiRefNet 域。
            result = _parse_result(proc)
            self.assertTrue(all(result["core_reps"].values()),
                            f"屏蔽 {dep} 后核心域不应缺席：{result['core_reps']}")
            self.assertEqual(result["birefnet_present"], [],
                             f"屏蔽 {dep} 后六键应全部缺席：{result['birefnet_present']}")
            if self.baseline_has_six:
                self.assertEqual(result["count"], self.baseline["count"] - 6,
                                 f"屏蔽 {dep} 后计数应恰比基线少 6")
            return
        # rc != 0：必须是宿主帧失败（comfy/* 等），且报错点名被屏蔽依赖；
        # 若失败帧落在 predict/birefnet 内，说明可选域注册未正确降级。
        self.assertEqual(proc.returncode, 3, proc.stdout + proc.stderr)
        combined = proc.stdout + "\n" + proc.stderr
        failed_frame = next(
            (line[len("FAILED_FRAME "):] for line in combined.splitlines()
             if line.startswith("FAILED_FRAME ")), "")
        self.assertIn(dep, combined, f"失败信息应点名被屏蔽依赖 {dep}")
        self.assertNotIn("predict/birefnet", failed_frame.replace("\\", "/"),
                         f"屏蔽 {dep} 的失败帧不得落在 predict/birefnet 内：{failed_frame}")

    def test_block_einops_host_hard_dep_or_degrades(self):
        self._assert_host_hard_dep_or_degrade("einops")

    def test_block_huggingface_hub_host_hard_dep_or_degrades(self):
        self._assert_host_hard_dep_or_degrade("huggingface_hub")


if __name__ == "__main__":
    unittest.main()
