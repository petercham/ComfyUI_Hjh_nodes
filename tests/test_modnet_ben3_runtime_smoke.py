"""MODNET-BEN3-SMOKE：MODNet / BEN3 真实 ONNX runtime 加载冒烟（票面
``.collab/architect/modnet-ben3-runtime-smoke-ticket.md``）。

状态登记（2026-12-29 更新）：BEN3 已获取并落位 NAS
``//NAS65A682/SD-Share/models/Rembg/ben3.onnx``（sha256 与官方校验值
一致）；MODNet 已于 2026-12-29 落位同目录
``modnet_photographic_portrait_matting.onnx``（取自 Xenova/modnet 的
fp32 ONNX 导出，源仓出处指向原作者 ZHKKKe/MODNet，Apache-2.0；文件
sha256 ``07c308cf...84df9`` 与 Hugging Face Xet 指针记录一致），设
环境变量冒烟实测 ``PASS 2 / BLOCKED 0 / FAIL 0``。该导出图输入维度为
动态符号名（``['batch_size', 3, 'height', 'width']``），``RemoveBackground``
已对非整数维度回退至 ``MODEL_SETTINGS["size"]``（512×512）。
冒烟第 4 步改用结构化合成刺激（r 沿 x、g 沿 y 线性渐变 + 亮色椭圆
blob），平坦对比块对 BEN3 响应过弱（mask_std 0.00583 < 阈值 0.01），
刺激加强不改阈值。本脚本在无权重环境下两用例均输出 BLOCKED 并以 skip 形式跳过（整脚本
退出码 0），判词三档分栏（PASS / BLOCKED / FAIL），BLOCKED 不计入
runtime 通过数；禁止以 ``MODEL_SETTINGS`` 配置表或 fake session 单测
冒充 runtime 通过。权重到位后同一脚本自动进入真实推理路径，无需改动。

结构与既有降级冒烟（``test_birefnet_degraded_smoke.py``）一致：每模型
开一个新子进程执行发现 + 推理，避免宿主依赖抖动污染收集期。子进程
只读探测：不下载、不联网、不写模型目录、不改生产代码。

权重发现口径（票面 §3.2）：① 环境变量 ``HJH_REMBG_MODELS_DIR``
（按 ``os.pathsep`` 分隔可列多目录）；② ``get_path("Rembg")`` 解析到的
目录列表。任一环节异常（如宿主未注册 ``Rembg`` 键直抛 KeyError）只
记入检索记录，仍按缺失处理。两个模型互不阻塞。

权重存在时的真实 runtime 路径（票面 §3.4，provider 固定
``CPUExecutionProvider``）：

1. ``RemoveBackground(path, provider="CPUExecutionProvider")`` 不抛异常，
   实例 ``mean`` / ``std`` 与 ``MODEL_SETTINGS[basename]`` 逐字段相等；
2. ``instance.input_size``（``(W, H)`` 序）与 ``MODEL_SETTINGS["size"]``
   一致——两模型均为正方形，正方形掩盖轴序，此盲区如实标注，不得声称
   验证了轴序；
3. 全白 uint8 合成图调 ``prepare``：shape ``(1, 3, H, W)``、dtype
   ``float32``，通道值等于 ``(1.0 - mean[c]) / std[c]``（容差 1e-5）；
4. 结构化合成图（r 沿 x、g 沿 y 线性渐变 + b=128 + 亮色椭圆 blob，
   numpy 网格确定性生成、无随机数）调 ``predict(prepare(img))``：返回 2D ndarray、
   shape 等于 ``(H, W)``、值域有限且在 ``[0, 1]`` 内、非恒定常数
   （max > min 且 std > 0.01）。注意 ``predict`` 内部 min-max 归一化使
   值域断言为弱证据，主判据是形状 + 有限性 + 非恒定。

任一环节真实失败（KeyError / 会话构造异常 / 形状不符）判 FAIL 并以
失败形式暴露，绝不降级为 BLOCKED。§3.4 第 5 条降级口径（未知文件名
KeyError、ORT 原始异常直通）由 ``test_predictor_base_l1_subclasses.py``
既有断言守护，本文件不重复造轮子。

运行（自 ComfyUI 根用 python_comfy_env）::

    ../../python_comfy_env/python.exe -m pytest \\
        custom_nodes/ComfyUI_Hjh_nodes/tests/test_modnet_ben3_runtime_smoke.py -v -s

    ../../python_comfy_env/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_modnet_ben3_runtime_smoke -v
"""

import json
import subprocess
import sys
import unittest
from pathlib import Path

COMFY_ROOT = Path(__file__).resolve().parents[3]

MODELS = (
    "modnet_photographic_portrait_matting.onnx",
    "ben3.onnx",
)

# 模块级判词登记：tearDownModule 据此打印三档汇总行。
_VERDICTS = {}

_CHILD_TEMPLATE = (
    "import json, os, sys, traceback\n"
    "sys.path.insert(0, @@ROOT@@)\n"
    "filename = @@FILENAME@@\n"
    "searched = []\n"
    "env_dir = os.environ.get('HJH_REMBG_MODELS_DIR')\n"
    "if env_dir:\n"
    "    for d in env_dir.split(os.pathsep):\n"
    "        if d:\n"
    "            searched.append(d)\n"
    "try:\n"
    "    from custom_nodes.ComfyUI_Hjh_nodes.utils.path_utils import get_path\n"
    "    for d in (get_path('Rembg') or []):\n"
    "        searched.append(d)\n"
    "except Exception as e:\n"
    "    print('DISCOVERY_NOTE: get_path(Rembg) unavailable: %s: %s' % (type(e).__name__, e))\n"
    "seen, ordered = set(), []\n"
    "for d in searched:\n"
    "    if d not in seen:\n"
    "        seen.add(d); ordered.append(d)\n"
    "searched = ordered\n"
    "found = None\n"
    "for d in searched:\n"
    "    cand = os.path.join(d, filename)\n"
    "    if os.path.isfile(cand):\n"
    "        found = cand; break\n"
    "if not found:\n"
    "    msg = ('BLOCKED: %s 未在 %s 找到——runtime 冒烟未执行，不得记为通过'\n"
    "           % (filename, searched if searched else '(无可用检索目录)'))\n"
    "    print(msg, flush=True)\n"
    "    print('RESULT_JSON:' + json.dumps({'verdict': 'BLOCKED', 'filename': filename,\n"
    "          'searched': searched, 'path': None}), flush=True)\n"
    "    sys.exit(0)\n"
    "try:\n"
    "    import numpy as np\n"
    "    from custom_nodes.ComfyUI_Hjh_nodes.predict.bg_remove import MODEL_SETTINGS, RemoveBackground\n"
    "    settings = MODEL_SETTINGS[filename]\n"
    "    inst = RemoveBackground(found, provider='CPUExecutionProvider')\n"
    "    checks = {}\n"
    "    checks['mean_matches_settings'] = tuple(inst.mean) == tuple(settings['mean'])\n"
    "    checks['std_matches_settings'] = tuple(inst.std) == tuple(settings['std'])\n"
    "    checks['input_size_matches_settings'] = tuple(inst.input_size) == tuple(settings['size'])\n"
    "    w, h = int(inst.input_size[0]), int(inst.input_size[1])\n"
    "    white = np.full((h, w, 3), 255, dtype=np.uint8)\n"
    "    prep = inst.prepare(white)\n"
    "    checks['prepare_shape'] = tuple(prep.shape) == (1, 3, h, w)\n"
    "    checks['prepare_dtype_float32'] = prep.dtype == np.float32\n"
    "    checks['prepare_white_normalization'] = all(\n"
    "        np.allclose(prep[0, c], (1.0 - settings['mean'][c]) / settings['std'][c], atol=1e-5)\n"
    "        for c in range(3))\n"
    "    xs = np.linspace(0, 255, w, dtype=np.float64)\n"
    "    ys = np.linspace(0, 255, h, dtype=np.float64)\n"
    "    contrast = np.empty((h, w, 3), dtype=np.uint8)\n"
    "    contrast[:, :, 0] = np.broadcast_to(xs[None, :], (h, w)).astype(np.uint8)\n"
    "    contrast[:, :, 1] = np.broadcast_to(ys[:, None], (h, w)).astype(np.uint8)\n"
    "    contrast[:, :, 2] = 128\n"
    "    yy, xx = np.mgrid[0:h, 0:w]\n"
    "    blob = ((xx - 0.35 * w) / (0.30 * w)) ** 2 + ((yy - 0.45 * h) / (0.25 * h)) ** 2 <= 1.0\n"
    "    contrast[blob] = np.array([255, 240, 200], dtype=np.uint8)\n"
    "    mask = inst.predict(inst.prepare(contrast))\n"
    "    checks['mask_ndim_2d'] = mask.ndim == 2\n"
    "    checks['mask_shape'] = tuple(mask.shape) == (h, w)\n"
    "    checks['mask_finite'] = bool(np.all(np.isfinite(mask)))\n"
    "    checks['mask_range_0_1'] = bool(float(mask.min()) >= 0.0 and float(mask.max()) <= 1.0)\n"
    "    checks['mask_non_constant'] = bool(float(mask.max()) > float(mask.min()))\n"
    "    checks['mask_std_gt_001'] = bool(float(np.std(mask)) > 0.01)\n"
    "    details = {'input_size': list(inst.input_size), 'settings_size': list(settings['size']),\n"
    "               'square_axis_blind_spot': bool(int(inst.input_size[0]) == int(inst.input_size[1])),\n"
    "               'mask_min': float(mask.min()), 'mask_max': float(mask.max()),\n"
    "               'mask_std': float(np.std(mask)), 'checks': checks}\n"
    "    if all(checks.values()):\n"
    "        print('RESULT_JSON:' + json.dumps({'verdict': 'PASS', 'filename': filename,\n"
    "              'path': found, 'searched': searched, **details}), flush=True)\n"
    "        sys.exit(0)\n"
    "    print('FAIL: %s runtime checks failed: %s' % (filename, checks), flush=True)\n"
    "    print('RESULT_JSON:' + json.dumps({'verdict': 'FAIL', 'filename': filename,\n"
    "          'path': found, 'searched': searched, **details}), flush=True)\n"
    "    sys.exit(1)\n"
    "except Exception:\n"
    "    traceback.print_exc()\n"
    "    print('RESULT_JSON:' + json.dumps({'verdict': 'FAIL', 'filename': filename,\n"
    "          'path': found, 'searched': searched, 'error': traceback.format_exc()}), flush=True)\n"
    "    sys.exit(1)\n"
)


def _child_src(filename):
    return _CHILD_TEMPLATE.replace("@@ROOT@@", repr(str(COMFY_ROOT))).replace(
        "@@FILENAME@@", repr(filename))


def _run(filename):
    """新子进程对单模型做发现 + （权重存在时）真实 runtime 冒烟。"""
    return subprocess.run(
        [sys.executable, "-c", _child_src(filename)],
        cwd=str(COMFY_ROOT), capture_output=True, text=True,
        timeout=600, check=False,
    )


def _parse_result(proc):
    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    raise AssertionError(
        f"子进程未输出 RESULT_JSON（rc={proc.returncode}）\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")


class TestModnetBen3RuntimeSmoke(unittest.TestCase):
    def _assert_model(self, filename):
        proc = _run(filename)
        try:
            result = _parse_result(proc)
        except AssertionError:
            _VERDICTS[filename] = "FAIL"
            raise
        verdict = result.get("verdict")
        _VERDICTS[filename] = verdict
        print(f"MODNET-BEN3-SMOKE {filename}: {verdict}", flush=True)
        if verdict == "BLOCKED":
            # 权重未到位：合法中止登记，skip 形式跳过，退出码仍为 0。
            self.skipTest(
                "BLOCKED: %s 未在 %s 找到——runtime 冒烟未执行，不得记为通过"
                % (filename, result.get("searched") or "(无可用检索目录)"))
        if verdict != "PASS":
            # 权重到位但断言失败：FAIL 必须以失败形式暴露，不得降级为 BLOCKED。
            self.fail(
                f"{filename} runtime 冒烟 FAIL（rc={proc.returncode}）\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        failed = [k for k, v in result.get("checks", {}).items() if not v]
        self.assertEqual(failed, [], f"{filename} 断言未全过：{result.get('checks')}")

    def test_modnet_runtime_smoke(self):
        self._assert_model("modnet_photographic_portrait_matting.onnx")

    def test_ben3_runtime_smoke(self):
        self._assert_model("ben3.onnx")


def tearDownModule():
    counts = {"PASS": 0, "BLOCKED": 0, "FAIL": 0}
    for verdict in _VERDICTS.values():
        if verdict in counts:
            counts[verdict] += 1
    print(
        "MODNET-BEN3-SMOKE: PASS %d / BLOCKED %d / FAIL %d"
        % (counts["PASS"], counts["BLOCKED"], counts["FAIL"]),
        flush=True,
    )


if __name__ == "__main__":
    unittest.main()
