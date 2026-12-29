"""PU-3：L2 迁移 ``UpscaleByOnnx`` 子类化 PredictorBase 的结构 / mock 级证据。

口径（审计关口 CONDITIONAL §7 六条必改点，逐条落实）：
1. 验收分层：结构/mock 级必交付（fake ORT session 按 scale 重复像素，
   不依赖权重）；runtime 对拍 ``max abs diff == 0`` 显式 BLOCKED，
   见末尾 RuntimeParityBlockedTests，禁止以本文件结果冒充 runtime 通过。
2. ``get()`` 兼容方案钉死：实例 ``get(frame) -> self._predict(frame)``
   返回裸图，节点路径（image_nodes.py:1547）不走基类 get()；``_process_predict``
   保留为薄别名委托 ``_predict``；最小 predict_config 按审计 §3.2 形制补齐。
3. 口径保真红线：MODEL_INFO 逐字保留（全 scale=4 含 x8/x2、is_fp16 仅
   4xNomos8kSCHAT-L）；numpy 整数输入失败为迁移前既存缺陷（ops_type.py:204），
   本票不修，以 expectedFailure 登记，测试锁定 torch BHWC float32 节点路径。
4. 行号订正：消费点为 image_nodes.py:1547（非票面漂移的 :1993）。
5. 禁区零触碰：predictor.py / image_nodes.py / model_nodes.py /
   __init__.py / utils/** / 其余 predict 文件；不新增 registry 条目。
6. ``_load`` 委托与 ``super().__init__()`` 顺序照 bg_remove.py 先例；
   未知模型 KeyError 口径不变，ORT 原始异常直通无新增包装。

运行（自 ComfyUI 根用 python_embeded）::

    ./python_embeded/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_predictor_base_l2_upscale -v
"""

import inspect
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

_COMFY_ROOT = Path(__file__).resolve().parents[3]
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))

from custom_nodes.ComfyUI_Hjh_nodes.predict import upscale_tile  # noqa: E402
from custom_nodes.ComfyUI_Hjh_nodes.predict.predictor import PredictorBase  # noqa: E402
from custom_nodes.ComfyUI_Hjh_nodes.predict.upscale_tile import (  # noqa: E402
    MODEL_INFO,
    UpscaleByOnnx,
)


# ---------------------------------------------------------------------------
# fake ORT session：按 scale 在空间维重复像素，模拟真实超分会话的输出形态
# ---------------------------------------------------------------------------

class _FakeUpscaleSession:
    """记录 run 调用并按 scale 重复像素回放；输入 dtype 原样透传到输出。"""

    def __init__(self, scale=4):
        self.scale = scale
        self.run_calls = []  # [(output_names, inputs_dict), ...]

    def run(self, output_names, inputs):
        self.run_calls.append((output_names, dict(inputs)))
        frame = inputs["input"]
        out = np.repeat(np.repeat(frame, self.scale, axis=2), self.scale, axis=3)
        return [out]


def _make_model(model_file, provider="CPUExecutionProvider", device=0):
    """以 fake onnxruntime 构造后端；返回 (model, session, session_kwargs)。"""
    session = _FakeUpscaleSession()
    calls = []

    def _inference_session(path, providers=None, provider_options=None):
        calls.append(
            {
                "path": path,
                "providers": providers,
                "provider_options": provider_options,
            }
        )
        return session

    fake_ort = SimpleNamespace(InferenceSession=_inference_session)
    with mock.patch.object(upscale_tile, "onnxruntime", fake_ort):
        model = UpscaleByOnnx(f"models/{model_file}.onnx", provider, device)
    return model, session, calls


# ---------------------------------------------------------------------------
# 结构断言
# ---------------------------------------------------------------------------

class TestUpscaleByOnnxStructure(unittest.TestCase):
    def test_subclass_and_mode(self):
        self.assertTrue(issubclass(UpscaleByOnnx, PredictorBase))
        self.assertEqual(UpscaleByOnnx.predict_mode, "direct")

    def test_minimal_predict_config(self):
        cfg = UpscaleByOnnx.predict_config
        self.assertEqual(cfg["source"]["type"], "image")
        self.assertEqual(cfg["source"]["format"], "bhwc")
        self.assertIsNone(cfg["source"]["dtype"])
        self.assertEqual(cfg["default_parameters"], {})
        self.assertIsNone(cfg["result_attributes"])
        self.assertIsNone(cfg["result_keys"])
        self.assertEqual(UpscaleByOnnx.PARAM_MAP, {})
        self.assertEqual(UpscaleByOnnx.RESULT_MAP, {})

    def test_factory_positional_signature_preserved(self):
        # model_nodes.py:474-476 工厂位置构造 UpscaleByOnnx(path, provider, device)
        self.assertEqual(
            list(inspect.signature(UpscaleByOnnx.__init__).parameters),
            ["self", "model_path", "provider", "device"],
        )

    def test_get_is_instance_compat_entry_not_base_get(self):
        # 实例自有 get（审计 R1）：基类 get() 返回列表，节点要求裸图
        self.assertIn("get", UpscaleByOnnx.__dict__)
        self.assertEqual(
            list(inspect.signature(UpscaleByOnnx.get).parameters),
            ["self", "frame"],
        )
        self.assertEqual(
            list(inspect.signature(UpscaleByOnnx._predict).parameters),
            ["self", "image"],
        )
        self.assertEqual(
            list(inspect.signature(UpscaleByOnnx._process_predict).parameters),
            ["self", "image"],
        )

    def test_model_info_fidelity_redline(self):
        # 必改点 3：口径逐字保真，不得「修正」x8/x2 的 scale 或补 *_fp16 标志
        self.assertEqual(len(MODEL_INFO), 13)
        for name, info in MODEL_INFO.items():
            self.assertEqual(info["scale"], 4, name)
        fp16_names = [
            name for name, info in MODEL_INFO.items() if info.get("is_fp16")
        ]
        self.assertEqual(fp16_names, ["4xNomos8kSCHAT-L"])
        sizes = {}
        for info in MODEL_INFO.values():
            sizes[info["size"]] = sizes.get(info["size"], 0) + 1
        self.assertEqual(sizes, {(256, 16, 8): 8, (128, 8, 4): 5})


# ---------------------------------------------------------------------------
# 加载 / 构造行为
# ---------------------------------------------------------------------------

class TestUpscaleByOnnxLoading(unittest.TestCase):
    def test_init_introspection_both_tile_families(self):
        model, _, _ = _make_model("real_esrgan_x4")
        self.assertEqual(model.model_name, "real_esrgan_x4")
        self.assertEqual(model.shape, (256, 256))
        self.assertEqual(model.scale, 4)
        self.assertFalse(model.is_fp16)

        model128, _, _ = _make_model("lsdir_x4")
        self.assertEqual(model128.shape, (128, 128))
        self.assertEqual(model128.scale, 4)
        self.assertFalse(model128.is_fp16)

        nomos, _, _ = _make_model("4xNomos8kSCHAT-L")
        self.assertTrue(nomos.is_fp16)
        self.assertEqual(nomos.shape, (256, 256))

    def test_load_provider_options_cuda_vs_cpu(self):
        # _load -> classmethod load：CUDA 透传 device_id，其余 provider_options=None
        _, _, calls = _make_model(
            "real_esrgan_x4", provider="CUDAExecutionProvider", device=2
        )
        self.assertEqual(calls[0]["providers"], ["CUDAExecutionProvider"])
        self.assertEqual(calls[0]["provider_options"], [{"device_id": 2}])

        _, _, calls = _make_model("real_esrgan_x4", provider="CPUExecutionProvider")
        self.assertEqual(calls[0]["providers"], ["CPUExecutionProvider"])
        self.assertIsNone(calls[0]["provider_options"])

    def test_load_hook_delegates_to_classmethod(self):
        model, session, _ = _make_model("real_esrgan_x4")
        recorded = []

        def _recording_session(path, providers=None, provider_options=None):
            recorded.append((path, providers, provider_options))
            return session

        fake_ort = SimpleNamespace(InferenceSession=_recording_session)
        with mock.patch.object(upscale_tile, "onnxruntime", fake_ort):
            got = model._load(
                "models/real_esrgan_x4.onnx", "CUDAExecutionProvider", 5
            )
        self.assertIs(got, session)
        self.assertEqual(
            recorded,
            [("models/real_esrgan_x4.onnx", ["CUDAExecutionProvider"],
              [{"device_id": 5}])],
        )

    def test_unknown_model_keyerror_after_session_build(self):
        # 口径不变：会话先建，MODEL_INFO 未知名 KeyError 直通
        with mock.patch.object(
            upscale_tile,
            "onnxruntime",
            SimpleNamespace(InferenceSession=lambda *a, **k: _FakeUpscaleSession()),
        ):
            with self.assertRaises(KeyError) as ctx:
                UpscaleByOnnx("models/nope.onnx", "CPUExecutionProvider", 0)
        self.assertEqual(ctx.exception.args[0], "nope")

    def test_ort_exception_propagates_unwrapped(self):
        class _BoomOrt:
            @staticmethod
            def InferenceSession(*a, **k):
                raise RuntimeError("ORT boom: file missing")

        with mock.patch.object(upscale_tile, "onnxruntime", _BoomOrt):
            with self.assertRaises(RuntimeError) as ctx:
                UpscaleByOnnx(
                    "models/real_esrgan_x4.onnx", "CPUExecutionProvider", 0
                )
        self.assertEqual(str(ctx.exception), "ORT boom: file missing")

    def test_lazy_accessor_tolerated_nonstructural(self):
        model, _, _ = _make_model("real_esrgan_x4")
        model._ensure_accessor()  # 整图非结构型不应抛 ValueError
        self.assertIsNone(model.results_accessor)


# ---------------------------------------------------------------------------
# 推理行为（torch BHWC float32 节点路径锁定）
# ---------------------------------------------------------------------------

class TestUpscaleByOnnxBehavior(unittest.TestCase):
    def test_get_returns_bare_tensor_nonmultiple_256_family(self):
        model, session, _ = _make_model("real_esrgan_x4")  # tile 256
        img = torch.full((1, 13, 17, 3), 0.5, dtype=torch.float32)
        out = model.get(img)
        self.assertIsInstance(out, torch.Tensor)  # 裸图，非列表（R1）
        self.assertNotIsInstance(out, list)
        self.assertEqual(out.shape, (1, 52, 68, 3))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.all(out == 0.5))
        # pad 到 256 整倍数后单 tile：恰一次 run，调用形态 session.run(None, {'input': frame})
        self.assertEqual(len(session.run_calls), 1)
        output_names, inputs = session.run_calls[0]
        self.assertIsNone(output_names)
        self.assertEqual(set(inputs), {"input"})
        self.assertEqual(inputs["input"].dtype, np.float32)

    def test_get_pixel_repeat_alignment_256_family(self):
        model, _, _ = _make_model("real_esrgan_x4")
        # 取值域限 [0,1]：既有格式归一会钳制 >1 的 float 值（原路径行为）
        img = (
            torch.arange(13 * 17 * 3, dtype=torch.float32).reshape(1, 13, 17, 3)
            * 0.001
        )
        out = model.get(img)
        self.assertEqual(out.shape, (1, 52, 68, 3))
        # 每输入像素对应输出 4x4 块，分块/拼接/裁回对齐不得错位
        self.assertTrue(torch.all(out[0, 0:4, 0:4] == img[0, 0, 0]))
        self.assertTrue(torch.all(out[0, 4:8, 0:4] == img[0, 1, 0]))
        self.assertTrue(torch.all(out[0, 0:4, 4:8] == img[0, 0, 1]))
        self.assertTrue(torch.all(out[0, 48:52, 64:68] == img[0, 12, 16]))

    def test_get_128_family_nonmultiple(self):
        model, session, _ = _make_model("lsdir_x4")  # tile 128
        img = torch.full((1, 10, 11, 3), 0.25, dtype=torch.float32)
        out = model.get(img)
        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.shape, (1, 40, 44, 3))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.all(out == 0.25))
        self.assertEqual(len(session.run_calls), 1)

    def test_get_multi_tile_stitch_both_families(self):
        # 超过一个 tile 的尺寸：pad 后 2x2 分块，拼接后裁回 orig*scale
        for model_file, h, w in (("real_esrgan_x4", 260, 258), ("lsdir_x4", 130, 129)):
            with self.subTest(model=model_file):
                model, session, _ = _make_model(model_file)
                img = torch.full((1, h, w, 3), 0.75, dtype=torch.float32)
                out = model.get(img)
                self.assertEqual(out.shape, (1, h * 4, w * 4, 3))
                self.assertEqual(out.dtype, torch.float32)
                self.assertTrue(torch.all(out == 0.75))
                self.assertEqual(len(session.run_calls), 4)

    def test_fp16_flag_internal_float16_output_restored(self):
        model, session, _ = _make_model("4xNomos8kSCHAT-L")  # is_fp16 唯一真值
        self.assertTrue(model.is_fp16)
        img = torch.full((1, 10, 11, 3), 0.5, dtype=torch.float32)
        out = model.get(img)
        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.shape, (1, 40, 44, 3))
        # 输出还原 orig dtype（float32），内部预处理为 float16
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.all(out == 0.5))
        self.assertEqual(session.run_calls[0][1]["input"].dtype, np.float16)

    def test_direct_dispatch_matches_node_path(self):
        model, _, _ = _make_model("real_esrgan_x4")
        img = torch.full((1, 13, 17, 3), 0.5, dtype=torch.float32)
        via_base = model._dispatch_predict(img)  # direct：原始 source 直进 _predict
        via_node = model.get(img)
        self.assertIsInstance(via_base, torch.Tensor)
        self.assertTrue(torch.equal(via_base, via_node))

    def test_process_predict_thin_alias_matches_get(self):
        model, _, _ = _make_model("real_esrgan_x4")
        img = torch.full((1, 13, 17, 3), 0.5, dtype=torch.float32)
        self.assertTrue(torch.equal(model._process_predict(img), model.get(img)))

    @unittest.expectedFailure
    def test_numpy_uint8_input_preexisting_defect(self):
        """既存缺陷登记（R3）：numpy uint8 输入在 utils/ops_type.py:204
        解析 'ch.uint8' 失败，迁移前已存在；PU-3 不修。本用例期望成功，
        当前应以 expectedFailure 记录；若缺陷被他票修复，本用例转 unexpected
        success 以提示同步验收口径。"""
        model, _, _ = _make_model("real_esrgan_x4")
        img = np.full((13, 17, 3), 128, dtype=np.uint8)
        out = model.get(img)
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.shape, (52, 68, 3))


# ---------------------------------------------------------------------------
# Runtime 对拍：权重缺失，BLOCKED（禁止以结构/mock 证据冒充）
# ---------------------------------------------------------------------------

_BLOCKED_REASON = (
    "BLOCKED: models/upscale_models/ 为空（仅占位文件），全盘按 MODEL_INFO "
    "13 个模型名零命中，无真实权重可做 max abs diff == 0 真对拍。"
    "权重到位后逐模型做多尺寸（含 tile 非整倍数、fp16 模型）真对拍，"
    "未到位保持 BLOCKED。"
)


@unittest.skip(_BLOCKED_REASON)
class RuntimeParityBlockedTests(unittest.TestCase):
    def test_real_esrgan_x4_nonmultiple_parity(self):
        """tile 256 非整倍数尺寸 max abs diff == 0（待 real_esrgan_x4 权重）。"""
        pass

    def test_128_family_parity(self):
        """tile 128 家族 max abs diff == 0（待 lsdir_x4 等权重）。"""
        pass

    def test_nom0s_fp16_parity(self):
        """is_fp16 路径 max abs diff == 0（待 4xNomos8kSCHAT-L 权重）。"""
        pass


if __name__ == "__main__":
    unittest.main()
