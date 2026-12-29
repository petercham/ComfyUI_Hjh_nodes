"""PU-4：L3 迁移 ``FaceEnhance`` + ``Inswapper`` 薄包装的结构 / mock 级证据。

口径（审计关口 CONDITIONAL §7 六条必改点，逐条落实）：
1. 命名方案钉死：原类改名 FaceEnhanceCore / InswapperCore（除类名与
   内部 load 自引用外方法体逐字不变）；公开名改为 PredictorBase 子类
   包装持有核心实例，禁止原地子类化冒充薄包装。
2. 转发清单入票：prepare_inputs / m2o_* / enhance_face / swap_face /
   forward（weigth 拼写保真）/ 辅助方法 / load classmethod / 状态
   property 逐项显式转发，禁 __getattr__ 兜底；m2o_swap_face 转发时
   首参必须替换为核心实例，不得透传调用方实例（节点把包装实例本身
   再传一次）。
3. _predict 与基类 get() 边界：predict_mode="direct"；_predict 委托
   m2o_* 且假定入参已过 prepare_inputs，不重复转换；节点路径不走
   基类 get()（列表返回 + 吞异常双理由），故包装类不覆写 get。
4. 验收分层：结构/mock 级必交付——fake ORT 会话 + mock onnx.load，
   warp/paste-back/blend/implode/explode 等几何为真实代码运行，仅
   会话层被 mock，双路径对拍 max abs diff == 0；runtime 对拍
   （真实 inswapper/FaceEnhance 权重）显式 BLOCKED，见末尾
   RuntimeParityBlockedTests，禁止以本文件结果冒充 runtime 通过。
5. 保真红线：blend_frame 两后端权重约定、load 返回形状不对称
   （FaceEnhance 单返回 session / Inswapper 二元组 (session, model)）、
   modle_path / weigth 拼写、PROCESS_LIMIT=5 限流逐字保留；既存缺陷
   FaceEnhance.paste_back 类级访问已坏登记不修。
6. 禁区零触碰：predictor.py / face_nodes.py / model_nodes.py /
   face_predict.py / __init__.py / utils/** / 其余 predict 文件；不新增
   registry 条目；super().__init__() 先于核心实例构造。

运行（自 ComfyUI 根用 python_embeded）::

    ./python_embeded/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_predictor_base_l3_face -v
"""

import inspect
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import torch

_COMFY_ROOT = Path(__file__).resolve().parents[3]
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))

import onnx as _real_onnx  # noqa: E402

from custom_nodes.ComfyUI_Hjh_nodes.predict import face_enhance, face_swap  # noqa: E402
from custom_nodes.ComfyUI_Hjh_nodes.predict.face_enhance import (  # noqa: E402
    FaceEnhance,
    FaceEnhanceCore,
)
from custom_nodes.ComfyUI_Hjh_nodes.predict.face_swap import (  # noqa: E402
    Inswapper,
    InswapperCore,
)
from custom_nodes.ComfyUI_Hjh_nodes.predict.predictor import PredictorBase  # noqa: E402


# ---------------------------------------------------------------------------
# fake ORT 会话：确定性变换，几何段落真实运行，仅会话层被 mock
# ---------------------------------------------------------------------------

class _FakeEnhanceSession:
    """input_names=['input', 'weight']，run 原样回放输入帧。

    prepare_crop_frame 把 [0,1] 映到 [-1,1]，回放后 normalize_crop_frame
    再映回 [0,1]，数值路径与真实会话的输入/输出形态一致。
    """

    def __init__(self):
        self.run_calls = []

    def get_inputs(self):
        return [
            SimpleNamespace(name="input", shape=[1, 3, 64, 64]),
            SimpleNamespace(name="weight", shape=[]),
        ]

    def get_outputs(self):
        return [SimpleNamespace(name="output")]

    def run(self, output_names, inputs):
        self.run_calls.append((output_names, dict(inputs)))
        return [inputs["input"].copy()]


class _FakeSwapSession:
    """input_names=['input', 'source_embedding']，run 钳制回放输入帧。"""

    def __init__(self):
        self.run_calls = []

    def get_inputs(self):
        return [
            SimpleNamespace(name="input", shape=[1, 3, 64, 64]),
            SimpleNamespace(name="source_embedding", shape=[1, 4]),
        ]

    def get_outputs(self):
        return [SimpleNamespace(name="output")]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, output_names, inputs):
        self.run_calls.append((output_names, dict(inputs)))
        return [np.clip(inputs["input"], 0, 1)]


def _make_fake_onnx(tensor_proto, load_calls):
    """mock 的 onnx 模块：load 返带 graph.initializer[-1] 的模型对象。"""
    model = SimpleNamespace(
        graph=SimpleNamespace(initializer=[tensor_proto]))

    def _load(path):
        load_calls.append(path)
        return model

    return SimpleNamespace(load=_load, numpy_helper=_real_onnx.numpy_helper), model


def _emap_tensor_proto():
    return _real_onnx.helper.make_tensor(
        "emap", _real_onnx.TensorProto.FLOAT, [4, 3],
        np.arange(12, dtype=np.float32).tolist())


def _construct(cls, module, fake_ort, extra=None):
    """在指定 patch 下构造实例并返回，patch 退出后实例状态已物化。"""
    patches = [mock.patch.object(module, "onnxruntime", fake_ort)]
    if extra:
        patches.extend(extra)
    for p in patches:
        p.start()
    try:
        return cls("models/fake.onnx", "CPUExecutionProvider", 0)
    finally:
        for p in reversed(patches):
            p.stop()


def _make_enhance(cls):
    session = _FakeEnhanceSession()
    calls = []

    def _inference_session(path, providers=None, provider_options=None):
        calls.append({"path": path, "providers": providers,
                      "provider_options": provider_options})
        return session

    instance = _construct(
        cls, face_enhance,
        SimpleNamespace(InferenceSession=_inference_session))
    return instance, session, calls


def _make_inswapper(cls, provider="CPUExecutionProvider", device=0):
    session = _FakeSwapSession()
    ort_calls, onnx_load_calls = [], []
    fake_onnx, model = _make_fake_onnx(_emap_tensor_proto(), onnx_load_calls)

    def _inference_session(path, providers=None, provider_options=None):
        ort_calls.append({"path": path, "providers": providers,
                          "provider_options": provider_options})
        return session

    with mock.patch.object(face_swap, "onnxruntime",
                           SimpleNamespace(InferenceSession=_inference_session)), \
            mock.patch.object(face_swap, "onnx", fake_onnx):
        instance = cls("models/inswapper_128.onnx", provider, device)
    return instance, session, ort_calls, model


# ---------------------------------------------------------------------------
# 固定输入夹具
# ---------------------------------------------------------------------------

def _make_image(h=80, w=80):
    return (np.arange(h * w * 3, dtype=np.float32).reshape(h, w, 3)
            / (h * w * 3) * 0.9 + 0.05)


_KPS_5 = np.array(
    [[20.0, 30.0], [60.0, 30.0], [40.0, 45.0], [25.0, 65.0], [55.0, 65.0]],
    dtype=np.float32)


def _kps_torch():
    return torch.from_numpy(_KPS_5).unsqueeze(0)  # (1, 5, 2)


_EMBEDDING = np.array([[0.5, -0.25, 1.0, 0.75]], dtype=np.float32)


# ---------------------------------------------------------------------------
# 结构断言
# ---------------------------------------------------------------------------

class TestWrapperStructure(unittest.TestCase):
    def test_public_names_are_predictor_base_subclasses(self):
        for cls in (FaceEnhance, Inswapper):
            self.assertTrue(issubclass(cls, PredictorBase))
        for core in (FaceEnhanceCore, InswapperCore):
            self.assertFalse(issubclass(core, PredictorBase))

    def test_direct_mode_aux_inputs_and_minimal_config(self):
        self.assertEqual(FaceEnhance.predict_mode, "direct")
        self.assertEqual(Inswapper.predict_mode, "direct")
        self.assertEqual(FaceEnhance.AUX_INPUTS,
                         ("kpss", "weight", "blend_weight"))
        self.assertEqual(Inswapper.AUX_INPUTS,
                         ("source_embedding", "target_face_kps",
                          "pixel_boost_size", "blend_weight"))
        for cls in (FaceEnhance, Inswapper):
            cfg = cls.predict_config
            self.assertEqual(cfg["source"]["type"], "image")
            self.assertEqual(cfg["source"]["format"], "bhwc")
            self.assertIsNone(cfg["source"]["dtype"])
            self.assertEqual(cfg["default_parameters"], {})
            self.assertIsNone(cfg["result_attributes"])
            self.assertIsNone(cfg["result_keys"])
            self.assertEqual(cls.PARAM_MAP, {})
            self.assertEqual(cls.RESULT_MAP, {})

    def test_factory_positional_signatures_preserved(self):
        # model_nodes.py:413-416 / :443-446 工厂位置构造
        fe_params = inspect.signature(FaceEnhance.__init__).parameters
        self.assertEqual(list(fe_params), ["self", "modle_path", "provider", "device"])
        self.assertEqual(fe_params["provider"].default, "CUDAExecutionProvider")
        self.assertEqual(fe_params["device"].default, 0)
        is_params = inspect.signature(Inswapper.__init__).parameters
        self.assertEqual(list(is_params),
                         ["self", "model_path", "provider", "device"])
        self.assertEqual(is_params["provider"].default, "CUDAExecutionProvider")
        self.assertEqual(is_params["device"].default, 0)

    def test_wrapper_holds_core_instance(self):
        wrapper, _, _ = _make_enhance(FaceEnhance)
        self.assertIsInstance(wrapper._core, FaceEnhanceCore)
        wrapper2, *_ = _make_inswapper(Inswapper)
        self.assertIsInstance(wrapper2._core, InswapperCore)

    def test_forwarding_methods_explicit_not_getattr(self):
        for name in ("prepare_inputs", "m2o_enhance_face", "enhance_face",
                     "forward", "_predict", "load"):
            self.assertIn(name, FaceEnhance.__dict__, name)
        for name in ("prepare_inputs", "m2o_swap_face", "swap_face", "forward",
                     "prepare_crop_frame", "normalize_crop_frame",
                     "prepare_source_embedding", "_predict", "load"):
            self.assertIn(name, Inswapper.__dict__, name)
        # 节点路径不走基类 get()：包装类不得覆写 get
        self.assertNotIn("get", FaceEnhance.__dict__)
        self.assertNotIn("get", Inswapper.__dict__)

    def test_core_method_surface_unchanged(self):
        # 核心类仍含原方法面（除类名外逐字不变的静态核对）
        for name in ("enhance_face", "m2o_enhance_face", "forward",
                     "prepare_inputs", "load", "__init__"):
            self.assertIn(name, FaceEnhanceCore.__dict__, name)
        for name in ("swap_face", "m2o_swap_face", "forward", "prepare_inputs",
                     "prepare_crop_frame", "normalize_crop_frame",
                     "prepare_source_embedding", "load", "__init__"):
            self.assertIn(name, InswapperCore.__dict__, name)

    def test_lazy_accessor_tolerated_nonstructural(self):
        wrapper, _, _ = _make_enhance(FaceEnhance)
        wrapper._ensure_accessor()
        self.assertIsNone(wrapper.results_accessor)


# ---------------------------------------------------------------------------
# 加载 / 状态属性 / provider 口径
# ---------------------------------------------------------------------------

class TestLoadingAndState(unittest.TestCase):
    def test_state_properties_delegate_to_core(self):
        wrapper, session, _ = _make_enhance(FaceEnhance)
        self.assertIs(wrapper.session, session)
        self.assertIs(wrapper.session, wrapper._core.session)
        self.assertEqual(wrapper.input_names, ["input", "weight"])
        self.assertEqual(wrapper.input_size, (64, 64))
        self.assertEqual(wrapper.output_names, ["output"])
        self.assertIsNone(wrapper.orig_shape)
        self.assertEqual(wrapper.name, "FaceEnhance")

        swapper, swap_session, _, _ = _make_inswapper(Inswapper)
        self.assertIs(swapper.session, swap_session)
        self.assertEqual(swapper.input_names,
                         ["input", "source_embedding"])
        self.assertEqual(swapper.input_size, (64, 64))
        self.assertEqual(swapper.output_names, ["output"])
        self.assertEqual(swapper.input_mean, [0.0, 0.0, 0.0])
        self.assertEqual(swapper.input_std, [1.0, 1.0, 1.0])
        self.assertEqual(swapper.emap.shape, (4, 3))
        np.testing.assert_array_equal(
            swapper.emap, np.arange(12, dtype=np.float32).reshape(4, 3))
        self.assertEqual(Inswapper.PROCESS_LIMIT, 5)
        self.assertEqual(InswapperCore.PROCESS_LIMIT, 5)

    def test_load_return_shape_asymmetry_preserved(self):
        session = _FakeEnhanceSession()
        with mock.patch.object(face_enhance, "onnxruntime",
                               SimpleNamespace(InferenceSession=lambda *a, **k: session)):
            got = FaceEnhance.load("models/x.onnx", "CPUExecutionProvider", 0)
        self.assertIs(got, session)  # 单返回

        fake_onnx, model = _make_fake_onnx(_emap_tensor_proto(), [])
        swap_session = _FakeSwapSession()
        with mock.patch.object(face_swap, "onnxruntime",
                               SimpleNamespace(InferenceSession=lambda *a, **k: swap_session)), \
                mock.patch.object(face_swap, "onnx", fake_onnx):
            got_pair = Inswapper.load("models/y.onnx", "CPUExecutionProvider", 0)
        self.assertIsInstance(got_pair, tuple)
        self.assertEqual(len(got_pair), 2)  # (session, model) 二元组
        self.assertIs(got_pair[0], swap_session)
        self.assertIs(got_pair[1], model)

    def test_provider_options_cuda_vs_cpu(self):
        _, _, calls = _make_enhance(FaceEnhance)
        self.assertEqual(calls[0]["providers"], ["CPUExecutionProvider"])
        self.assertIsNone(calls[0]["provider_options"])

        _, _, ort_calls, _ = _make_inswapper(
            Inswapper, provider="CUDAExecutionProvider", device=2)
        self.assertEqual(ort_calls[0]["providers"], ["CUDAExecutionProvider"])
        self.assertEqual(ort_calls[0]["provider_options"], [{"device_id": 2}])

    def test_ort_exception_propagates_unwrapped(self):
        class _BoomOrt:
            @staticmethod
            def InferenceSession(*a, **k):
                raise RuntimeError("ORT boom: file missing")

        with mock.patch.object(face_enhance, "onnxruntime", _BoomOrt):
            with self.assertRaises(RuntimeError) as ctx:
                FaceEnhance("models/x.onnx", "CPUExecutionProvider", 0)
        self.assertEqual(str(ctx.exception), "ORT boom: file missing")


# ---------------------------------------------------------------------------
# 转发委托（含 m2o_swap_face 首参替换陷阱）
# ---------------------------------------------------------------------------

class TestForwardingDelegation(unittest.TestCase):
    def test_enhance_forwarding_and_predict(self):
        wrapper, _, _ = _make_enhance(FaceEnhance)
        core_mock = mock.Mock()
        wrapper._core = core_mock
        img, kps, weight = object(), object(), object()

        wrapper.prepare_inputs(img, kps, 0.5, 80)
        core_mock.prepare_inputs.assert_called_once_with(img, kps, 0.5, 80)

        wrapper.enhance_face(img, kps, weight, 80)
        core_mock.enhance_face.assert_called_once_with(img, kps, weight, 80)

        wrapper.m2o_enhance_face(img, [kps], weight, 80)
        core_mock.m2o_enhance_face.assert_called_once_with(
            img, [kps], weight, 80)

        frame = object()
        wrapper.forward(frame, weigth=0.3)  # weigth 拼写保真
        core_mock.forward.assert_called_once_with(frame, 0.3)

        wrapper._predict(img, [kps], weight, 80)
        self.assertEqual(core_mock.m2o_enhance_face.call_count, 2)
        self.assertEqual(
            core_mock.m2o_enhance_face.call_args_list[-1],
            mock.call(img, [kps], weight, 80))

    def test_swap_forwarding_and_first_arg_replacement(self):
        wrapper, *_ = _make_inswapper(Inswapper)
        core_mock = mock.Mock()
        wrapper._core = core_mock
        emb, img, kps = object(), object(), object()

        wrapper.prepare_inputs(emb, img, kps, 128, 70)
        core_mock.prepare_inputs.assert_called_once_with(emb, img, kps, 128, 70)

        wrapper.swap_face(img, kps, emb, (128, 128), 70)
        core_mock.swap_face.assert_called_once_with(
            img, kps, emb, (128, 128), 70)

        wrapper.forward(emb, img)
        core_mock.forward.assert_called_once_with(emb, img)

        wrapper.prepare_crop_frame(img)
        core_mock.prepare_crop_frame.assert_called_once_with(img)
        wrapper.normalize_crop_frame(img)
        core_mock.normalize_crop_frame.assert_called_once_with(img)
        wrapper.prepare_source_embedding(emb)
        core_mock.prepare_source_embedding.assert_called_once_with(emb)

        # 首参陷阱：节点形态首参传包装实例本身，转发必须以核心实例替换
        wrapper.m2o_swap_face(wrapper, emb, img, kps, (128, 128), 70)
        args, kwargs = core_mock.m2o_swap_face.call_args
        self.assertIs(args[0], core_mock)
        self.assertIsNot(args[0], wrapper)
        self.assertEqual(args[1:], (emb, img, kps, (128, 128), 70))
        self.assertEqual(kwargs, {})

        # _predict 同样以核心实例作首参
        wrapper._predict(emb, img, kps, (128, 128), 70)
        args, _ = core_mock.m2o_swap_face.call_args
        self.assertIs(args[0], core_mock)
        self.assertEqual(args[1:], (emb, img, kps, (128, 128), 70))

    def test_direct_dispatch_routes_positional_source(self):
        wrapper, _, _ = _make_enhance(FaceEnhance)
        core_mock = mock.Mock()
        wrapper._core = core_mock
        img, kpss = object(), object()
        wrapper._dispatch_predict(img, kpss=kpss, weight=0.5, blend_weight=80)
        core_mock.m2o_enhance_face.assert_called_once_with(
            img, kpss, 0.5, 80)


# ---------------------------------------------------------------------------
# prepare_inputs 返回形状 / 非法输入口径 / blend_frame 保真
# ---------------------------------------------------------------------------

class TestPrepareInputsAndBlend(unittest.TestCase):
    def test_enhance_prepare_inputs_shape_and_invalid(self):
        wrapper, _, _ = _make_enhance(FaceEnhance)
        img_t = torch.from_numpy(_make_image())
        out = wrapper.prepare_inputs(img_t, _kps_torch(), 0.5, 80)
        self.assertEqual(len(out), 4)
        self.assertEqual(out[0].shape, (1, 80, 80, 3))
        self.assertEqual(out[0].dtype, np.float32)
        self.assertEqual(out[1].shape, (1, 5, 2))
        self.assertEqual(out[2].dtype, np.float32)
        self.assertEqual(out[2].tolist(), [0.5])
        self.assertEqual(out[3], 80)

        invalid = wrapper.prepare_inputs(img_t, 123, 0.5, 80)
        self.assertEqual(invalid, (None, None, 0.5, 80))

    def test_swap_prepare_inputs_shape(self):
        wrapper, *_ = _make_inswapper(Inswapper)
        out = wrapper.prepare_inputs(
            _EMBEDDING, torch.from_numpy(_make_image()).unsqueeze(0), _kps_torch(),
            pixel_boost_size=128, blend_weight=70)
        self.assertEqual(len(out), 5)
        self.assertEqual(out[0].shape, (1, 1, 4))  # expand_dims(axis=1)
        self.assertEqual(out[1].shape, (1, 80, 80, 3))
        self.assertEqual(out[2].shape, (1, 5, 2))
        self.assertEqual(out[3], (128, 128))
        self.assertEqual(out[4], 70)

    def test_blend_frame_fidelity_both_backends(self):
        temp = np.zeros((4, 4, 3), dtype=np.float32)
        paste = np.ones((4, 4, 3), dtype=np.float32)
        for module in (face_enhance, face_swap):
            with self.subTest(module=module.__name__):
                self.assertTrue(np.all(module.blend_frame(temp, paste, 100) == 1.0))
                self.assertTrue(np.all(module.blend_frame(temp, paste, 0) == 0.0))
                mid = module.blend_frame(temp, paste, 25)
                self.assertTrue(np.allclose(mid, 0.25))


# ---------------------------------------------------------------------------
# 双路径对拍：fake 会话 + 真实几何（warp/paste-back/blend/implode/explode）
# ---------------------------------------------------------------------------

class TestDualPathParity(unittest.TestCase):
    def test_enhance_core_vs_wrapper_max_abs_diff_zero(self):
        core, _, _ = _make_enhance(FaceEnhanceCore)
        wrapper, _, _ = _make_enhance(FaceEnhance)

        def run_node_form(model):
            cv2.setRNGSeed(42)  # RANSAC 确定性：每次调用前重置种子
            prepared = model.prepare_inputs(
                torch.from_numpy(_make_image()), _kps_torch(), 0.5, 80)
            results = []
            for img_np in prepared[0]:  # 节点逐图迭代 bhwc 批次
                results.append(model.m2o_enhance_face(
                    img_np, prepared[1], prepared[2], prepared[3]))
            return np.array(results)

        out_core = run_node_form(core)
        out_wrap = run_node_form(wrapper)
        self.assertEqual(out_core.shape, (1, 80, 80, 3))
        self.assertIsInstance(out_wrap, np.ndarray)  # 裸 ndarray，非列表
        self.assertEqual(float(np.max(np.abs(out_core - out_wrap))), 0.0)

    def test_swap_core_vs_wrapper_first_arg_trap_parity(self):
        core, *_ = _make_inswapper(InswapperCore)
        wrapper, *_ = _make_inswapper(Inswapper)

        def run_core():
            cv2.setRNGSeed(42)
            prepared = core.prepare_inputs(
                _EMBEDDING.copy(), torch.from_numpy(_make_image()).unsqueeze(0),
                _kps_torch(), pixel_boost_size=128, blend_weight=70)
            results = []
            for img_np in prepared[1]:
                results.append(core.m2o_swap_face(
                    core, prepared[0], img_np, prepared[2],
                    prepared[3], prepared[4]))
            return np.array(results)

        def run_wrapper():
            cv2.setRNGSeed(42)
            prepared = wrapper.prepare_inputs(
                _EMBEDDING.copy(), torch.from_numpy(_make_image()).unsqueeze(0),
                _kps_torch(), pixel_boost_size=128, blend_weight=70)
            results = []
            for img_np in prepared[1]:
                # 节点同款形态：首参传包装实例本身
                results.append(wrapper.m2o_swap_face(
                    wrapper, prepared[0], img_np, prepared[2],
                    prepared[3], prepared[4]))
            return np.array(results)

        out_core = run_core()
        out_wrap = run_wrapper()
        self.assertEqual(out_core.shape, (1, 80, 80, 3))
        self.assertIsInstance(out_wrap, np.ndarray)
        self.assertEqual(float(np.max(np.abs(out_core - out_wrap))), 0.0)

    def test_process_limit_cap_five_both_paths(self):
        kpss = np.tile(_KPS_5, (7, 1))  # 7 张脸，限流应只处理 5 张
        img = _make_image()

        core, *_ = _make_inswapper(InswapperCore)
        calls = []

        def counting_swap(target_img, target_kps, embedding,
                          pixel_boost_size, blend_weight=70):
            calls.append(target_kps)
            return target_img

        core.swap_face = counting_swap
        core.m2o_swap_face(core, _EMBEDDING, img, kpss, (128, 128), 70)
        self.assertEqual(len(calls), 5)

        wrapper, *_ = _make_inswapper(Inswapper)
        calls.clear()
        wrapper._core.swap_face = counting_swap
        # 包装层仍以核心实例替换首参，走同一限流逻辑
        wrapper.m2o_swap_face(wrapper, _EMBEDDING, img, kpss, (128, 128), 70)
        self.assertEqual(len(calls), 5)


# ---------------------------------------------------------------------------
# Runtime 对拍：权重缺失，BLOCKED（禁止以结构/mock 证据冒充）
# ---------------------------------------------------------------------------

_BLOCKED_REASON = (
    "BLOCKED: 本地 models/insightface/ 仅检测/识别权重（scrfd_*、"
    "w600k_r50 等），无 inswapper*.onnx 与 FaceRestore 权重，无真实"
    "权重可做 max abs diff == 0 真对拍。权重到位后补固定 kps/embedding "
    "输入的整图真对拍，未到位保持 BLOCKED。"
)


@unittest.skip(_BLOCKED_REASON)
class RuntimeParityBlockedTests(unittest.TestCase):
    def test_enhance_real_weight_parity(self):
        """FaceEnhance 真实权重下固定 kps 输入 max abs diff == 0（待权重）。"""
        pass

    def test_swap_real_weight_parity(self):
        """Inswapper 真实权重下固定 kps/embedding 输入 max abs diff == 0（待权重）。"""
        pass


if __name__ == "__main__":
    unittest.main()
