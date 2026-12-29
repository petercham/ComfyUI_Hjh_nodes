"""PU-2：L1 三后端子类化 PredictorBase 的结构 / mock 级证据。

口径（审计关口 CONDITIONAL，逐条落实）：
1. 节点路径不走基类 get()：``predict()`` / ``remove_bg`` / ``prepare_inputs``
   / ``clip_image_by_mask`` / ``input_size`` 同名兼容入口保留原签名与语义；
   FaceParsing dict[label→mask] 直通，不补 RESULT_MAP/result_attributes。
2. ``predict/registry.py`` 仅作惰性发现面（见 test_predict_registry.py）。
3. 无权重阶段只交付结构 / mock 级证据：本文件全部断言以 fake
   session / processor / Analyzer 完成；runtime 对拍（``max abs diff == 0``
   真实权重）记 BLOCKED，见末尾 RuntimeParityBlockedTests，禁止以本文件
   结果冒充 runtime 通过。
4. 降级冒烟：未知模型名仍 MODEL_SETTINGS KeyError；ORT / transformers
   原始异常直通，无新增错误包装。
5. 禁区零触碰：predictor.py / face_predict.py / birefnet / __init__.py /
   三个节点文件。

运行（自 ComfyUI 根用 python_embeded）::

    ./python_embeded/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_predictor_base_l1_subclasses -v
"""

import inspect
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from PIL import Image

_COMFY_ROOT = Path(__file__).resolve().parents[3]
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))

from custom_nodes.ComfyUI_Hjh_nodes.predict import bg_remove  # noqa: E402
from custom_nodes.ComfyUI_Hjh_nodes.predict import face_parsing  # noqa: E402
from custom_nodes.ComfyUI_Hjh_nodes.predict import gender_age_analyzer  # noqa: E402
from custom_nodes.ComfyUI_Hjh_nodes.predict.bg_remove import (  # noqa: E402
    MODEL_SETTINGS,
    RemoveBackground,
)
from custom_nodes.ComfyUI_Hjh_nodes.predict.face_parsing import FaceParsing  # noqa: E402
from custom_nodes.ComfyUI_Hjh_nodes.predict.gender_age_analyzer import (  # noqa: E402
    GA_Analyzer,
)
from custom_nodes.ComfyUI_Hjh_nodes.predict.predictor import PredictorBase  # noqa: E402


# ---------------------------------------------------------------------------
# RemoveBackground：fake ORT session
# ---------------------------------------------------------------------------

class _FakeOrtInput:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class _FakeOrtSession:
    """最小 ORT 会话替身：记录 run 调用并回放预置输出。"""

    def __init__(self, output_array, input_shape=(1, 3, 320, 320)):
        self._output = output_array
        self._input_shape = list(input_shape)
        self.run_calls = []

    def get_inputs(self):
        return [_FakeOrtInput("input", self._input_shape)]

    def get_outputs(self):
        return [SimpleNamespace(name="output")]

    def run(self, output_names, inputs):
        self.run_calls.append((list(output_names), dict(inputs)))
        return [self._output]


def _make_rembg(session):
    fake_ort = SimpleNamespace(InferenceSession=lambda *a, **k: session)
    with mock.patch.object(bg_remove, "onnxruntime", fake_ort):
        return RemoveBackground("models/u2net.onnx", provider="CPUExecutionProvider")


def _reference_prepare(img_np, mean, std):
    """独立复算 prepare() 归一化数学（/np.max + mean/std + CHW float32）。"""
    im_ary = img_np / np.max(img_np)
    tmp = np.zeros((im_ary.shape[0], im_ary.shape[1], 3))
    for c in range(3):
        tmp[:, :, c] = (im_ary[:, :, c] - mean[c]) / std[c]
    return np.expand_dims(tmp.transpose((2, 0, 1)).astype(np.float32), axis=0)


class TestRemoveBackgroundStructure(unittest.TestCase):
    def test_subclass_and_mode(self):
        self.assertTrue(issubclass(RemoveBackground, PredictorBase))
        self.assertEqual(RemoveBackground.predict_mode, "single")
        self.assertEqual(
            RemoveBackground.predict_config["source"]["format"], "hwc"
        )
        self.assertEqual(
            RemoveBackground.predict_config["source"]["dtype"], np.uint8
        )

    def test_no_accessor_config(self):
        # 非结构型 mask 结果：不补 result_attributes / result_keys / RESULT_MAP
        self.assertIsNone(RemoveBackground.predict_config["result_attributes"])
        self.assertIsNone(RemoveBackground.predict_config["result_keys"])
        self.assertEqual(RemoveBackground.RESULT_MAP, {})

    def test_compat_signatures(self):
        self.assertEqual(
            list(inspect.signature(RemoveBackground.remove_bg).parameters),
            ["self", "image"],
        )
        self.assertEqual(
            list(inspect.signature(RemoveBackground.predict).parameters),
            ["self", "image"],
        )
        self.assertEqual(
            list(inspect.signature(RemoveBackground.prepare).parameters),
            ["self", "img_np"],
        )
        self.assertEqual(
            list(inspect.signature(RemoveBackground.clip_image_by_mask).parameters),
            ["self", "image_np", "mask_np", "threshold"],
        )
        self.assertEqual(
            list(inspect.signature(RemoveBackground.prepare_inputs).parameters),
            ["self", "target_image"],
        )


class TestRemoveBackgroundBehavior(unittest.TestCase):
    def _build(self):
        raw = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)  # 0..15
        session = _FakeOrtSession(raw)
        model = _make_rembg(session)
        return model, session

    def test_init_introspection(self):
        model, _ = self._build()
        self.assertEqual(model.input_size, (320, 320))
        self.assertEqual(model.input_names, ["input"])
        self.assertEqual(model.output_names, ["output"])
        self.assertEqual(model.mean, MODEL_SETTINGS["u2net.onnx"]["mean"])
        self.assertEqual(model.std, MODEL_SETTINGS["u2net.onnx"]["std"])

    def test_prepare_normalization_exact(self):
        model, _ = self._build()
        img = np.array(
            [[[10, 20, 30], [200, 40, 60]], [[70, 80, 90], [100, 110, 120]]],
            dtype=np.uint8,
        )  # max=200，非 255，验证 /np.max 而非 /255
        expected = _reference_prepare(img, model.mean, model.std)
        got = model.prepare(img)
        np.testing.assert_array_equal(got, expected)
        self.assertEqual(got.dtype, np.float32)
        self.assertEqual(got.shape, (1, 3, 2, 2))

    def test_predict_minmax_stretch(self):
        model, session = self._build()
        prepared = np.zeros((1, 3, 2, 2), dtype=np.float32)
        mask = model.predict(prepared)
        # raw 0..15 → (v-0)/15
        expected = (np.arange(16, dtype=np.float32).reshape(4, 4) - 0.0) / 15.0
        np.testing.assert_allclose(mask, expected, rtol=0, atol=0)
        self.assertEqual(mask.shape, (4, 4))
        self.assertEqual(mask.min(), 0.0)
        self.assertEqual(mask.max(), 1.0)
        # 输入名 / 输出名透传
        names, inputs = session.run_calls[-1]
        self.assertEqual(names, ["output"])
        self.assertIn("input", inputs)

    def test_remove_bg_returns_one_tuple(self):
        model, _ = self._build()
        img = np.full((2, 2, 3), 128, dtype=np.uint8)
        result = model.remove_bg(img)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 1)
        np.testing.assert_array_equal(result[0], model.predict(model.prepare(img)))

    def test_predict_uses_prepare_as_sole_normalizer(self):
        model, session = self._build()
        img = np.array(
            [[[5, 15, 25], [35, 45, 55]], [[65, 75, 85], [95, 105, 115]]],
            dtype=np.uint8,
        )
        mask = model._predict(640, source=img)
        # session 收到的输入必须与 prepare(img) 逐元素相等（无二次归一化）
        fed = session.run_calls[-1][1]["input"]
        np.testing.assert_array_equal(fed, _reference_prepare(img, model.mean, model.std))
        expected = model.predict(model.prepare(img))
        np.testing.assert_array_equal(mask, expected)

    def test_single_dispatch_matches_node_path(self):
        model, _ = self._build()
        img = np.full((2, 2, 3), 77, dtype=np.uint8)
        via_base = model._dispatch_predict(img)  # single → _predict(size, source=...)
        via_node = model.remove_bg(img)[0]
        np.testing.assert_array_equal(via_base, via_node)

    def test_clip_image_by_mask_threshold(self):
        model, _ = self._build()
        image = np.full((1, 2, 2, 3), 10.0, dtype=np.float32)
        mask = np.array([[0.2, 0.8], [0.5, 0.49]], dtype=np.float32)
        rgba = model.clip_image_by_mask(image, mask, threshold=0.5)
        self.assertEqual(rgba.shape, (2, 2, 4))
        self.assertEqual(rgba.dtype, np.float32)
        expected_alpha = np.where(mask < 0.5, 0.0, mask)
        np.testing.assert_array_equal(rgba[:, :, 3], expected_alpha)
        # alpha < threshold 处 RGB 清零
        self.assertTrue(np.all(rgba[mask < 0.5, :3] == 0.0))
        self.assertTrue(np.all(rgba[mask >= 0.5, :3] == 10.0))

    def test_prepare_inputs_returns_numpy_one_tuple(self):
        model, _ = self._build()
        tensor = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
        out = model.prepare_inputs(tensor)
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 1)
        self.assertIsInstance(out[0], np.ndarray)
        np.testing.assert_array_equal(out[0], tensor.numpy())

    def test_unknown_model_name_keyerror_after_session_build(self):
        session = _FakeOrtSession(np.zeros((1, 1, 2, 2), dtype=np.float32))
        fake_ort = SimpleNamespace(InferenceSession=lambda *a, **k: session)
        with mock.patch.object(bg_remove, "onnxruntime", fake_ort):
            with self.assertRaises(KeyError) as ctx:
                RemoveBackground("models/nope.onnx", provider="CPUExecutionProvider")
        self.assertEqual(ctx.exception.args[0], "nope.onnx")

    def test_ort_exception_propagates_unwrapped(self):
        class _BoomOrt:
            @staticmethod
            def InferenceSession(*a, **k):
                raise RuntimeError("ORT boom: file missing")

        with mock.patch.object(bg_remove, "onnxruntime", _BoomOrt):
            with self.assertRaises(RuntimeError) as ctx:
                RemoveBackground("models/u2net.onnx", provider="CPUExecutionProvider")
        self.assertEqual(str(ctx.exception), "ORT boom: file missing")

    def test_lazy_accessor_tolerated_nonstructural(self):
        model, _ = self._build()
        model._ensure_accessor()  # 非结构型不应抛 ValueError
        self.assertIsNone(model.results_accessor)


# ---------------------------------------------------------------------------
# FaceParsing：fake Segformer processor / model
# ---------------------------------------------------------------------------

_FACE_MASK = np.array(
    [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.uint8
)


class _FakeSegInputs(dict):
    def to(self, device):
        self.device = device
        return self


class _FakeSegProcessor:
    last_call = None

    @classmethod
    def from_pretrained(cls, dir):
        return cls()

    def __call__(self, images, return_tensors="pt"):
        _FakeSegProcessor.last_call = {"images": images, "return_tensors": return_tensors}
        return _FakeSegInputs()


class _FakeSegModel:
    last_to_device = None

    @classmethod
    def from_pretrained(cls, dir):
        return cls()

    def __init__(self):
        self.config = SimpleNamespace(id2label={0: "background", 1: "face"})

    def to(self, device):
        _FakeSegModel.last_to_device = device
        return self

    def __call__(self, **inputs):
        logits = torch.zeros(1, 2, 4, 4)
        logits[0, 1] = torch.where(
            torch.from_numpy(_FACE_MASK).bool(),
            torch.tensor(10.0),
            torch.tensor(-10.0),
        )
        return SimpleNamespace(logits=logits)


def _make_face_parsing(device="cpu"):
    with mock.patch.object(face_parsing, "SegformerImageProcessor", _FakeSegProcessor), \
         mock.patch.object(face_parsing, "SegformerForSemanticSegmentation", _FakeSegModel):
        return FaceParsing("fake/dir", device=device)


class TestFaceParsingStructure(unittest.TestCase):
    def test_subclass_and_mode(self):
        self.assertTrue(issubclass(FaceParsing, PredictorBase))
        self.assertEqual(FaceParsing.predict_mode, "direct")

    def test_no_result_map_or_accessor_config(self):
        # dict[label→mask] 直通，禁止补 RESULT_MAP/result_attributes
        self.assertEqual(FaceParsing.RESULT_MAP, {})
        self.assertIsNone(FaceParsing.predict_config["result_attributes"])
        self.assertIsNone(FaceParsing.predict_config["result_keys"])

    def test_predict_signature_preserved(self):
        self.assertEqual(
            list(inspect.signature(FaceParsing.predict).parameters),
            ["self", "img"],
        )


class TestFaceParsingBehavior(unittest.TestCase):
    def setUp(self):
        _FakeSegProcessor.last_call = None
        _FakeSegModel.last_to_device = None
        self.model = _make_face_parsing(device="cpu")
        self.img = Image.new("RGB", (4, 4), color=(10, 20, 30))

    def test_init_loads_both_pieces(self):
        self.assertIsInstance(self.model.image_processor, _FakeSegProcessor)
        self.assertIsInstance(self.model.model, _FakeSegModel)
        self.assertEqual(_FakeSegModel.last_to_device, "cpu")
        self.assertEqual(self.model.device, "cpu")

    def test_predict_dict_and_temps(self):
        labeled_masks, temps = self.model.predict(self.img)
        self.assertIsInstance(labeled_masks, dict)
        self.assertEqual(set(labeled_masks), {"background", "face"})
        self.assertEqual(len(temps), 2)
        face = labeled_masks["face"]
        self.assertEqual(face.shape, (1, 4, 4))
        self.assertEqual(face.dtype, torch.uint8)
        np.testing.assert_array_equal(face[0].numpy(), _FACE_MASK)
        np.testing.assert_array_equal(
            labeled_masks["background"][0].numpy(), 1 - _FACE_MASK
        )
        # processor 吃 PIL 原图（direct 直通），return_tensors="pt"
        self.assertIs(_FakeSegProcessor.last_call["images"], self.img)
        self.assertEqual(_FakeSegProcessor.last_call["return_tensors"], "pt")

    def test_direct_dispatch_matches_predict(self):
        via_base = self.model._dispatch_predict(self.img)
        via_node = self.model.predict(self.img)
        self.assertEqual(set(via_base[0]), set(via_node[0]))
        for label in via_base[0]:
            self.assertTrue(torch.equal(via_base[0][label], via_node[0][label]))

    def test_from_pretrained_exception_propagates_unwrapped(self):
        class _BoomProcessor:
            @staticmethod
            def from_pretrained(dir):
                raise OSError("transformers boom: no such dir")

        with mock.patch.object(face_parsing, "SegformerImageProcessor", _BoomProcessor):
            with self.assertRaises(OSError) as ctx:
                FaceParsing("missing/dir", device="cpu")
        self.assertEqual(str(ctx.exception), "transformers boom: no such dir")

    def test_lazy_accessor_tolerated_nonstructural(self):
        self.model._ensure_accessor()
        self.assertIsNone(self.model.results_accessor)


# ---------------------------------------------------------------------------
# GA_Analyzer：fake Analyzer
# ---------------------------------------------------------------------------

class _FakeAnalyzer:
    instances = []

    def __init__(self, dir, device="cuda"):
        self.dir = dir
        self.device = device
        _FakeAnalyzer.instances.append(self)

    def predict(self, img):
        return "female" if self.dir == "gender_dir" else "20-29"


class TestGAAnalyzerStructure(unittest.TestCase):
    def test_subclass_and_mode(self):
        self.assertTrue(issubclass(GA_Analyzer, PredictorBase))
        self.assertEqual(GA_Analyzer.predict_mode, "direct")
        self.assertEqual(GA_Analyzer.RESULT_MAP, {})

    def test_predict_signature_preserved(self):
        self.assertEqual(
            list(inspect.signature(GA_Analyzer.predict).parameters),
            ["self", "img"],
        )


class TestGAAnalyzerBehavior(unittest.TestCase):
    def setUp(self):
        _FakeAnalyzer.instances = []
        with mock.patch.object(gender_age_analyzer, "Analyzer", _FakeAnalyzer):
            self.model = GA_Analyzer("gender_dir", "age_dir", device="cpu")

    def test_dual_dirs_built_separately_in_init(self):
        self.assertEqual(len(_FakeAnalyzer.instances), 2)
        self.assertEqual(
            [(a.dir, a.device) for a in _FakeAnalyzer.instances],
            [("gender_dir", "cpu"), ("age_dir", "cpu")],
        )
        self.assertIs(self.model.gender_handler, _FakeAnalyzer.instances[0])
        self.assertIs(self.model.age_handler, _FakeAnalyzer.instances[1])

    def test_predict_returns_scalar_tuple(self):
        img = Image.new("RGB", (4, 4), color=(1, 2, 3))
        result = self.model.predict(img)
        self.assertEqual(result, ("female", "20-29"))
        self.assertIsInstance(result, tuple)

    def test_direct_dispatch_matches_predict(self):
        img = Image.new("RGB", (4, 4), color=(1, 2, 3))
        self.assertEqual(self.model._dispatch_predict(img), self.model.predict(img))

    def test_load_thin_wrapper_builds_single_analyzer(self):
        with mock.patch.object(gender_age_analyzer, "Analyzer", _FakeAnalyzer):
            handler = self.model._load("some_dir", "mps")
        self.assertIsInstance(handler, _FakeAnalyzer)
        self.assertEqual((handler.dir, handler.device), ("some_dir", "mps"))

    def test_open_image_converts_to_rgb(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.png"
            Image.new("RGBA", (2, 2), color=(255, 0, 0, 128)).save(path)
            img = GA_Analyzer.open_image(str(path))
        self.assertEqual(img.mode, "RGB")
        self.assertEqual(img.size, (2, 2))

    def test_lazy_accessor_tolerated_nonstructural(self):
        self.model._ensure_accessor()
        self.assertIsNone(self.model.results_accessor)


# ---------------------------------------------------------------------------
# Runtime 对拍：权重缺失，BLOCKED（禁止以结构/mock 证据冒充）
# ---------------------------------------------------------------------------

_BLOCKED_REASON = (
    "BLOCKED: 三项权重全缺——NAS 无挂载（net use 为空）、"
    "HF/GitHub 连接超时、本地 models/background_removal 仅占位文件、"
    "全仓除 insightface 外无 onnx、无 ViT/face-parsing/gender/age 目录。"
    "权重到位后逐后端做 max abs diff == 0 真对拍，未到位后端保持 BLOCKED。"
)


@unittest.skip(_BLOCKED_REASON)
class RuntimeParityBlockedTests(unittest.TestCase):
    def test_remove_background_mask_parity(self):
        """RemoveBackground mask float32 路径 max abs diff == 0（待 u2net 等权重）。"""
        pass

    def test_face_parsing_label_masks_parity(self):
        """FaceParsing 各 label mask max abs diff == 0（待 face-parsing 目录）。"""
        pass

    def test_ga_gender_age_string_parity(self):
        """GA 性别/年龄字符串完全一致（待 gender/age 双目录）。"""
        pass


if __name__ == "__main__":
    unittest.main()
