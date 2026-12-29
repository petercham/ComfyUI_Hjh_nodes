"""PU-0：PredictorBase 基类扩口径行为测试。

覆盖票面五项（仅基类，禁动任何节点/后端子类）：
1. ``predict_mode`` 三态分发：multiscale / single（固定 size）/ direct
   （跳过 _format_source、原始 source 直进 _predict）。
2. ``get_conf`` 默认实现 + ``multiscale_predict`` 显式降级：未覆写 get_conf
   的子类不再靠 AttributeError 落入异常 fallback，而是单次 _predict 并打日志。
3. ``AUX_INPUTS`` 白名单：kps/bbox/embedding 不入 default_parameters、
   _prepare_kwargs 不过滤；逐批对齐复用 _get_current_item_args。
4. PostProcessor 非结构型直通锁定：format_results 对 ndarray/Tensor/元组
   原样保留；run 增加 "mask" 结果形态直通（不排序、不索引）。
5. ``_init_accessor`` 惰性化：get() 首次调用自动建访问器；非结构型不崩。

PU-0-FIX 补强：闸门改能力判据（RESULT_MAP/accessor 含 conf）；降级补
size 位置参数；``get_conf`` 双形态（带 data 走扫描提取、无 data 走
``_custom_get`` 节点形态）；真实子类 YOLO / InsightFace 无权重冒烟。

运行（自 ComfyUI 根用 python_embeded）::

    ./python_embeded/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_predictor_base_modes -v
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

_COMFY_ROOT = Path(__file__).resolve().parents[3]
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))

from custom_nodes.ComfyUI_Hjh_nodes.predict.predictor import (  # noqa: E402
    PostProcessor,
    PredictorBase,
)


def _config(default_parameters=None, **extra):
    cfg = {
        "source": {"type": "image", "format": "hwc", "dtype": np.uint8},
        "default_parameters": dict(default_parameters or {}),
        "result_type": None,
        "result_attributes": None,
        "result_keys": None,
    }
    cfg.update(extra)
    return cfg


class NoConfPredictor(PredictorBase):
    """multiscale 模式但未覆写 get_conf：应走显式降级单次调用。"""

    predict_config = _config({"conf": 0.25})
    PARAM_MAP = {}

    def __init__(self):
        super().__init__()
        self.calls = []

    def _predict(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return {"det_score": 0.9}


class CustomConfPredictor(NoConfPredictor):
    """覆写 get_conf：具备多尺度扫描资格。"""

    def get_conf(self, attr_name="conf", data=None, **kwargs):
        return 0.9


class SinglePredictor(PredictorBase):
    predict_mode = "single"
    predict_config = _config({"imgsz": 320, "conf": 0.25})
    PARAM_MAP = {"size": "imgsz"}

    def __init__(self):
        super().__init__()
        self.calls = []

    def _predict(self, size, source=None, **kwargs):
        self.calls.append({"size": size, "source": source, "kwargs": kwargs})
        return {"size_seen": size}


class DirectPredictor(PredictorBase):
    predict_mode = "direct"
    predict_config = _config()
    AUX_INPUTS = ("kps", "bbox", "embedding")

    def __init__(self):
        super().__init__()
        self.calls = []

    def _predict(self, image, **kwargs):
        self.calls.append({"image": image, "kwargs": kwargs})
        return np.full(image.shape[:2], 0.5, dtype=np.float32)


class LazyAccessorPredictor(PredictorBase):
    """有 result_keys 但 __init__ 故意不调 _init_accessor。"""

    predict_mode = "single"
    predict_config = _config(
        {"imgsz": 320},
        result_keys={"det_score": float},
    )
    PARAM_MAP = {"size": "imgsz"}
    RESULT_MAP = {"conf": "det_score"}

    def _predict(self, size, source=None, **kwargs):
        return [{"det_score": 0.77}]


class ConfCapableFake(PredictorBase):
    """未覆写 get_conf，但 RESULT_MAP 含 conf + 已建 accessor：有提取能力。"""

    predict_config = _config({"imgsz": 320}, result_keys={"det_score": float})
    PARAM_MAP = {"size": "imgsz"}
    RESULT_MAP = {"conf": "det_score"}

    def __init__(self):
        super().__init__()
        self.sizes = []
        self._init_accessor()

    def _predict(self, size, source=None, **kwargs):
        self.sizes.append(size)
        return [{"det_score": 0.9}, {"det_score": 0.7}]


class TestGetConfDegradation(unittest.TestCase):
    def test_default_get_conf_returns_none_without_accessor(self):
        pred = NoConfPredictor()
        self.assertIsNone(pred.get_conf())
        self.assertIsNone(pred.get_conf("conf", data={"conf": 1.0}))

    def test_conf_capability_is_capability_based(self):
        # PU-0-FIX：闸门看能力（RESULT_MAP/accessor/覆写），不看“是否覆写”
        self.assertFalse(NoConfPredictor()._has_conf_capability())
        self.assertTrue(ConfCapableFake()._has_conf_capability())
        self.assertTrue(CustomConfPredictor()._has_conf_capability())

    def test_multiscale_without_conf_capability_degrades_with_size(self):
        pred = NoConfPredictor()
        src = np.zeros((32, 48, 3), dtype=np.uint8)
        out = pred.multiscale_predict(src, conf=0.25)
        self.assertEqual(out, {"det_score": 0.9})
        # 显式降级：恰好一次 _predict，且补 size 位置参数（默认 640，
        # 无任何 size 键时走 _resolve_fixed_size 兜底）
        self.assertEqual(len(pred.calls), 1)
        args, kwargs = pred.calls[0]
        self.assertEqual(args, (640,))
        self.assertIs(kwargs["source"], src)

    def test_conf_capable_subclass_enters_scan_via_default_get_conf(self):
        # 未覆写 get_conf 的子类经默认实现参与扫描：generic_segment_alg
        # 收到的是基类默认 get_conf，且能从 _predict 结果提取 [0.9, 0.7]
        pred = ConfCapableFake()
        pred.orig_size = (64, 64)
        captured = {}

        def fake_alg(**kwargs):
            captured.update(kwargs)
            result = kwargs["inference_func"](size=512, source=np.zeros((4, 4, 3), dtype=np.uint8))
            captured["extracted"] = kwargs["get_value_func"]("conf", data=result)
            return result, 0.9, 512, []

        from custom_nodes.ComfyUI_Hjh_nodes.vision_algorithm import inference as va_inf

        with mock.patch.object(va_inf, "generic_segment_alg", side_effect=fake_alg):
            out = pred.multiscale_predict(np.zeros((32, 48, 3), dtype=np.uint8))
        self.assertEqual(pred.sizes, [512])
        self.assertEqual(captured["get_value_func"].__func__, PredictorBase.get_conf)
        self.assertEqual(list(captured["extracted"]), [0.9, 0.7])
        self.assertEqual(out[0]["det_score"], 0.9)

    def test_multiscale_with_custom_get_conf_enters_scan(self):
        pred = CustomConfPredictor()
        pred.orig_size = (64, 64)
        captured = {}

        def fake_alg(**kwargs):
            captured.update(kwargs)
            return "BEST", 0.9, 640, []

        from custom_nodes.ComfyUI_Hjh_nodes.vision_algorithm import inference as va_inf

        with mock.patch.object(va_inf, "generic_segment_alg", side_effect=fake_alg):
            out = pred.multiscale_predict(np.zeros((32, 48, 3), dtype=np.uint8))
        self.assertEqual(out, "BEST")
        self.assertTrue(callable(captured["inference_func"]))
        self.assertTrue(callable(captured["get_value_func"]))
        self.assertEqual(captured["get_value_func"].__func__, CustomConfPredictor.get_conf)


class TestPredictModeDispatch(unittest.TestCase):
    def test_single_uses_fixed_size_from_default_parameters(self):
        pred = SinglePredictor()
        results = pred._predict_process(np.zeros((32, 48, 3), dtype=np.uint8))
        self.assertEqual(len(pred.calls), 1)
        self.assertEqual(pred.calls[0]["size"], 320)
        self.assertEqual(pred.calls[0]["source"].shape, (32, 48, 3))
        self.assertEqual(results, [{"size_seen": 320}])

    def test_single_honors_caller_size_via_param_map(self):
        pred = SinglePredictor()
        pred._predict_process(np.zeros((32, 48, 3), dtype=np.uint8), size=480)
        self.assertEqual(pred.calls[0]["size"], 480)

    def test_direct_passes_original_source_positionally_and_preserves_aux(self):
        pred = DirectPredictor()
        src = np.arange(32 * 48 * 3, dtype=np.uint8).reshape(32, 48, 3)
        snapshot = src.copy()
        kps = np.array([[1.0, 2.0], [3.0, 4.0]])
        embedding = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        results = pred._predict_process(src, kps=kps, embedding=embedding)
        self.assertEqual(len(pred.calls), 1)
        # 原始 source 同一对象直进，未经 _format_source 拆分/复制
        self.assertIs(pred.calls[0]["image"], src)
        self.assertIs(pred.calls[0]["kwargs"]["kps"], kps)
        self.assertIs(pred.calls[0]["kwargs"]["embedding"], embedding)
        # release_source_cache 未误清零用户原始数据
        self.assertTrue(np.array_equal(src, snapshot))
        self.assertEqual(len(results), 1)
        self.assertIsInstance(results[0], np.ndarray)

    def test_unknown_predict_mode_falls_back_to_multiscale(self):
        pred = NoConfPredictor()
        pred.predict_mode = "bogus"
        # 回退 multiscale 后仍走显式降级单次调用，不抛异常
        out = pred._dispatch_predict(np.zeros((2, 2, 3), dtype=np.uint8))
        self.assertEqual(out, {"det_score": 0.9})
        self.assertEqual(len(pred.calls), 1)


class TestAuxInputs(unittest.TestCase):
    def test_aux_inputs_not_filtered_and_not_in_defaults(self):
        pred = DirectPredictor()
        kps = np.zeros((5, 2))
        out = pred._prepare_kwargs(
            {"kps": kps, "bbox": [0, 0, 1, 1], "embedding": np.zeros(3),
             "conf": 0.5, "unknown_key": 1}
        )
        self.assertIs(out["kps"], kps)
        self.assertEqual(out["bbox"], [0, 0, 1, 1])
        self.assertIn("embedding", out)
        self.assertNotIn("conf", out)
        self.assertNotIn("unknown_key", out)
        self.assertNotIn("kps", pred.predict_config["default_parameters"])

    def test_non_aux_subclass_filters_aux_like_names(self):
        pred = NoConfPredictor()  # AUX_INPUTS 为空
        self.assertEqual(pred._prepare_kwargs({"kps": np.zeros(2)}), {})

    def test_batch_align_reuses_existing_mechanism_for_aux(self):
        pred = DirectPredictor()
        item = pred._get_current_item_args(
            ["kps"], 1, kps=[np.array([0]), np.array([1]), np.array([2])], conf=0.5
        )
        self.assertTrue(np.array_equal(item["kps"], np.array([1])))
        self.assertEqual(item["conf"], 0.5)


class TestPostProcessorPassthrough(unittest.TestCase):
    def test_format_results_preserves_ndarray_identity(self):
        a, b = np.zeros((2, 2)), np.ones((2, 2))
        out = PostProcessor.format_results([a, b])
        self.assertIs(out[0], a)
        self.assertIs(out[1], b)

    def test_format_results_preserves_tensor_identity(self):
        t = torch.zeros(2, 2)
        out = PostProcessor.format_results([t])
        self.assertIs(out[0], t)

    def test_format_results_preserves_tuple_identity(self):
        tup = ("female", "25")
        out = PostProcessor.format_results([tup])
        self.assertIs(out[0], tup)

    def test_format_results_preserves_single_element_tuple(self):
        mask = np.zeros((2, 2))
        tup = (mask,)
        out = PostProcessor.format_results([tup])
        self.assertIs(out[0], tup)

    def test_format_results_wraps_single_ndarray(self):
        arr = np.zeros((2, 2))
        out = PostProcessor.format_results(arr)
        self.assertEqual(len(out), 1)
        self.assertIs(out[0], arr)

    def test_format_results_still_stacks_dict_list(self):
        # _try_stack_values 会把同型数值堆叠为 np 数组，故按值逐项断言
        out = PostProcessor.format_results([[{"a": 1}, {"a": 2}]])
        self.assertEqual(len(out), 1)
        self.assertEqual(list(out[0]["a"]), [1, 2])

    def test_run_mask_sort_method_no_sort_no_index(self):
        a, b = np.zeros((2, 2)), np.ones((2, 2))
        out = PostProcessor.run([a, b], sort_method="mask", index=0)
        self.assertEqual(len(out), 2)
        self.assertIs(out[0], a)
        self.assertIs(out[1], b)

    def test_run_detects_mask_result_without_sort_or_index(self):
        a, b = np.zeros((2, 2)), np.ones((2, 2))
        # 即使误传 conf 排序与索引，掩码形态也直通
        out = PostProcessor.run([a, b], sort_method="conf", index=1)
        self.assertIs(out[0], a)
        self.assertIs(out[1], b)

    def test_single_index_and_mask_sort_guards(self):
        # run() 的入参校验不接受嵌套 list，故索引语义在 _single_index 层锁定；
        # mask 排序方法在 _single_sort 层也必须原样返回。
        d1, d2 = {"det_score": 0.1}, {"det_score": 0.9}
        self.assertIs(PostProcessor._single_index([d1, d2], 1), d2)
        self.assertIs(PostProcessor._single_index([d1, d2], None)[0], d1)
        items = [d1, d2]
        self.assertIs(PostProcessor._single_sort(items, "mask"), items)


class TestLazyAccessor(unittest.TestCase):
    def test_get_builds_accessor_lazily(self):
        pred = LazyAccessorPredictor()
        self.assertIsNone(pred.results_accessor)
        pred.get(np.zeros((32, 48, 3), dtype=np.uint8))
        self.assertIsNotNone(pred.results_accessor)
        self.assertTrue(pred.attr_mapping)
        first = pred.results_accessor
        pred._ensure_accessor()
        self.assertIs(pred.results_accessor, first)

    def test_non_structural_get_does_not_require_accessor(self):
        pred = DirectPredictor()  # predict_config 无 result_attributes/result_keys
        out = pred.get(np.zeros((32, 48, 3), dtype=np.uint8))
        self.assertIsNone(pred.results_accessor)
        self.assertEqual(len(out), 1)
        self.assertIsInstance(out[0], np.ndarray)


class TestRealSubclassSmoke(unittest.TestCase):
    """PU-0-FIX：真实子类冒烟（无权重，stub _predict）。

    锁定既有行为不被基类扩口径破坏：未覆写 get_conf 的 YOLO 系 /
    InsightFace 仍进多尺度扫描、accessor/get() 链路可用、节点形态
    get_box/get_conf/get_kps 不返 None。
    """

    def test_ultralytics_yolo_enters_scan_with_default_get_conf(self):
        from custom_nodes.ComfyUI_Hjh_nodes.predict.ultralytics_yolo import (
            UltralyticsYOLO,
        )

        yolo = UltralyticsYOLO()  # model_path=None：跳过权重加载
        self.assertTrue(yolo.results_accessor is not None)
        self.assertEqual(yolo.RESULT_MAP.get("conf"), "boxes,conf")
        self.assertTrue(yolo._has_conf_capability())
        yolo.orig_size = (64, 64)
        sizes = []

        def fake_predict(size, **kwargs):
            sizes.append(size)
            return "FAKE_RESULT"

        yolo._predict = fake_predict
        captured = {}

        def fake_alg(**kwargs):
            captured.update(kwargs)
            result = kwargs["inference_func"](size=640, source=np.zeros((4, 4, 3), dtype=np.uint8))
            # 默认 get_conf 对任意结果 best-effort，不抛异常
            captured["extracted"] = kwargs["get_value_func"]("conf", data=result)
            return result, 0.5, 640, []

        from custom_nodes.ComfyUI_Hjh_nodes.vision_algorithm import inference as va_inf

        with mock.patch.object(va_inf, "generic_segment_alg", side_effect=fake_alg):
            out = yolo.multiscale_predict(np.zeros((32, 48, 3), dtype=np.uint8))
        self.assertEqual(out, "FAKE_RESULT")
        self.assertEqual(sizes, [640])
        self.assertEqual(captured["get_value_func"].__func__, PredictorBase.get_conf)
        self.assertIsNone(captured["extracted"])

    def test_insightface_get_chain_and_dual_form_get_conf(self):
        from custom_nodes.ComfyUI_Hjh_nodes.predict.face_analysis import InsightFace

        face = InsightFace()  # 无权重实例化，仅建 accessor
        self.assertTrue(face.results_accessor is not None)
        self.assertEqual(face.RESULT_MAP.get("conf"), "det_score")
        self.assertTrue(face._has_conf_capability())

        def fake_predict(size, **kwargs):
            return [
                {"bbox": np.array([0.0, 0.0, 10.0, 10.0]), "det_score": 0.9,
                 "kps": np.zeros((5, 2)), "embedding": np.ones(512)},
                {"bbox": np.array([2.0, 2.0, 12.0, 12.0]), "det_score": 0.7,
                 "kps": np.zeros((5, 2)), "embedding": np.ones(512)},
            ]

        face._predict = fake_predict
        out = face.get(np.zeros((32, 48, 3), dtype=np.uint8))  # 真 generic_segment_alg 扫描
        self.assertTrue(len(out) >= 1)

        # 节点形态（face_nodes.py:86-89）：无 data，带 sort_method/index/dst_type
        confs = face.get_conf(sort_method="original", index=None, dst_type=None)
        boxes = face.get_box(sort_method="original", index=None, dst_type=None)
        kps = face.get_kps(sort_method="original", index=None, dst_type=None)
        self.assertIsNotNone(confs)
        self.assertIsNotNone(boxes)
        self.assertIsNotNone(kps)
        self.assertEqual(list(confs[0]), [0.9, 0.7])
        self.assertEqual(boxes[0].shape, (2, 4))
        self.assertEqual(len(kps), 1)

        # 扫描形态：带 data 提取单次结果
        self.assertEqual(list(face.get_conf("conf", data=face.results[0])), [0.9, 0.7])


if __name__ == "__main__":
    unittest.main()
