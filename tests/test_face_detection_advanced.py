"""PU-1：FaceDetectionAdvanced 独立入口冻结最小修复 + Result.sort 裁 A 修。

覆盖：
1. ``FaceDetection.Result.sort`` 六方法等价映射（original/conf/area/exact/
   confarea/confexact）与未知 method 抛 ValueError（活体 Sort.get_indices）。
2. ``create_by_face_list`` 非空脸单收口（face_nodes.py:197 路径，此前必崩）
   与 ``to_face_list`` 往返。
3. 构造两入口：ONNX 直载（位置参数 provider/device）+ ``det_instance`` 持有；
   ``_load`` 经 retinaface 复用通道不二次建会话；双指定/缺省报错。
4. ``full_size_alg``（步进 32 全扫，达 target_conf 提前返回）与
   ``segm_size_alg``（128 粗扫 + 邻段 32 精搜，无重复探测）。
5. 真实权重全链路冒烟（det_10g.onnx 在位时）：工厂实例化 →
   prepare_inputs → predict（大小图）→ FaceDetectorAdv.run 收口；
   内层 FaceDetection 直载 detect 回归（Unpack 三件套护栏）。

运行（自 ComfyUI 根用 python_embeded）::

    ./python_embeded/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_face_detection_advanced -v
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

_COMFY_ROOT = Path(__file__).resolve().parents[3]
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))

from custom_nodes.ComfyUI_Hjh_nodes.predict import face_predict  # noqa: E402
from custom_nodes.ComfyUI_Hjh_nodes.predict.face_predict import (  # noqa: E402
    FaceDetection,
    FaceDetectionAdvanced,
)

_WEIGHT = _COMFY_ROOT / "models" / "insightface" / "models" / "buffalo_l" / "det_10g.onnx"
_HAS_WEIGHT = _WEIGHT.is_file()


def _fixture():
    """三脸 fixture：面积 3000/4800/400，分数 0.9/0.7/0.95，kps 首值编码原序号。"""
    det = np.array(
        [
            [10.0, 20.0, 60.0, 80.0, 0.9],
            [100.0, 100.0, 160.0, 180.0, 0.7],
            [0.0, 0.0, 20.0, 20.0, 0.95],
        ],
        dtype=np.float32,
    )
    kps = np.arange(30, dtype=np.float32).reshape(3, 5, 2)
    return det, kps


class ResultSortTests(unittest.TestCase):
    def _order(self, method, det=None, kps=None):
        det, kps = _fixture() if det is None else (det, kps)
        result = FaceDetection.Result(det.copy(), kps.copy(), sort=method)
        return [int(v) for v in result.kps[:, 0, 0] // 10], result

    def test_original_keeps_input_order(self):
        order, _ = self._order("original")
        self.assertEqual(order, [0, 1, 2])

    def test_conf_descending(self):
        order, result = self._order("conf")
        self.assertEqual(order, [2, 0, 1])
        for got, want in zip(result.det[:, 4], [0.95, 0.9, 0.7]):
            self.assertAlmostEqual(float(got), want)

    def test_area_and_exact_descending_without_shape(self):
        for method in ("area", "exact"):
            order, _ = self._order(method)
            self.assertEqual(order, [1, 0, 2], method)

    def test_confarea_differs_from_area_when_score_flips(self):
        det = np.array(
            [[0.0, 0.0, 10.0, 10.0, 0.99], [0.0, 0.0, 20.0, 10.0, 0.4]],
            dtype=np.float32,
        )
        kps = np.arange(20, dtype=np.float32).reshape(2, 5, 2)
        area_order, _ = self._order("area", det, kps)
        confarea_order, _ = self._order("confarea", det, kps)
        self.assertEqual(area_order, [1, 0])  # 面积 200 > 100
        self.assertEqual(confarea_order, [0, 1])  # 面积*分数 99 > 80

    def test_confexact_matches_confarea_without_shape(self):
        confarea, _ = self._order("confarea")
        confexact, _ = self._order("confexact")
        self.assertEqual(confarea, confexact)

    def test_unknown_method_raises_value_error(self):
        det, kps = _fixture()
        with self.assertRaises(ValueError):
            FaceDetection.Result(det.copy(), kps.copy(), sort="bogus")

    def test_det_and_kps_indexed_in_sync_and_limit(self):
        det, kps = _fixture()
        result = FaceDetection.Result(det.copy(), kps.copy(), limit=2, sort="conf")
        self.assertEqual(result.length, 2)
        self.assertEqual(result.detections.shape, (2, 5))
        self.assertAlmostEqual(float(result.scores[0]), 0.95)

    def test_empty_result_is_none_safe(self):
        result = FaceDetection.Result(
            np.empty((0, 5), dtype=np.float32), np.empty((0, 5, 2), dtype=np.float32)
        )
        self.assertEqual(result.length, 0)
        self.assertTrue(result.is_None())
        self.assertEqual(result.to_face_list(), [])


class CreateByFaceListTests(unittest.TestCase):
    def test_nonempty_roundtrip(self):
        det, kps = _fixture()
        faces = FaceDetection.Result(det.copy(), kps.copy()).to_face_list()
        self.assertEqual(len(faces), 3)
        rebuilt = FaceDetection.Result.create_by_face_list(faces)
        self.assertEqual(rebuilt.detections.shape, (3, 5))
        self.assertEqual(rebuilt.bboxes.shape, (3, 4))
        self.assertEqual(rebuilt.scores.shape, (3,))
        self.assertEqual(rebuilt.kpss.shape, (3, 5, 2))
        np.testing.assert_array_equal(np.asarray(rebuilt.detections), det)
        np.testing.assert_array_equal(np.asarray(rebuilt.kpss), kps)


class _StubResult:
    """最小 Result 替身：只实现 algos 用到的 is_None/length/det/to_face_list。"""

    def __init__(self, scores):
        self.det = np.array(
            [[10.0, 10.0, 50.0, 50.0, float(s)] for s in scores], dtype=np.float32
        ).reshape(-1, 5)
        self.length = len(scores)

    def is_None(self):
        return self.length == 0

    def to_face_list(self):
        return [
            {
                "detection": row,
                "bbox": row[:4],
                "score": float(row[4]),
                "kps": np.zeros((5, 2), dtype=np.float32),
            }
            for row in self.det
        ]


class _FakeInner:
    """脚本化内层检测器：按方形画布边长返回预设最高置信度，记录探测序列。"""

    def __init__(self, conf_by_size):
        self.conf_by_size = dict(conf_by_size)
        self.calls = []

    def format_size(self, width, height):
        return (width + 31) // 32 * 32, (height + 31) // 32 * 32

    def format_scaled_size(self, input_size, target_size, side="long"):
        w, h = input_size
        n = max(h, w) if side == "long" else min(h, w)
        scale = target_size / n
        return self.format_size(int(w * scale), int(h * scale))

    def detect(self, source, input_size, **options):
        size = input_size[0]
        self.calls.append(size)
        conf = self.conf_by_size.get(size, 0.0)
        return _StubResult([conf] if conf > 0 else [])


def _make_adv(fake_inner):
    adv = object.__new__(FaceDetectionAdvanced)
    adv.name = "Face Detection Advanced"
    adv.session = fake_inner
    return adv


class SizeSearchAlgTests(unittest.TestCase):
    def test_full_size_alg_early_exit_at_target(self):
        fake = _FakeInner({256: 0.4, 288: 0.5, 320: 0.6, 352: 0.7, 384: 0.8})
        results, conf, best = _make_adv(fake).full_size_alg(
            np.zeros((64, 64, 3), dtype=np.uint8), 256, 1024, 0.75
        )
        self.assertEqual(best, 384)
        self.assertAlmostEqual(conf, 0.8)
        self.assertEqual(len(results), 1)
        self.assertEqual(fake.calls, [256, 288, 320, 352, 384])

    def test_full_size_alg_scans_all_when_below_target(self):
        fake = _FakeInner({256: 0.5, 288: 0.6, 320: 0.55})
        _, conf, best = _make_adv(fake).full_size_alg(
            np.zeros((64, 64, 3), dtype=np.uint8), 256, 320, 0.9
        )
        self.assertEqual(best, 288)
        self.assertAlmostEqual(conf, 0.6)
        self.assertEqual(fake.calls, [256, 288, 320])

    def test_segm_size_alg_coarse_then_refine_no_duplicates(self):
        fake = _FakeInner(
            {256: 0.3, 384: 0.6, 512: 0.65, 640: 0.5, 480: 0.92, 448: 0.7}
        )
        results, conf, best = _make_adv(fake).segm_size_alg(
            np.zeros((64, 64, 3), dtype=np.uint8), 256, 1024, 0.75
        )
        self.assertEqual(best, 480)
        self.assertAlmostEqual(conf, 0.92)
        self.assertEqual(len(results), 1)
        self.assertEqual(len(fake.calls), len(set(fake.calls)), "重复探测")
        self.assertIn(480, fake.calls)

    def test_segm_size_alg_coarse_early_exit_single_probe(self):
        fake = _FakeInner({256: 0.9})
        _, conf, best = _make_adv(fake).segm_size_alg(
            np.zeros((64, 64, 3), dtype=np.uint8), 256, 1024, 0.75
        )
        self.assertEqual(best, 256)
        self.assertAlmostEqual(conf, 0.9)
        self.assertEqual(fake.calls, [256])

    def test_predict_dispatches_and_returns_face_list(self):
        fake = _FakeInner({64: 0.85})
        res = _make_adv(fake).predict(
            np.zeros((64, 64, 3), dtype=np.uint8), conf=0.8, valid=False
        )
        self.assertIsInstance(res, list)
        self.assertEqual(len(res), 1)
        self.assertAlmostEqual(res[0]["score"], 0.85)
        res_fsp = _make_adv(fake).predict(
            np.zeros((64, 64, 3), dtype=np.uint8), conf=0.8, valid=True
        )
        self.assertEqual(len(res_fsp), 1)

    def test_predict_large_image_branch_bounds(self):
        fake = _FakeInner({})
        res = _make_adv(fake).predict(
            np.zeros((1400, 1600, 3), dtype=np.uint8), conf=0.8, valid=False
        )
        self.assertEqual(res, [])
        self.assertTrue(all(256 <= s <= 3328 for s in fake.calls))


class _FakeOrtInput:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class _FakeOrtSession:
    def __init__(self):
        self._inputs = [_FakeOrtInput("input", [1, 3, 640, 640])]
        self._outputs = [_FakeOrtInput(f"out{i}", [1, 1, 80, 80]) for i in range(15)]

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs


class ConstructionTests(unittest.TestCase):
    def test_det_instance_entry_holds_inner(self):
        fake = _FakeInner({})
        adv = FaceDetectionAdvanced(det_instance=fake)
        self.assertIs(adv.session, fake)
        self.assertEqual(adv.name, "Face Detection Advanced")

    def test_both_sources_rejected(self):
        with self.assertRaises(ValueError):
            FaceDetectionAdvanced("x.onnx", det_instance=_FakeInner({}))

    def test_missing_source_rejected(self):
        with self.assertRaises(ValueError):
            FaceDetectionAdvanced()

    def test_model_path_positional_uses_retinaface_shim(self):
        sentinel = _FakeOrtSession()
        with mock.patch.object(face_predict.ort, "InferenceSession", return_value=sentinel) as mocked:
            adv = FaceDetectionAdvanced("fake.onnx", "CPUExecutionProvider", 0)
        mocked.assert_called_once()
        self.assertIsInstance(adv.session, FaceDetection)
        self.assertIs(adv.session.session, sentinel)
        self.assertEqual(adv.session.fmc, 5)
        self.assertTrue(adv.session.use_kps)

    def test_model_path_device_none_tolerated(self):
        with mock.patch.object(face_predict.ort, "InferenceSession", return_value=_FakeOrtSession()):
            adv = FaceDetectionAdvanced("fake.onnx", "CPUExecutionProvider", None)
        self.assertIsInstance(adv.session, FaceDetection)


@unittest.skipUnless(_HAS_WEIGHT, "det_10g.onnx 不在位，跳过真实权重冒烟")
class RealWeightSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adv = FaceDetectionAdvanced(str(_WEIGHT), "CPUExecutionProvider", 0)

    def test_inner_detect_blank_returns_empty_result(self):
        inner = FaceDetection(str(_WEIGHT), "CPUExecutionProvider", 0)
        result = inner.detect(np.zeros((64, 64, 3), dtype=np.uint8), (256, 256))
        self.assertEqual(result.length, 0)
        self.assertTrue(result.is_None())

    def test_fixed_size_equivalence_blank(self):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        direct = self.adv.session.detect(img, (256, 256))
        self.assertEqual(direct.length, 0)
        self.assertEqual(self.adv.predict(img, conf=0.8, valid=False), [])
        self.assertEqual(self.adv.predict(img, conf=0.8, valid=True), [])

    def test_predict_large_image_branch(self):
        res = self.adv.predict(
            np.zeros((1400, 1600, 3), dtype=np.uint8), conf=0.8, valid=False
        )
        self.assertIsInstance(res, list)

    def test_factory_and_node_run_small_image(self):
        from custom_nodes.ComfyUI_Hjh_nodes.model_nodes import FaceDetectionAdvModel
        from custom_nodes.ComfyUI_Hjh_nodes.face_nodes import FaceDetectorAdv

        (factory_adv,) = FaceDetectionAdvModel().load(
            "CPUExecutionProvider", 0, face_detection_model=str(_WEIGHT)
        )
        self.assertIsInstance(factory_adv, FaceDetectionAdvanced)
        import torch

        image = torch.zeros((1, 64, 64, 3), dtype=torch.uint8)
        bboxes, kpss, scores, detections = FaceDetectorAdv().run(
            factory_adv, image, faces_limit=0, conf=0.8, nms_thresh=0.5,
            metric="default", valid=False,
        )
        # 节点按批逐图追加：单图无脸时四路各为 [None]
        self.assertEqual((bboxes, kpss, scores, detections), ([None], [None], [None], [None]))

    def test_unpack_three_builtins_importable(self):
        from custom_nodes.ComfyUI_Hjh_nodes.predict.face_predict import (
            FaceRecognition,
            FaceLandmark,
        )

        self.assertTrue(callable(FaceDetection.__init__))
        self.assertTrue(callable(FaceRecognition.__init__))
        self.assertTrue(callable(FaceLandmark.__init__))


if __name__ == "__main__":
    unittest.main()
