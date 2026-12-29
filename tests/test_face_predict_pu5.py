"""PU-5：``FaceRecognition`` / ``FaceLandmark`` 原地子类化 PredictorBase。

口径（审计关口 CONDITIONAL §7 六条必改点，逐条落实）：
1. 形态钉死：原地子类化，禁止 PU-4 式 Core 改名薄包装；``super().__init__()``
   先于 ``self.session`` 构造；``_load(...)`` 委托既有 classmethod ``load``，
   报错口径不变。
2. ``predict_mode = "direct"`` + AUX_INPUTS（FR ``("kps", "kpss")``、FL
   ``("bbox", "bboxes")``）；最小 ``predict_config``（result_attributes /
   result_keys 皆 None，不建访问器、不登记 conf 映射）；节点路径钉死
   ``prepare_inputs`` + ``m2o_predict``，不走基类 ``get()``；``_predict``
   单脸形态 ``(img, kps)`` / ``(img, bbox)``，``predict()`` 兼容入口委托
   ``_predict``，``m2o_predict`` 循环不变。
3. ``FaceLandmark.load`` 死代码处置 (a)：``_load`` 委托本类 classmethod
   ``load``，切断对 ``FaceRecognition.load`` 的跨类耦合。
4. 验收分层：结构/mock 级 + **runtime 真实双路径对拍**（真实
   ``FaceAnalysis(buffalo_l, CPU)`` 构造复用路径，禁止 mock 冒充）：
   FR 直载↔复用 embedding ``max abs diff == 0``；FL2d 直载↔复用 pred
   ``max abs diff == 0``；FL3d 仅复用路径冒烟 pred ``(68, 3)`` + pose
   ``(3,)``；**FL3d 直载显式排除**（``meanshape_68.pkl`` 缺位既存缺陷，
   测试只锁定其 ``FileNotFoundError`` 口径不变，不得列为通过项）。
5. ``from .predictor import PredictorBase`` 上移至文件顶部；零触碰
   ``FaceDetection`` / ``Result.sort`` / ``FaceDetectionAdvanced`` 与模块级
   几何函数。
6. 禁区零触碰：``predictor.py`` / ``face_nodes.py`` / ``model_nodes.py`` /
   ``__init__.py`` / ``utils/**`` / BiRefNet；不新增 registry 条目。

运行（自 ComfyUI 根用 python_embeded，分文件单进程）::

    ./python_embeded/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_face_predict_pu5 -v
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

from custom_nodes.ComfyUI_Hjh_nodes.predict.face_predict import (  # noqa: E402
    FaceLandmark,
    FaceRecognition,
)
from custom_nodes.ComfyUI_Hjh_nodes.predict.predictor import PredictorBase  # noqa: E402


def _bare_instance(cls):
    """绕过 ``__init__`` 造实例：仅用于不依赖会话状态的纯方法测试。"""
    return object.__new__(cls)


# ---------------------------------------------------------------------------
# 结构 / mock 级：子类化、模式、签名、委托、加载二元组、prepare_inputs
# ---------------------------------------------------------------------------

class StructureTests(unittest.TestCase):
    def test_both_are_predictor_base_subclasses(self):
        self.assertTrue(issubclass(FaceRecognition, PredictorBase))
        self.assertTrue(issubclass(FaceLandmark, PredictorBase))

    def test_predict_mode_direct_and_aux_inputs(self):
        self.assertEqual(FaceRecognition.predict_mode, "direct")
        self.assertEqual(FaceRecognition.AUX_INPUTS, ("kps", "kpss"))
        self.assertEqual(FaceLandmark.predict_mode, "direct")
        self.assertEqual(FaceLandmark.AUX_INPUTS, ("bbox", "bboxes"))

    def test_minimal_predict_config_no_accessor_no_conf_map(self):
        for cls in (FaceRecognition, FaceLandmark):
            cfg = cls.predict_config
            self.assertEqual(cfg["default_parameters"], {})
            self.assertIsNone(cfg["result_attributes"])
            self.assertIsNone(cfg["result_keys"])
            self.assertIsNone(cfg["result_type"])
            self.assertEqual(cls.PARAM_MAP, {})
            self.assertEqual(cls.RESULT_MAP, {})

    def test_init_signatures_preserved(self):
        sig = inspect.signature(FaceRecognition.__init__)
        self.assertEqual(
            list(sig.parameters),
            ["self", "model_path", "provider", "device", "insightface_recognition"],
        )
        self.assertIsNone(sig.parameters["model_path"].default)
        self.assertEqual(sig.parameters["provider"].default, "CUDAExecutionProvider")
        self.assertEqual(sig.parameters["device"].default, 0)
        self.assertIsNone(sig.parameters["insightface_recognition"].default)

        sig = inspect.signature(FaceLandmark.__init__)
        self.assertEqual(
            list(sig.parameters),
            ["self", "model_path", "provider", "device", "insightface_landmark"],
        )
        self.assertIsNone(sig.parameters["model_path"].default)
        self.assertEqual(sig.parameters["provider"].default, "CUDAExecutionProvider")
        self.assertEqual(sig.parameters["device"].default, 0)
        self.assertIsNone(sig.parameters["insightface_landmark"].default)

    def test_predict_and_load_split_signatures(self):
        self.assertEqual(
            list(inspect.signature(FaceRecognition._predict).parameters),
            ["self", "img", "kps"],
        )
        self.assertEqual(
            list(inspect.signature(FaceLandmark._predict).parameters),
            ["self", "img", "bbox"],
        )
        self.assertEqual(
            list(inspect.signature(FaceRecognition._load).parameters),
            ["self", "model_path", "provider", "device", "insightface_recognition"],
        )
        self.assertEqual(
            list(inspect.signature(FaceLandmark._load).parameters),
            ["self", "model_path", "provider", "device", "insightface_landmark"],
        )

    def test_predict_delegates_to__predict_fr(self):
        inst = _bare_instance(FaceRecognition)
        with mock.patch.object(
            FaceRecognition, "_predict", return_value="EMBEDDING"
        ) as mocked:
            self.assertEqual(inst.predict("IMG", "KPS"), "EMBEDDING")
            mocked.assert_called_once_with("IMG", "KPS")

    def test_predict_delegates_to__predict_fl(self):
        inst = _bare_instance(FaceLandmark)
        with mock.patch.object(
            FaceLandmark, "_predict", return_value=("PRED", None)
        ) as mocked:
            self.assertEqual(inst.predict("IMG", "BBOX"), ("PRED", None))
            mocked.assert_called_once_with("IMG", "BBOX")

    def test_m2o_predict_loops_through_predict_fr(self):
        inst = _bare_instance(FaceRecognition)
        with mock.patch.object(
            FaceRecognition, "predict", side_effect=["e1", "e2"]
        ) as mocked:
            self.assertEqual(inst.m2o_predict("IMG", ["k1", "k2"]), ["e1", "e2"])
            self.assertEqual(mocked.call_args_list, [mock.call("IMG", "k1"), mock.call("IMG", "k2")])

    def test_m2o_predict_returns_tuple_fl(self):
        inst = _bare_instance(FaceLandmark)
        with mock.patch.object(
            FaceLandmark, "predict", side_effect=[("p1", None), ("p2", None)]
        ):
            pred_list, pose_list = inst.m2o_predict("IMG", ["b1", "b2"])
            self.assertEqual(pred_list, ["p1", "p2"])
            self.assertIsNone(pose_list)  # 2d：无 pose 时第二元为 None（现状口径）

    def test__load_delegates_to_own_load_fr(self):
        sentinel = (SimpleNamespace(name="session"), SimpleNamespace(name="onnx"))
        with mock.patch.object(
            FaceRecognition, "load", return_value=sentinel
        ) as mocked:
            inst = _bare_instance(FaceRecognition)
            self.assertIs(
                inst._load("m.onnx", "CPUExecutionProvider", 3, "IF"), sentinel
            )
            mocked.assert_called_once_with(
                "m.onnx", "CPUExecutionProvider", 3, "IF"
            )

    def test__load_delegates_to_own_load_fl_not_face_recognition(self):
        """必改点 3 处置 (a)：FL 的 _load 只调本类 load，绝不跨调 FR.load。"""
        sentinel = (SimpleNamespace(name="session"), SimpleNamespace(name="onnx"))
        with mock.patch.object(FaceLandmark, "load", return_value=sentinel) as own, \
                mock.patch.object(FaceRecognition, "load") as other:
            inst = _bare_instance(FaceLandmark)
            self.assertIs(
                inst._load("m.onnx", "CPUExecutionProvider", 3, "IF"), sentinel
            )
            own.assert_called_once_with("m.onnx", "CPUExecutionProvider", 3, "IF")
            other.assert_not_called()

    def test_load_reuse_path_returns_session_and_none(self):
        """复用构造：不读文件，第二元为 None（二元组形状保真）。"""
        fake_session = SimpleNamespace(name="if-session")
        fake_submodel = SimpleNamespace(session=fake_session)
        session, onnx_model = FaceRecognition.load(
            model_path=None,
            provider="CPUExecutionProvider",
            device=0,
            insightface_recognition=fake_submodel,
        )
        self.assertIs(session, fake_session)
        self.assertIsNone(onnx_model)

        session, onnx_model = FaceLandmark.load(
            model_path=None,
            provider="CPUExecutionProvider",
            device=0,
            insightface_landmark=fake_submodel,
        )
        self.assertIs(session, fake_session)
        self.assertIsNone(onnx_model)

    def test_prepare_inputs_fr_torch_clone_numpy(self):
        img = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
        kps = torch.arange(10, dtype=torch.float32).reshape(5, 2)
        img_np, kps_np = _bare_instance(FaceRecognition).prepare_inputs(img, kps)
        self.assertIsInstance(img_np, np.ndarray)
        self.assertIsInstance(kps_np, np.ndarray)
        np.testing.assert_array_equal(img_np, img.numpy())
        np.testing.assert_array_equal(kps_np, kps.numpy())

    def test_prepare_inputs_fl_bbox_three_branches(self):
        inst = _bare_instance(FaceLandmark)
        img = torch.zeros((4, 4, 3), dtype=torch.float32)

        _, bbox_np = inst.prepare_inputs(img, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        self.assertIsInstance(bbox_np, np.ndarray)
        np.testing.assert_array_equal(bbox_np, np.array([1.0, 2.0, 3.0, 4.0]))

        _, bbox_np = inst.prepare_inputs(img, [[1.0, 2.0, 3.0, 4.0]])
        self.assertIsInstance(bbox_np, np.ndarray)
        np.testing.assert_array_equal(bbox_np, np.array([[1.0, 2.0, 3.0, 4.0]]))

        arr = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32)
        _, bbox_np = inst.prepare_inputs(img, arr)
        self.assertIs(bbox_np, arr)  # ndarray 分支原样透传（现状口径）


# ---------------------------------------------------------------------------
# runtime 双路径对拍：真实权重 + 真实 FaceAnalysis 复用构造（非 mock）
# ---------------------------------------------------------------------------

_BUFFALO_L = _COMFY_ROOT / "models" / "insightface" / "models" / "buffalo_l"
_REQUIRED_ONNX = ("w600k_r50.onnx", "2d106det.onnx", "1k3d68.onnx")


def _synthetic_image():
    yy, xx = np.mgrid[0:200, 0:200]
    return np.stack(
        [xx / 199.0, yy / 199.0, (xx + yy) / 398.0], axis=-1
    ).astype(np.float32)


_KPS = np.array(
    [[60.0, 80.0], [140.0, 80.0], [100.0, 110.0], [70.0, 145.0], [130.0, 145.0]],
    dtype=np.float32,
)
_BBOX = np.array([40.0, 40.0, 160.0, 160.0], dtype=np.float32)


@unittest.skipUnless(
    all((_BUFFALO_L / name).is_file() for name in _REQUIRED_ONNX),
    f"buffalo_l 权重缺位（{_BUFFALO_L}），runtime 对拍跳过",
)
class RuntimeParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:  # pragma: no cover - 环境缺依赖时整体跳过
            raise unittest.SkipTest(f"insightface 不可用: {exc}")
        cls.app = FaceAnalysis(
            name="buffalo_l",
            root=str(_COMFY_ROOT / "models" / "insightface"),
            providers=["CPUExecutionProvider"],
        )
        cls.app.prepare(ctx_id=0)
        cls.img = _synthetic_image()

    def test_fr_direct_vs_reuse_embedding_diff_zero(self):
        direct = FaceRecognition(
            str(_BUFFALO_L / "w600k_r50.onnx"), "CPUExecutionProvider", 0
        )
        reuse = FaceRecognition(
            insightface_recognition=self.app.models["recognition"]
        )
        e_direct = direct.predict(self.img, _KPS)
        e_reuse = reuse.predict(self.img, _KPS)
        self.assertEqual(e_direct.shape, (512,))
        self.assertEqual(e_reuse.shape, (512,))
        self.assertEqual(float(np.max(np.abs(e_direct - e_reuse))), 0.0)
        # 两路元数据一致（直载扫图判定 == 复用拷贝子模型归一参数）
        self.assertEqual(direct.input_size, (112, 112))
        self.assertEqual(reuse.input_size, (112, 112))
        self.assertEqual(direct.input_mean, reuse.input_mean)
        self.assertEqual(direct.input_std, reuse.input_std)

    def test_fl2d_direct_vs_reuse_pred_diff_zero(self):
        direct = FaceLandmark(
            str(_BUFFALO_L / "2d106det.onnx"), "CPUExecutionProvider", 0
        )
        reuse = FaceLandmark(
            insightface_landmark=self.app.models["landmark_2d_106"]
        )
        p_direct, pose_direct = direct.predict(self.img, _BBOX)
        p_reuse, pose_reuse = reuse.predict(self.img, _BBOX)
        self.assertEqual(p_direct.shape, (106, 2))
        self.assertEqual(p_reuse.shape, (106, 2))
        self.assertIsNone(pose_direct)
        self.assertIsNone(pose_reuse)
        self.assertEqual(float(np.max(np.abs(p_direct - p_reuse))), 0.0)
        self.assertEqual(direct.input_size, (192, 192))
        self.assertEqual(reuse.input_size, (192, 192))
        self.assertEqual((direct.lmk_num, direct.lmk_dim, direct.require_pose), (106, 2, False))

    def test_fl3d_reuse_path_smoke_only(self):
        """FL3d 仅验收复用路径：pred (68,3) + pose (3,)。"""
        reuse = FaceLandmark(
            insightface_landmark=self.app.models["landmark_3d_68"]
        )
        pred, pose = reuse.predict(self.img, _BBOX)
        self.assertEqual(pred.shape, (68, 3))
        self.assertIsNotNone(pose)
        self.assertEqual(pose.shape, (3,))
        self.assertEqual((reuse.lmk_num, reuse.lmk_dim, reuse.require_pose), (68, 3, True))

    def test_fl3d_direct_excluded_existing_defect_raises_filenotfound(self):
        """显式排除登记：FL3d 直载因 meanshape_68.pkl 缺位崩溃（既存缺陷，
        与子类化无关）。此处只锁定 FileNotFoundError 口径不变——不是通过项。"""
        with self.assertRaises(FileNotFoundError) as ctx:
            FaceLandmark(
                str(_BUFFALO_L / "1k3d68.onnx"), "CPUExecutionProvider", 0
            )
        self.assertIn("meanshape_68.pkl", str(ctx.exception))

    def test_node_path_prepare_inputs_m2o_predict_fr(self):
        fr = FaceRecognition(
            insightface_recognition=self.app.models["recognition"]
        )
        img_np, kps_np = fr.prepare_inputs(
            torch.from_numpy(self.img), torch.from_numpy(_KPS)
        )
        embeddings = fr.m2o_predict(img_np, [kps_np])
        self.assertEqual(len(embeddings), 1)
        self.assertEqual(embeddings[0].shape, (512,))

    def test_node_path_prepare_inputs_m2o_predict_fl2d(self):
        fl = FaceLandmark(
            insightface_landmark=self.app.models["landmark_2d_106"]
        )
        img_np, bboxes = fl.prepare_inputs(
            torch.from_numpy(self.img), [[40.0, 40.0, 160.0, 160.0]]
        )
        pred_list, pose_list = fl.m2o_predict(img_np, bboxes)
        self.assertEqual(len(pred_list), 1)
        self.assertEqual(pred_list[0].shape, (106, 2))
        self.assertIsNone(pose_list)


if __name__ == "__main__":
    unittest.main()
