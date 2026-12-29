"""P2-CACHE：model_nodes 模型加载缓存与 IS_CHANGED 文件指纹验收门。

覆盖票面 §六：
1. 同参二次 load 不重建（ORT 单文件 / ultralytics / 目录型，身份 + 构造计数）
2. 路径 / provider / device 任一变化必重建
3. 文件替换失效：mtime 变更指纹不同且命中校验重建；同秒替换 ns 级用例 (M1)
4. 直连分支 (if_* 非空) 不查不写缓存，绑定上游对象
5. 失败口径：缺失文件 IS_CHANGED 返回 nan 不抛异常、load 原始异常直通；
   全量入参吸收 (M2)：宿主 f(**inputs) 方式调用 13 个 IS_CHANGED 不抛异常、
   FaceDetectionAdv None → nan
6. 计数 147 门由 test_dep_reg_degradation 单独守护（本文件不重复注册面）
7. 行为零漂移：返回元组结构 / 接口面 (INPUT_TYPES/RETURN_*/FUNCTION/CATEGORY) 不变，
   UnpackFaceModel 豁免 (无 IS_CHANGED、无缓存)

运行（自 ComfyUI 根用 python_comfy_env，分文件运行）::
    ../python_comfy_env/python.exe -m pytest \\
        custom_nodes/ComfyUI_Hjh_nodes/tests/test_model_load_cache.py -q
"""

import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

_COMFY_ROOT = Path(__file__).resolve().parents[3]
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))

import importlib  # noqa: E402
import types  # noqa: E402

# 环境缺 ultralytics 时 model_nodes 顶层三件套导入会失败（包 __init__ 以可选域
# 降级跳过注册）；测试只 patch 构造器，故先注入占位 stub 再导入真模块。
try:
    import ultralytics  # noqa: F401
except ImportError:  # pragma: no cover - 环境相关
    _stub = types.ModuleType("ultralytics")

    class _Placeholder:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("ultralytics stub：本测试应 patch 构造器")

    _stub.__version__ = "0.0.0-stub"
    _stub.YOLO = _Placeholder
    _stub.FastSAM = _Placeholder
    _stub.SAM = _Placeholder
    sys.modules.setdefault("ultralytics", _stub)

# 包 __init__ 将 model_nodes 属性覆盖为注册字典；import_module 取 sys.modules 真模块。
model_nodes = importlib.import_module("custom_nodes.ComfyUI_Hjh_nodes.model_nodes")
bg_remove = importlib.import_module(
    "custom_nodes.ComfyUI_Hjh_nodes.predict.bg_remove")
face_predict = importlib.import_module(
    "custom_nodes.ComfyUI_Hjh_nodes.predict.face_predict")
face_swap = importlib.import_module(
    "custom_nodes.ComfyUI_Hjh_nodes.predict.face_swap")
face_enhance = importlib.import_module(
    "custom_nodes.ComfyUI_Hjh_nodes.predict.face_enhance")
upscale_tile = importlib.import_module(
    "custom_nodes.ComfyUI_Hjh_nodes.predict.upscale_tile")

ALL_NODES = [
    model_nodes.InsightFaceModel,
    model_nodes.UnpackFaceModel,
    model_nodes.FaceDetectionAdvModel,
    model_nodes.FaceRecognitionModel,
    model_nodes.FaceLandmarkModel,
    model_nodes.YOLOSegmentModel,
    model_nodes.FastSAMModel,
    model_nodes.SAMModel,
    model_nodes.FaceParsingModel,
    model_nodes.GenderAgeModel,
    model_nodes.InswapperModel,
    model_nodes.FaceEnhanceModel,
    model_nodes.UpscaleOnnxModel,
    model_nodes.RembgONNXModel,
]

# 14 节点 load 签名参数名（改前冻结，行为零漂移锚点）
LOAD_PARAMS = {
    "InsightFaceModel": ["self", "libraries", "provider", "device"],
    "UnpackFaceModel": ["self", "insightface"],
    "FaceDetectionAdvModel": ["self", "provider", "device", "face_detection_model", "if_face_detection"],
    "FaceRecognitionModel": ["self", "face_recognition_model", "provider", "device", "if_face_recognition"],
    "FaceLandmarkModel": ["self", "face_landmark_model", "provider", "device", "if_face_landmark"],
    "YOLOSegmentModel": ["self", "model", "device"],
    "FastSAMModel": ["self", "model", "device"],
    "SAMModel": ["self", "model", "device"],
    "FaceParsingModel": ["self", "models_dir", "device"],
    "GenderAgeModel": ["self", "device", "gender_models_dir", "age_models_dir"],
    "InswapperModel": ["self", "inswapper_model", "provider", "device"],
    "FaceEnhanceModel": ["self", "face_enhance_model", "provider", "device"],
    "UpscaleOnnxModel": ["self", "upscale_onnx_model", "provider", "device"],
    "RembgONNXModel": ["self", "rembg_model", "provider", "device"],
}


@pytest.fixture(autouse=True)
def _clear_cache():
    model_nodes._MODEL_CACHE.clear()
    yield
    model_nodes._MODEL_CACHE.clear()


def _make_fake():
    """计数型替身类：每次构造记录实例，args/kwargs 随实例保存。"""
    calls = []

    class Fake:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            calls.append(self)

    Fake.calls = calls
    return Fake


def _touch(path, content=b"weights", ns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    if ns is not None:
        os.utime(path, ns=(ns, ns))
    return str(path)


def _is_nan(value):
    return isinstance(value, float) and math.isnan(value)


# ---------------------------------------------------------------- §六.1 命中
class TestSameParamsHit:
    def test_upscale_ort_same_params_returns_same_object(self, tmp_path, monkeypatch):
        fake = _make_fake()
        monkeypatch.setattr(upscale_tile, "UpscaleByOnnx", fake)
        model = _touch(tmp_path / "up.onnx")
        node = model_nodes.UpscaleOnnxModel()
        first = node.load(model, "CPUExecutionProvider", 0)
        second = node.load(model, "CPUExecutionProvider", 0)
        assert first[0] is second[0]
        assert len(fake.calls) == 1

    def test_rembg_ort_same_params_returns_same_object(self, tmp_path, monkeypatch):
        fake = _make_fake()
        monkeypatch.setattr(bg_remove, "RemoveBackground", fake)
        model = _touch(tmp_path / "rm.onnx")
        node = model_nodes.RembgONNXModel()
        assert node.load(model, "CPUExecutionProvider", 0)[0] is \
            node.load(model, "CPUExecutionProvider", 0)[0]
        assert len(fake.calls) == 1

    def test_yolo_ultralytics_same_params_returns_same_object(self, tmp_path, monkeypatch):
        fake = _make_fake()
        monkeypatch.setattr(model_nodes, "UltralyticsYOLO", fake)
        model = _touch(tmp_path / "yolo.pt")
        node = model_nodes.YOLOSegmentModel()
        assert node.load(model, "CPU")[0] is node.load(model, "CPU")[0]
        assert len(fake.calls) == 1
        # device 大小写归一化：CPU 与 cpu 同键命中
        assert node.load(model, "cpu")[0] is node.load(model, "CPU")[0]
        assert len(fake.calls) == 1

    @pytest.mark.parametrize(
        "node_cls, attr",
        [(model_nodes.FastSAMModel, "UltralyticsFastSAM"),
         (model_nodes.SAMModel, "SegmentorSAM")],
    )
    def test_ultralytics_trio_hit(self, node_cls, attr, tmp_path, monkeypatch):
        fake = _make_fake()
        monkeypatch.setattr(model_nodes, attr, fake)
        model = _touch(tmp_path / "m.pt")
        node = node_cls()
        assert node.load(model, "CUDA:0")[0] is node.load(model, "CUDA:0")[0]
        assert len(fake.calls) == 1

    def test_gender_age_dir_same_params_returns_same_object(self, tmp_path, monkeypatch):
        fake = _make_fake()
        monkeypatch.setattr(model_nodes, "GA_Analyzer", fake)
        gender = tmp_path / "gender"
        age = tmp_path / "age"
        _touch(gender / "g.bin")
        _touch(age / "a.bin")
        node = model_nodes.GenderAgeModel()
        first = node.load("cpu", str(gender), str(age))
        second = node.load("cpu", str(gender), str(age))
        assert first[0] is second[0]
        assert len(fake.calls) == 1

    def test_face_parsing_dir_same_params_returns_same_object(self, tmp_path, monkeypatch):
        fake = _make_fake()
        monkeypatch.setattr(model_nodes, "FaceParsing", fake)
        models_dir = tmp_path / "fp"
        _touch(models_dir / "cfg.json")
        node = model_nodes.FaceParsingModel()
        assert node.load(str(models_dir), "CPU")[0] is \
            node.load(str(models_dir), "CPU")[0]
        assert len(fake.calls) == 1


# --------------------------------------------------------- §六.2 参数变化重建
class TestParamChangeRebuild:
    def test_provider_change_rebuilds(self, tmp_path, monkeypatch):
        fake = _make_fake()
        monkeypatch.setattr(upscale_tile, "UpscaleByOnnx", fake)
        model = _touch(tmp_path / "up.onnx")
        node = model_nodes.UpscaleOnnxModel()
        a = node.load(model, "CPUExecutionProvider", 0)[0]
        b = node.load(model, "CUDAExecutionProvider", 0)[0]
        assert a is not b
        assert len(fake.calls) == 2

    def test_device_change_rebuilds(self, tmp_path, monkeypatch):
        fake = _make_fake()
        monkeypatch.setattr(model_nodes, "UltralyticsYOLO", fake)
        model = _touch(tmp_path / "yolo.pt")
        node = model_nodes.YOLOSegmentModel()
        assert node.load(model, "CPU")[0] is not node.load(model, "CUDA:0")[0]
        assert len(fake.calls) == 2

    def test_path_change_rebuilds(self, tmp_path, monkeypatch):
        fake = _make_fake()
        monkeypatch.setattr(bg_remove, "RemoveBackground", fake)
        node = model_nodes.RembgONNXModel()
        a = node.load(_touch(tmp_path / "a.onnx"), "CPUExecutionProvider", 0)[0]
        b = node.load(_touch(tmp_path / "b.onnx"), "CPUExecutionProvider", 0)[0]
        assert a is not b
        assert len(fake.calls) == 2

    def test_gender_age_device_change_rebuilds(self, tmp_path, monkeypatch):
        fake = _make_fake()
        monkeypatch.setattr(model_nodes, "GA_Analyzer", fake)
        gender = tmp_path / "gender"
        age = tmp_path / "age"
        _touch(gender / "g.bin")
        _touch(age / "a.bin")
        node = model_nodes.GenderAgeModel()
        a = node.load("cpu", str(gender), str(age))[0]
        b = node.load("cuda:0", str(gender), str(age))[0]
        assert a is not b
        assert len(fake.calls) == 2


# -------------------------------------------------------- §六.3 文件替换失效
class TestFileReplacement:
    def test_is_changed_equals_mtime_ns(self, tmp_path):
        path = _touch(tmp_path / "m.onnx", ns=1_700_000_000_123_456_789)
        got = model_nodes.UpscaleOnnxModel.IS_CHANGED(
            upscale_onnx_model=path, provider="CPUExecutionProvider", device=0)
        assert got == float(os.stat(path).st_mtime_ns)

    def test_is_changed_differs_after_mtime_change(self, tmp_path):
        path = _touch(tmp_path / "m.onnx", ns=1_700_000_000_000_000_000)
        before = model_nodes.RembgONNXModel.IS_CHANGED(
            rembg_model=path, provider="CPUExecutionProvider", device=0)
        os.utime(path, ns=(1_700_000_100_000_000_000, 1_700_000_100_000_000_000))
        after = model_nodes.RembgONNXModel.IS_CHANGED(
            rembg_model=path, provider="CPUExecutionProvider", device=0)
        assert before != after

    def test_same_second_ns_replacement_rebuilds(self, tmp_path, monkeypatch):
        """M1：同秒内不同纳秒 → 指纹必不同且 (a) 命中校验据此重建。"""
        fake = _make_fake()
        monkeypatch.setattr(upscale_tile, "UpscaleByOnnx", fake)
        path = _touch(tmp_path / "up.onnx", ns=1_700_000_000_100_000_000)
        node = model_nodes.UpscaleOnnxModel()
        first = node.load(path, "CPUExecutionProvider", 0)[0]

        fp_before = model_nodes.UpscaleOnnxModel.IS_CHANGED(
            upscale_onnx_model=path, provider="CPUExecutionProvider", device=0)
        # 秒部分相同，纳秒推进 100ms
        os.utime(path, ns=(1_700_000_000_200_000_000, 1_700_000_000_200_000_000))
        assert int(fp_before) // 10**9 == 1_700_000_000
        assert os.stat(path).st_mtime_ns // 10**9 == 1_700_000_000
        fp_after = model_nodes.UpscaleOnnxModel.IS_CHANGED(
            upscale_onnx_model=path, provider="CPUExecutionProvider", device=0)
        assert fp_before != fp_after

        second = node.load(path, "CPUExecutionProvider", 0)[0]
        assert second is not first
        assert len(fake.calls) == 2
        # 重建后以新指纹覆写：再次同参命中新实例
        assert node.load(path, "CPUExecutionProvider", 0)[0] is second
        assert len(fake.calls) == 2

    def test_dir_file_mtime_change_rebuilds(self, tmp_path, monkeypatch):
        fake = _make_fake()
        monkeypatch.setattr(model_nodes, "GA_Analyzer", fake)
        gender = tmp_path / "gender"
        age = tmp_path / "age"
        _touch(gender / "g.bin", ns=1_700_000_000_100_000_000)
        _touch(age / "a.bin", ns=1_700_000_000_100_000_000)
        node = model_nodes.GenderAgeModel()
        first = node.load("cpu", str(gender), str(age))[0]
        fp_before = model_nodes.GenderAgeModel.IS_CHANGED(
            gender_models_dir=str(gender), age_models_dir=str(age), device="cpu")
        os.utime(gender / "g.bin", ns=(1_700_000_000_200_000_000, 1_700_000_000_200_000_000))
        fp_after = model_nodes.GenderAgeModel.IS_CHANGED(
            gender_models_dir=str(gender), age_models_dir=str(age), device="cpu")
        assert fp_before != fp_after
        second = node.load("cpu", str(gender), str(age))[0]
        assert second is not first
        assert len(fake.calls) == 2

    def test_new_file_in_dir_changes_fingerprint(self, tmp_path):
        models_dir = tmp_path / "fp"
        _touch(models_dir / "a.bin")
        before = model_nodes.FaceParsingModel.IS_CHANGED(
            models_dir=str(models_dir), device="cpu")
        _touch(models_dir / "b.bin")
        after = model_nodes.FaceParsingModel.IS_CHANGED(
            models_dir=str(models_dir), device="cpu")
        assert before != after


# ------------------------------------------------------- §六.4 直连分支不污染
class TestDirectBranchBypass:
    def test_face_detection_adv_direct_bypasses_cache(self, tmp_path, monkeypatch):
        fake = _make_fake()
        monkeypatch.setattr(face_predict, "FaceDetectionAdvanced", fake)
        sentinel = object()
        node = model_nodes.FaceDetectionAdvModel()
        model = _touch(tmp_path / "det.onnx")
        a = node.load("CPUExecutionProvider", 0, face_detection_model=model,
                      if_face_detection=sentinel)[0]
        b = node.load("CPUExecutionProvider", 0, face_detection_model=model,
                      if_face_detection=sentinel)[0]
        assert a is not b  # 每次直连都新建包装，不复用
        assert all(call.kwargs.get("det_instance") is sentinel for call in fake.calls)
        assert len(model_nodes._MODEL_CACHE) == 0
        # 后续自建分支不受直连污染：仍按自建构造并入缓存
        c = node.load("CPUExecutionProvider", 0, face_detection_model=model)[0]
        d = node.load("CPUExecutionProvider", 0, face_detection_model=model)[0]
        assert c is d
        assert len(fake.calls) == 3

    def test_face_recognition_direct_bypasses_cache(self, tmp_path, monkeypatch):
        fake = _make_fake()
        monkeypatch.setattr(face_predict, "FaceRecognition", fake)
        sentinel = object()
        node = model_nodes.FaceRecognitionModel()
        model = _touch(tmp_path / "rec.onnx")
        node.load(model, "CPUExecutionProvider", 0, if_face_recognition=sentinel)
        node.load(model, "CPUExecutionProvider", 0, if_face_recognition=sentinel)
        assert len(fake.calls) == 2
        assert all(call.kwargs.get("insightface_recognition") is sentinel
                   for call in fake.calls)
        assert len(model_nodes._MODEL_CACHE) == 0

    def test_face_landmark_direct_bypasses_cache(self, tmp_path, monkeypatch):
        fake = _make_fake()
        monkeypatch.setattr(face_predict, "FaceLandmark", fake)
        sentinel = object()
        node = model_nodes.FaceLandmarkModel()
        model = _touch(tmp_path / "lm_3d.onnx")
        node.load(model, "CPUExecutionProvider", 0, if_face_landmark=sentinel)
        assert fake.calls[0].kwargs.get("insightface_landmark") is sentinel
        assert len(model_nodes._MODEL_CACHE) == 0

    def test_self_build_face_nodes_cached(self, tmp_path, monkeypatch):
        """自建分支走缓存（双分支三节点另一侧）。"""
        for cls, target, kw in [
            (model_nodes.FaceDetectionAdvModel, "FaceDetectionAdvanced",
             dict(face_detection_model=_touch(tmp_path / "det.onnx"))),
            (model_nodes.FaceRecognitionModel, "FaceRecognition",
             dict(face_recognition_model=_touch(tmp_path / "rec.onnx"))),
            (model_nodes.FaceLandmarkModel, "FaceLandmark",
             dict(face_landmark_model=_touch(tmp_path / "lm.onnx"))),
        ]:
            fake = _make_fake()
            monkeypatch.setattr(face_predict, target, fake)
            node = cls()
            if "face_detection_model" in kw:
                first = node.load("CPUExecutionProvider", 0, **kw)[0]
                second = node.load("CPUExecutionProvider", 0, **kw)[0]
            else:
                first = node.load(**kw, provider="CPUExecutionProvider", device=0)[0]
                second = node.load(**kw, provider="CPUExecutionProvider", device=0)[0]
            assert first is second, cls.__name__
            assert len(fake.calls) == 1, cls.__name__
            model_nodes._MODEL_CACHE.clear()


# ---------------------------------------------- §六.5 失败口径 + M2 全量入参吸收
class TestFailureAndFullKwargs:
    @pytest.mark.parametrize(
        "cls,kwargs",
        [
            (model_nodes.FaceDetectionAdvModel,
             {"provider": "CPUExecutionProvider", "device": 0, "if_face_detection": object()}),
            (model_nodes.FaceRecognitionModel,
             {"face_recognition_model": "/nope/rec.onnx", "provider": "CPUExecutionProvider",
              "device": 0, "if_face_recognition": object()}),
            (model_nodes.FaceLandmarkModel,
             {"face_landmark_model": "/nope/lm.onnx", "provider": "CPUExecutionProvider",
              "device": 0, "if_face_landmark": object()}),
            (model_nodes.YOLOSegmentModel, {"model": "/nope/y.pt", "device": "cpu"}),
            (model_nodes.FastSAMModel, {"model": "/nope/f.pt", "device": "cpu"}),
            (model_nodes.SAMModel, {"model": "/nope/s.pt", "device": "cpu"}),
            (model_nodes.FaceParsingModel, {"models_dir": "/nope/fp", "device": "cpu"}),
            (model_nodes.GenderAgeModel,
             {"device": "cpu", "gender_models_dir": "/nope/g", "age_models_dir": "/nope/a"}),
            (model_nodes.InswapperModel,
             {"inswapper_model": "/nope/in.onnx", "provider": "CPUExecutionProvider", "device": 0}),
            (model_nodes.FaceEnhanceModel,
             {"face_enhance_model": "/nope/fe.onnx", "provider": "CPUExecutionProvider", "device": 0}),
            (model_nodes.UpscaleOnnxModel,
             {"upscale_onnx_model": "/nope/up.onnx", "provider": "CPUExecutionProvider", "device": 0}),
            (model_nodes.RembgONNXModel,
             {"rembg_model": "/nope/r.onnx", "provider": "CPUExecutionProvider", "device": 0}),
        ],
    )
    def test_missing_file_is_changed_nan_no_raise_full_kwargs(self, cls, kwargs):
        # 宿主 f(**inputs) 全量传参（含可选链接）下不抛异常且返回 nan
        assert _is_nan(cls.IS_CHANGED(**kwargs))

    def test_face_detection_adv_none_is_nan(self):
        # optional 未传 / 显式 None 均返回 nan 不抛
        assert _is_nan(model_nodes.FaceDetectionAdvModel.IS_CHANGED(
            provider="CPUExecutionProvider", device=0))
        assert _is_nan(model_nodes.FaceDetectionAdvModel.IS_CHANGED(
            face_detection_model=None, provider="CPUExecutionProvider", device=0,
            if_face_detection=object()))

    def test_full_kwargs_fingerprint_correct(self, tmp_path):
        """全量入参调用指纹正确（非静默 nan）：各型取真实指纹。"""
        single = _touch(tmp_path / "s.onnx", ns=1_700_000_000_100_000_000)
        assert model_nodes.UpscaleOnnxModel.IS_CHANGED(
            upscale_onnx_model=single, provider="CPUExecutionProvider", device=0,
        ) == float(os.stat(single).st_mtime_ns)
        assert model_nodes.FaceDetectionAdvModel.IS_CHANGED(
            face_detection_model=single, provider="CPUExecutionProvider", device=0,
            if_face_detection=object(),
        ) == float(os.stat(single).st_mtime_ns)

        models_dir = tmp_path / "fp"
        _touch(models_dir / "cfg.json")
        fp = model_nodes.FaceParsingModel.IS_CHANGED(
            models_dir=str(models_dir), device="cpu")
        assert isinstance(fp, str) and len(fp) == 64  # sha256 hex

        gender, age = tmp_path / "g", tmp_path / "a"
        _touch(gender / "g.bin")
        _touch(age / "a.bin")
        ga = model_nodes.GenderAgeModel.IS_CHANGED(
            device="cpu", gender_models_dir=str(gender), age_models_dir=str(age))
        assert isinstance(ga, str) and ":" in ga

    def test_load_exception_passthrough_and_no_cache_poison(self, tmp_path, monkeypatch):
        bad = _make_fake()

        def boom(*args, **kwargs):
            raise RuntimeError("session build failed")

        monkeypatch.setattr(upscale_tile, "UpscaleByOnnx", boom)
        model = _touch(tmp_path / "up.onnx")
        with pytest.raises(RuntimeError, match="session build failed"):
            model_nodes.UpscaleOnnxModel().load(model, "CPUExecutionProvider", 0)
        assert len(model_nodes._MODEL_CACHE) == 0
        good = _make_fake()
        monkeypatch.setattr(upscale_tile, "UpscaleByOnnx", good)
        out = model_nodes.UpscaleOnnxModel().load(model, "CPUExecutionProvider", 0)
        assert out[0] is good.calls[0]


# ------------------------------------------------------------- InsightFace 缓存
class TestInsightFaceCache:
    def _patch_resolution(self, monkeypatch, tmp_path):
        # pick_dir 返回 (basedir, joined_path)；load 取第一元作 FaceAnalysis root。
        root = tmp_path / "insightface_root"
        _touch(root / "models" / "buffalo_l" / "det.onnx",
               ns=1_700_000_000_100_000_000)
        monkeypatch.setattr(model_nodes, "get_path",
                            lambda *a, **k: [str(root)])
        monkeypatch.setattr(
            model_nodes, "pick_dir",
            lambda basedirs, subdir: (str(root), os.path.join(str(root), subdir)))
        return root

    def test_insightface_hit_and_tuple_shape(self, tmp_path, monkeypatch):
        self._patch_resolution(monkeypatch, tmp_path)
        sentinel_session = SimpleNamespace(models={
            "detection": object(), "recognition": object(),
            "landmark_2d_106": object(), "landmark_3d_68": object(),
        })

        class FakeAnalyzer:
            calls = []

            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.session = sentinel_session
                FakeAnalyzer.calls.append(self)

        monkeypatch.setattr(model_nodes, "InsightFace", FakeAnalyzer)
        node = model_nodes.InsightFaceModel()
        first = node.load("buffalo_l", "CPUExecutionProvider", 0)
        second = node.load("buffalo_l", "CPUExecutionProvider", 0)
        assert first is second
        assert len(FakeAnalyzer.calls) == 1
        assert len(first) == 6
        assert first[0] is FakeAnalyzer.calls[0]
        assert first[1] is sentinel_session
        assert first[2] is sentinel_session.models["detection"]
        assert first[5] is sentinel_session.models["landmark_3d_68"]

    def test_insightface_is_changed_dir_fingerprint(self, tmp_path, monkeypatch):
        models_dir = self._patch_resolution(monkeypatch, tmp_path)
        fp = model_nodes.InsightFaceModel.IS_CHANGED(
            libraries="buffalo_l", provider="CPUExecutionProvider", device=0)
        assert isinstance(fp, str) and len(fp) == 64
        os.utime(models_dir / "models" / "buffalo_l" / "det.onnx",
                 ns=(1_700_000_000_200_000_000, 1_700_000_000_200_000_000))
        assert model_nodes.InsightFaceModel.IS_CHANGED(
            libraries="buffalo_l", provider="CPUExecutionProvider", device=0) != fp
        # 未知 libraries → nan 不抛
        assert _is_nan(model_nodes.InsightFaceModel.IS_CHANGED(
            libraries="unknown", provider="CPUExecutionProvider", device=0))

    def test_insightface_file_change_rebuilds(self, tmp_path, monkeypatch):
        models_dir = self._patch_resolution(monkeypatch, tmp_path)
        fake = _make_fake()

        class FakeAnalyzer:
            calls = []

            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.session = SimpleNamespace(models={
                    "detection": object(), "recognition": object(),
                    "landmark_2d_106": object(), "landmark_3d_68": object(),
                })
                FakeAnalyzer.calls.append(self)

        monkeypatch.setattr(model_nodes, "InsightFace", FakeAnalyzer)
        node = model_nodes.InsightFaceModel()
        first = node.load("buffalo_l", "CPUExecutionProvider", 0)
        os.utime(models_dir / "models" / "buffalo_l" / "det.onnx",
                 ns=(1_700_000_000_200_000_000, 1_700_000_000_200_000_000))
        second = node.load("buffalo_l", "CPUExecutionProvider", 0)
        assert second[0] is not first[0]
        assert len(FakeAnalyzer.calls) == 2


# ------------------------------------------------------------------ LRU 有界性
class TestLruBound:
    def test_maxsize_32_evicts_oldest(self, tmp_path, monkeypatch):
        fake = _make_fake()
        monkeypatch.setattr(bg_remove, "RemoveBackground", fake)
        node = model_nodes.RembgONNXModel()
        first_obj = None
        for i in range(33):
            obj = node.load(_touch(tmp_path / f"m{i}.onnx"),
                            "CPUExecutionProvider", 0)[0]
            if i == 0:
                first_obj = obj
        assert len(model_nodes._MODEL_CACHE) == 32
        assert len(fake.calls) == 33
        # 最老条目被淘汰：重载首模型重新构造
        again = node.load(str(tmp_path / "m0.onnx"), "CPUExecutionProvider", 0)[0]
        assert again is not first_obj
        assert len(fake.calls) == 34

    def test_cache_key_includes_class_name(self, tmp_path, monkeypatch):
        """同路径不同节点类不互相命中（键含节点类名）。"""
        fake_up = _make_fake()
        fake_rm = _make_fake()
        monkeypatch.setattr(upscale_tile, "UpscaleByOnnx", fake_up)
        monkeypatch.setattr(bg_remove, "RemoveBackground", fake_rm)
        model = _touch(tmp_path / "shared.onnx")
        up = model_nodes.UpscaleOnnxModel().load(
            model, "CPUExecutionProvider", 0)[0]
        rm = model_nodes.RembgONNXModel().load(
            model, "CPUExecutionProvider", 0)[0]
        assert up is not rm
        assert len(fake_up.calls) == 1 and len(fake_rm.calls) == 1


# ------------------------------------------------------------ §六.7 零漂移与豁免
class TestZeroDrift:
    def test_interface_faces_unchanged(self):
        import inspect

        for cls in ALL_NODES:
            assert cls.FUNCTION == "load", cls.__name__
            assert cls.CATEGORY == model_nodes.category_global, cls.__name__
            assert len(cls.RETURN_TYPES) == len(cls.RETURN_NAMES), cls.__name__
            params = list(inspect.signature(cls.load).parameters)
            assert params == LOAD_PARAMS[cls.__name__], cls.__name__

    def test_thirteen_is_changed_unpack_exempt(self):
        with_is_changed = [c for c in ALL_NODES if hasattr(c, "IS_CHANGED")]
        assert len(with_is_changed) == 13
        assert not hasattr(model_nodes.UnpackFaceModel, "IS_CHANGED")

    def test_unpack_load_behavior_preserved(self, monkeypatch):
        det, rec, lm2, lm3 = _make_fake(), _make_fake(), _make_fake(), _make_fake()
        monkeypatch.setattr(face_predict, "FaceDetection", det)
        monkeypatch.setattr(face_predict, "FaceRecognition", rec)
        monkeypatch.setattr(face_predict, "FaceLandmark", lm2)
        upstream = SimpleNamespace(session=SimpleNamespace(models={
            "detection": "DET", "recognition": "REC",
            "landmark_2d_106": "LM2", "landmark_3d_68": "LM3",
        }))
        out = model_nodes.UnpackFaceModel().load(upstream)
        assert len(out) == 4
        assert det.calls[0].kwargs["insightface_detection"] == "DET"
        assert rec.calls[0].kwargs["insightface_recognition"] == "REC"
        assert lm2.calls[0].kwargs["insightface_landmark"] == "LM2"
        assert lm2.calls[1].kwargs["insightface_landmark"] == "LM3"
        assert len(model_nodes._MODEL_CACHE) == 0  # 豁免：不入缓存

    def test_single_file_return_tuple_shape(self, tmp_path, monkeypatch):
        fake = _make_fake()
        monkeypatch.setattr(face_swap, "Inswapper", fake)
        out = model_nodes.InswapperModel().load(
            _touch(tmp_path / "in.onnx"), "CPUExecutionProvider", 0)
        assert isinstance(out, tuple) and len(out) == 1
        assert out[0] is fake.calls[0]

        fake2 = _make_fake()
        monkeypatch.setattr(face_enhance, "FaceEnhance", fake2)
        out2 = model_nodes.FaceEnhanceModel().load(
            _touch(tmp_path / "fe.onnx"), "CPUExecutionProvider", 0)
        assert isinstance(out2, tuple) and len(out2) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
