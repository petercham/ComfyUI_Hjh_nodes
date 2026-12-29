import hashlib
import math
import os
from collections import OrderedDict

import torch
# 检测有哪些可用设备，仅支持CUDA和CPU
cuda_nums = torch.cuda.device_count() if torch.cuda.is_available() else 0
cuda_devices = [i for i in range(cuda_nums)] if cuda_nums >0 else [None]

import onnxruntime as ort
from .utils.logger import logger

providers = []
if torch.cuda.is_available():
    print(f"ort.get_available_providers: {ort.get_available_providers()}")
    if 'CUDAExecutionProvider' in ort.get_available_providers():
        providers.append('CUDAExecutionProvider')
    else:
        logger.warning("CUDA is not available on your system. Please install CUDA or use a different device.")
providers.append('CPUExecutionProvider')

available_devices = [f"CUDA:{i}" for i in range(cuda_nums)]

# 判断是否支持 MPS（苹果芯片的 GPU）
if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    available_devices.append("MPS")

available_devices.append("CPU")


from .predict.face_analysis import InsightFace
from .predict.ultralytics_yolo import UltralyticsYOLO
from .predict.ultralytics_fastsam import UltralyticsFastSAM
from .predict.ultralytics_sam import SegmentorSAM
from .predict.gender_age_analyzer import GA_Analyzer
from .predict.face_parsing import FaceParsing

from .utils.path_utils import get_path, pick_dir

category_global = "HJH-Tools 🎨/Model"


# --- P2-CACHE: 模型加载进程级有界 LRU 缓存 + 文件指纹 (b) 主干 ---
# (a) 命中须叠加同一文件指纹校验防陈旧；(b) IS_CHANGED 与 (a) 命中校验共用
# 本节指纹函数，口径单一真源。直连分支 (if_* 非空) 跳过缓存；UnpackFaceModel 豁免。
_MODEL_CACHE_MAXSIZE = 32
# key -> (load 返回元组, 构建时文件指纹)。淘汰仅丢引用，不主动释放会话。
_MODEL_CACHE = OrderedDict()


def _file_fingerprint(path):
    """单文件指纹：float(st_mtime_ns)，纳秒精度 (M1)。任何失败返回 float("nan")。"""
    try:
        if not isinstance(path, (str, os.PathLike)) or not path:
            return float("nan")
        return float(os.stat(path).st_mtime_ns)
    except Exception:
        return float("nan")


def _dir_fingerprint(dirpath):
    """目录指纹：递归全部文件 (相对路径, mtime_ns) 排序后 sha256 hex。失败返回 nan。"""
    try:
        if not isinstance(dirpath, (str, os.PathLike)) or not dirpath:
            return float("nan")
        if not os.path.isdir(dirpath):
            return float("nan")

        def _onerror(err):
            raise err

        entries = []
        for root, dirs, files in os.walk(dirpath, onerror=_onerror):
            dirs.sort()
            for fname in sorted(files):
                full = os.path.join(root, fname)
                entries.append((os.path.relpath(full, dirpath), os.stat(full).st_mtime_ns))
        entries.sort(key=lambda item: item[0])
        digest = hashlib.sha256()
        for rel, mtime_ns in entries:
            digest.update(f"{rel}:{mtime_ns}\n".encode("utf-8"))
        return digest.hexdigest()
    except Exception:
        return float("nan")


def _combined_dir_fingerprint(*dirpaths):
    """多目录指纹：各目录指纹分别计算后拼接；任一失败整体返回 nan。"""
    parts = [_dir_fingerprint(p) for p in dirpaths]
    if any(isinstance(p, float) and math.isnan(p) for p in parts):
        return float("nan")
    return ":".join(parts)


def _fingerprint_equal(a, b):
    """指纹相等判定：任一为 nan 视为不一致 (保守重建，不命中陈旧条目)。"""
    if isinstance(a, float) and math.isnan(a):
        return False
    if isinstance(b, float) and math.isnan(b):
        return False
    return a == b


def _norm_path(path):
    """缓存键路径归一化：取绝对路径字符串，非路径原样返回。"""
    try:
        if isinstance(path, (str, os.PathLike)):
            return os.path.abspath(os.fspath(path))
    except Exception:
        pass
    return path


def _norm_device(device):
    """缓存键设备归一化：字符串统一 .lower()，其余类型 (int/None) 原样。"""
    return device.lower() if isinstance(device, str) else device


def _cached_load(key, fingerprint, builder):
    """有界 LRU 查/写：命中且指纹一致才复用，否则重建并覆写。

    builder 抛异常时原样直通且不写缓存，与改前 load 行为一致。
    """
    entry = _MODEL_CACHE.get(key)
    if entry is not None:
        cached_value, cached_fingerprint = entry
        if _fingerprint_equal(cached_fingerprint, fingerprint):
            _MODEL_CACHE.move_to_end(key)
            return cached_value
    value = builder()
    _MODEL_CACHE[key] = (value, fingerprint)
    _MODEL_CACHE.move_to_end(key)
    while len(_MODEL_CACHE) > _MODEL_CACHE_MAXSIZE:
        _MODEL_CACHE.popitem(last=False)
    return value


class InsightFaceModel:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                "libraries":(["buffalo_l", "antelopev2"], ),
                "provider":(providers, ),
                "device":(cuda_devices,),
        }}

    RETURN_TYPES = ("INSIGHTFACE","INSIGHTFACE","FACEDETECTION","FACERECOGNITION","FACELANDMARK","FACELANDMARK",)
    RETURN_NAMES = ("InsightFace","insightface_orig","if_face_detection","if_face_recognition","if_face_landmark_2d","if_face_landmark_3d",)
    FUNCTION = "load"
    CATEGORY = category_global

    @classmethod
    def IS_CHANGED(cls, libraries, **kwargs):
        # libraries 本身是字面输入已由宿主签名覆盖；指纹只管解析后 models_dir 文件面。
        try:
            if libraries == "buffalo_l":
                name = "buffalo_l"
            elif libraries == "antelopev2":
                name = "antelopev2"
            else:
                return float("nan")
            paths = get_path("insightface")
            models_dir, _ = pick_dir(paths, "models/" + name)
            return _dir_fingerprint(models_dir)
        except Exception:
            return float("nan")

    def load(self, libraries, provider, device):
        # 根据用户选择设置 name 参数
        if libraries == "buffalo_l":
            name = "buffalo_l"
        elif libraries == "antelopev2":
            name = "antelopev2"

        paths = get_path("insightface")
        models_dir,_ = pick_dir(paths,"models/"+name)

        def _build():
            analyzer = InsightFace(model_path=models_dir, name=name, providers=provider, ctx_id=device)

            insightface = analyzer.session

            face_detection = insightface.models["detection"]
            face_recognition = insightface.models["recognition"]
            face_landmark_2d = insightface.models["landmark_2d_106"]
            face_landmark_3d = insightface.models["landmark_3d_68"]

            logger.debug(f"InsightFaceModel.load analyzer name: {name}, root: {models_dir}, providers: {[provider]}")
            return (analyzer,insightface,face_detection,face_recognition,face_landmark_2d,face_landmark_3d)

        return _cached_load(
            ("InsightFaceModel", name, _norm_path(models_dir), provider, _norm_device(device)),
            _dir_fingerprint(models_dir),
            _build,
        )


class UnpackFaceModel:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
                "required": {
                "insightface": ("INSIGHTFACE", {}),
            },
        }

    RETURN_TYPES = ("FACEDETECTION","FACERECOGNITION","FACELANDMARK","FACELANDMARK",)
    RETURN_NAMES = ("face_detection","face_recognition","face_landmark_2d","face_landmark_3d",)
    FUNCTION = "load"
    CATEGORY = category_global

    def load(self, insightface):
        from .predict.face_predict import FaceDetection
        from .predict.face_predict import FaceRecognition
        from .predict.face_predict import FaceLandmark


        detection = FaceDetection(insightface_detection=insightface.session.models["detection"])
        recognition = FaceRecognition(insightface_recognition=insightface.session.models["recognition"])
        landmark_2d = FaceLandmark(insightface_landmark=insightface.session.models["landmark_2d_106"])
        landmark_3d = FaceLandmark(insightface_landmark=insightface.session.models["landmark_3d_68"])

        return detection,recognition,landmark_2d,landmark_3d


class FaceDetectionAdvModel:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        # model_dirs = get_path("insightface","models/detection")
        # files = []
        #for dir in model_dirs: 
        #    files += [os.path.join(dir, f) for f in os.listdir(dir) if os.path.isfile(os.path.join(dir, f))]
        files = get_path("insightface","models/buffalo_l","det_10g.onnx")

        return {
                "required": {
                    "provider":(providers,),
                    "device":(cuda_devices,),
                },
                "optional":{
                    "face_detection_model": (files,),
                    "if_face_detection":("FACEDETECTION",{}),
                }
        }

    RETURN_TYPES = ("FACEDETECTION",)
    RETURN_NAMES = ("face_detection_adv",)
    FUNCTION = "load"
    CATEGORY = category_global

    @classmethod
    def IS_CHANGED(cls, face_detection_model=None, **kwargs):
        # face_detection_model 为 optional：None 时返回 nan，不抛异常。
        return _file_fingerprint(face_detection_model)

    def load(self, provider, device, face_detection_model=None, if_face_detection=None):
        from .predict.face_predict import FaceDetectionAdvanced

        if if_face_detection is not None:
            # 直连分支借用上游会话，不查不写缓存。
            return FaceDetectionAdvanced(det_instance = if_face_detection),
        return _cached_load(
            ("FaceDetectionAdvModel", _norm_path(face_detection_model), provider, _norm_device(device)),
            _file_fingerprint(face_detection_model),
            lambda: (FaceDetectionAdvanced(face_detection_model, provider, device),),
        )


class FaceRecognitionModel:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        model_dirs = get_path("insightface","models/embedding")
        files = []
        for dir in model_dirs: 
            files += [os.path.join(dir, f) for f in os.listdir(dir) if os.path.isfile(os.path.join(dir, f))]

        return {
                "required": {
                    "face_recognition_model": (files,),
                    "provider":(providers,),
                    "device":(cuda_devices,),
                },
                "optional":{
                    "if_face_recognition":("FACERECOGNITION",{}),
                }
        }

    RETURN_TYPES = ("FACERECOGNITION",)
    RETURN_NAMES = ("face_recognition",)
    FUNCTION = "load"
    CATEGORY = category_global

    @classmethod
    def IS_CHANGED(cls, face_recognition_model, **kwargs):
        return _file_fingerprint(face_recognition_model)

    def load(self, face_recognition_model, provider, device, if_face_recognition=None):
        from .predict.face_predict import FaceRecognition

        if if_face_recognition is not None:
            # 直连分支借用上游会话，不查不写缓存。
            return FaceRecognition(insightface_recognition=if_face_recognition),
        return _cached_load(
            ("FaceRecognitionModel", _norm_path(face_recognition_model), provider, _norm_device(device)),
            _file_fingerprint(face_recognition_model),
            lambda: (FaceRecognition(face_recognition_model, provider, device),),
        )


class FaceLandmarkModel:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        files = get_path("insightface","models/landmark", suffix=".onnx")
        # files = []
        # for dir in model_dirs: 
        #     files += [os.path.join(dir, f) for f in os.listdir(dir) if os.path.isfile(os.path.join(dir, f))]

        return {
                "required": {
                    "face_landmark_model": (files,),
                    "provider":(providers,),
                    "device":(cuda_devices,),
                },
                "optional":{
                    "if_face_landmark":("FACELANDMARK",{}),
                }
        }

    RETURN_TYPES = ("FACELANDMARK",)
    RETURN_NAMES = ("face_landmark",)
    FUNCTION = "load"
    CATEGORY = category_global

    @classmethod
    def IS_CHANGED(cls, face_landmark_model, **kwargs):
        return _file_fingerprint(face_landmark_model)

    def load(self, face_landmark_model, provider, device, if_face_landmark=None):
        from .predict.face_predict import FaceLandmark

        if if_face_landmark is not None:
            # 直连分支借用上游会话，不查不写缓存（原双支返回同一构造）。
            return FaceLandmark(insightface_landmark=if_face_landmark),
        return _cached_load(
            ("FaceLandmarkModel", _norm_path(face_landmark_model), provider, _norm_device(device)),
            _file_fingerprint(face_landmark_model),
            lambda: (FaceLandmark(face_landmark_model, provider, device),),
        )


class YOLOSegmentModel:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        model_dirs = get_path("ultralytics","segm")
        files = []
        for dir in model_dirs: 
            files += [os.path.join(dir, f) for f in os.listdir(dir) if os.path.isfile(os.path.join(dir, f))]


        return {
            "required": {
                "model": (files,),
                "device":(available_devices,{}),
            },
        }

    RETURN_TYPES = ("YOLOSeg",)
    RETURN_NAMES = ("YOLO_Segment_Model",)

    FUNCTION = "load"

    CATEGORY = category_global

    @classmethod
    def IS_CHANGED(cls, model, **kwargs):
        return _file_fingerprint(model)

    def load(self, model, device):
        device = device.lower()  # 将 device 转为小写
        return _cached_load(
            ("YOLOSegmentModel", _norm_path(model), _norm_device(device)),
            _file_fingerprint(model),
            lambda: (UltralyticsYOLO(model_path=model, device=device),),
        )
    

class FastSAMModel:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        model_dirs = get_path("ultralytics","fastsam")
        files = []
        for dir in model_dirs: 
            files += [os.path.join(dir, f) for f in os.listdir(dir) if os.path.isfile(os.path.join(dir, f))]


        return {
            "required": {
                "model": (files,),
                "device":(available_devices,{}),
            },
        }

    RETURN_TYPES = ("FASTSAM",)
    RETURN_NAMES = ("FastSAM_model",)

    FUNCTION = "load"
  
    CATEGORY = category_global

    @classmethod
    def IS_CHANGED(cls, model, **kwargs):
        return _file_fingerprint(model)

    def load(self, model, device):
        device = device.lower()  # 将 device 转为小写
        return _cached_load(
            ("FastSAMModel", _norm_path(model), _norm_device(device)),
            _file_fingerprint(model),
            lambda: (UltralyticsFastSAM(model, device),),
        )
    

class SAMModel:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        model_dirs = get_path("ultralytics","sam")
        files = []
        for dir in model_dirs: 
            files += [os.path.join(dir, f) for f in os.listdir(dir) if os.path.isfile(os.path.join(dir, f))]


        return {
            "required": {
                "model": (files,),
                "device":(available_devices,{}),
            },
        }

    RETURN_TYPES = ("SAM",)
    RETURN_NAMES = ("SAM_model",)

    FUNCTION = "load"
  
    CATEGORY = category_global

    @classmethod
    def IS_CHANGED(cls, model, **kwargs):
        return _file_fingerprint(model)

    def load(self, model, device):
        device = device.lower()  # 将 device 转为小写
        return _cached_load(
            ("SAMModel", _norm_path(model), _norm_device(device)),
            _file_fingerprint(model),
            lambda: (SegmentorSAM(model, device),),
        )


class FaceParsingModel:
    @classmethod
    def INPUT_TYPES(cls):
        base_dir = get_path("ViT")[0]

        return {"required": {
            "device":(available_devices,{}),
            "models_dir":("STRING",{"default":os.path.join(base_dir,"VisionSegment/jonathandinu/face-parsing")}),
        }}
    
    RETURN_TYPES = ("VITSeg",)
    RETURN_NAMES = ("ViT_Model",)

    FUNCTION = "load"
    CATEGORY = category_global

    @classmethod
    def IS_CHANGED(cls, models_dir, **kwargs):
        return _dir_fingerprint(models_dir)

    def load(self, models_dir, device):
        device = device.lower()  # 将 device 转为小写
        return _cached_load(
            ("FaceParsingModel", _norm_path(models_dir), _norm_device(device)),
            _dir_fingerprint(models_dir),
            lambda: (FaceParsing(models_dir, device),),
        )


class GenderAgeModel:
    @classmethod
    def INPUT_TYPES(cls):
        base_dir = get_path("ViT")[0]
        gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        devices = [f"cuda:{i}" for i in range(gpus)] + ["cpu","mps"]

        return {"required": {
            "device":(devices,{}),
            "gender_models_dir":("STRING",{"default":os.path.join(base_dir,"VisionClassification/gender")}),
            "age_models_dir":("STRING",{"default":os.path.join(base_dir,"VisionClassification/age")}),
        }}
    
    RETURN_TYPES = ("VITCLS",)
    RETURN_NAMES = ("Gender_Age_Model",)
    FUNCTION = "load"
    CATEGORY = category_global

    @classmethod
    def IS_CHANGED(cls, gender_models_dir, age_models_dir, **kwargs):
        return _combined_dir_fingerprint(gender_models_dir, age_models_dir)

    def load(self, device, gender_models_dir, age_models_dir):
        return _cached_load(
            ("GenderAgeModel", _norm_path(gender_models_dir), _norm_path(age_models_dir), _norm_device(device)),
            _combined_dir_fingerprint(gender_models_dir, age_models_dir),
            lambda: (GA_Analyzer(gender_models_dir, age_models_dir, device),),
        )


class InswapperModel:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        model_dirs = get_path("insightface","models/inswapper")
        files = []
        for dir in model_dirs:
            try:
                files += [os.path.join(dir, f) for f in os.listdir(dir) if os.path.isfile(os.path.join(dir, f))]
            except:
                logger.debug(f"Error loading files from {dir}")

        return {
                "required": {
                "inswapper_model": (files,),
                "provider":(providers,),
                "device":(cuda_devices,),
            },
        }
    
    RETURN_TYPES = ("INSWAPPER",)
    RETURN_NAMES = ("inswapper",)
    FUNCTION = "load"
    CATEGORY = category_global

    @classmethod
    def IS_CHANGED(cls, inswapper_model, **kwargs):
        return _file_fingerprint(inswapper_model)

    def load(self, inswapper_model, provider, device):
        from .predict.face_swap import Inswapper
        return _cached_load(
            ("InswapperModel", _norm_path(inswapper_model), provider, _norm_device(device)),
            _file_fingerprint(inswapper_model),
            lambda: (Inswapper(inswapper_model, provider, device),),
        )
    

class FaceEnhanceModel:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        model_dirs = get_path("FaceRestore")
        files = []
        for dir in model_dirs: 
            files += [os.path.join(dir, f) for f in os.listdir(dir) if os.path.isfile(os.path.join(dir, f))]
    
        return {
                "required": {
                "face_enhance_model": (files,),
                "provider":(providers,),
                "device":(cuda_devices,),
            },
        }
    
    RETURN_TYPES = ("FACEENHANCE",)
    RETURN_NAMES = ("face_enhance",)
    FUNCTION = "load"
    CATEGORY = category_global

    @classmethod
    def IS_CHANGED(cls, face_enhance_model, **kwargs):
        return _file_fingerprint(face_enhance_model)

    def load(self, face_enhance_model, provider, device):
        from .predict.face_enhance import FaceEnhance
        return _cached_load(
            ("FaceEnhanceModel", _norm_path(face_enhance_model), provider, _norm_device(device)),
            _file_fingerprint(face_enhance_model),
            lambda: (FaceEnhance(face_enhance_model, provider, device),),
        )


class UpscaleOnnxModel:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        models_dir = get_path("upscale_models")
        files = []
        for dir in models_dir: 
            files += [os.path.join(dir, f) for f in os.listdir(dir) if os.path.isfile(os.path.join(dir, f))]
    
        return {
                "required": {
                "upscale_onnx_model": (files,),
                "provider":(providers,),
                "device":(cuda_devices,),
            },
        }
    
    RETURN_TYPES = ("UPSCALE",)
    RETURN_NAMES = ("frame_enhancer",)
    FUNCTION = "load"
    CATEGORY = category_global

    @classmethod
    def IS_CHANGED(cls, upscale_onnx_model, **kwargs):
        return _file_fingerprint(upscale_onnx_model)

    def load(self, upscale_onnx_model, provider, device):
        from .predict.upscale_tile import UpscaleByOnnx
        return _cached_load(
            ("UpscaleOnnxModel", _norm_path(upscale_onnx_model), provider, _norm_device(device)),
            _file_fingerprint(upscale_onnx_model),
            lambda: (UpscaleByOnnx(upscale_onnx_model, provider, device),),
        )


class RembgONNXModel:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        model_dirs = get_path("Rembg")
        files = []
        for dir in model_dirs: 
            files += [os.path.join(dir, f) for f in os.listdir(dir) if os.path.isfile(os.path.join(dir, f))]

        return {
                "required": {
                "rembg_model": (files,),
                "provider":(providers,),
                "device":(cuda_devices,),
            },
        }

    RETURN_TYPES = ("REMBG",)
    RETURN_NAMES = ("rembg",)
    FUNCTION = "load"
    CATEGORY = category_global

    @classmethod
    def IS_CHANGED(cls, rembg_model, **kwargs):
        return _file_fingerprint(rembg_model)

    def load(self, rembg_model, provider, device):
        from .predict.bg_remove import RemoveBackground
        return _cached_load(
            ("RembgONNXModel", _norm_path(rembg_model), provider, _norm_device(device)),
            _file_fingerprint(rembg_model),
            lambda: (RemoveBackground(rembg_model, provider, device),),
        )
