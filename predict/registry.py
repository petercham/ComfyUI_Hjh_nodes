# /predict/registry.py
"""PU-2：L1 后端惰性发现与工厂加速面（仅增不替）。

口径（票面 §4 + 审计关口必改点 2）：
- 本模块只做发现与工厂加速；配置本体（predict_config / PARAM_MAP /
  RESULT_MAP）留在各后端子类，绝不搬入本文件。
- 惰性导入：顶层不 import onnxruntime / transformers / torch；后端类只在
  查询时按需 importlib 载入，避免把全部推理依赖一起拖进来。
- 降级口径：依赖缺失时查询返回 ``None`` 并打 warning，不抛异常。
- 不替换 ``model_nodes.py`` 的三工厂（FaceParsingModel / GenderAgeModel /
  RembgONNXModel 仍惰性直构）；不被任何节点文件引用。验收只验发现 /
  降级行为。
- 键命名沿用节点 RETURN_TYPES 字符串（REMBG / VITSeg / VITCLS）。
"""

import importlib
import importlib.util

from ..utils.logger import logger


def _factory_rembg(cls, model_path, provider="CUDAExecutionProvider", device=0):
    return cls(model_path, provider, device)


def _factory_vitseg(cls, models_dir, device="cuda"):
    return cls(models_dir, device)


def _factory_vitcls(cls, gender_models_dir, age_models_dir, device="cuda"):
    return cls(gender_models_dir, age_models_dir, device)


# 注册表条目形制：{"module", "attr", "deps", "factory"}
#   module: 本包内相对模块名（带 "." 前缀，import_module 以 __package__ 解析）
#   attr:   模块内后端类名
#   deps:   该后端运行所需的顶层依赖名（缺失即降级）
#   factory: (cls, *args, **kwargs) -> 实例，与 model_nodes 三工厂签名对齐
BACKEND_SPECS = {
    "REMBG": {
        "module": ".bg_remove",
        "attr": "RemoveBackground",
        "deps": ("onnxruntime",),
        "factory": _factory_rembg,
    },
    "VITSeg": {
        "module": ".face_parsing",
        "attr": "FaceParsing",
        "deps": ("transformers", "torch"),
        "factory": _factory_vitseg,
    },
    "VITCLS": {
        "module": ".gender_age_analyzer",
        "attr": "GA_Analyzer",
        "deps": ("transformers", "torch"),
        "factory": _factory_vitcls,
    },
}


def _missing_deps(spec):
    """返回缺失的依赖名列表（find_spec 只探测不导入）。"""
    missing = []
    for dep in spec.get("deps", ()):
        try:
            if importlib.util.find_spec(dep) is None:
                missing.append(dep)
        except (ImportError, ValueError):
            missing.append(dep)
    return missing


def is_available(key):
    """该键是否可发现（规格存在且全部依赖可探测到），不导入后端模块。"""
    spec = BACKEND_SPECS.get(key)
    if spec is None:
        return False
    return not _missing_deps(spec)


def available_keys():
    """全部可发现的注册键（依赖齐备），保持声明顺序。"""
    return [key for key in BACKEND_SPECS if is_available(key)]


def get_backend(key):
    """惰性解析后端类：未知键或依赖缺失 → warning + None，不抛异常。"""
    spec = BACKEND_SPECS.get(key)
    if spec is None:
        logger.warning(f"registry: 未知后端键 {key!r}，返回 None")
        return None
    missing = _missing_deps(spec)
    if missing:
        logger.warning(
            f"registry: 后端 {key!r} 依赖缺失 {missing}，降级返回 None"
        )
        return None
    try:
        module = importlib.import_module(spec["module"], package=__package__)
        return getattr(module, spec["attr"])
    except Exception as e:
        logger.warning(f"registry: 解析后端 {key!r} 失败，降级返回 None: {e}")
        return None


def discover():
    """一次性发现全部注册键：{key: 类 or None}，不可用者为 None。"""
    return {key: get_backend(key) for key in BACKEND_SPECS}


def create(key, *args, **kwargs):
    """工厂加速面：按键构造后端实例。

    - 未知键 → KeyError（与 MODEL_SETTINGS 未知模型名口径一致）。
    - 依赖缺失 / 解析失败 → warning + None（与查询降级一致）。
    - 构造阶段的原始异常（如 ORT / from_pretrained）直通，不包装。
    """
    if key not in BACKEND_SPECS:
        raise KeyError(key)
    cls = get_backend(key)
    if cls is None:
        return None
    return BACKEND_SPECS[key]["factory"](cls, *args, **kwargs)
