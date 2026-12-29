# /predict/predictor.py
import torch
import numpy as np

from PIL import Image as PIL

from typing import Any, Dict, List, Optional, Tuple, Type, Union

from ..utils.common_utils import OpsVisionFormat, AbbrMapAccessor, short_side_to, get_phash
from ..utils.common_utils import OpsVisionFormat as OpsFormat  # P2-D：Format 切本地 OpsVisionFormat，别名保持调用点不变

'''
NOTSET（0）：这是默认的日志级别，如果未显式设置日志级别，将使用此级别。通常，这意味着继承自父日志器的级别。
DEBUG（10）：详细的信息，通常仅在诊断问题时使用。
INFO（20）：确认一切按预期运行的消息。
WARNING（30）：表明有潜在问题的情况，但软件仍可正常运行。
ERROR（40）：发生错误，软件无法执行某些功能。
CRITICAL（50）：严重的错误，表明软件可能无法继续运行。
'''

from ..utils.logger import logger


class PredictorBase:
    predict_config = {
        # 模型需求的输入数据格式及形状维度顺序
        "source":{
            "type": "image",  # 模型类型
            "format": "hwc",  # 模型推理需要的数据形状维度顺序
            "dtype": np.uint8,   # 模型推理需要的数据类型
            },
        # 下方由模型推理子类添加自己的默认参数数据，自动填充到推理输入参数中
        # 完整整理的模型默认参数字典[参数名: 默认值]
        "default_parameters": {},
        # 模型推理的输出结果格式（未来扩展直接根据 type 规范化数据输出结构的方法）
        "result_type": None,  # 模型推理结果数据类型，使用 typing 模块标注描述
        # 对象型推理结果属性字典[属性名: 属性数据类型]
        "result_attributes": None,
        # 字典型推理结果的键名字典[键名: 值数据类型]
        "result_keys": None,
        # 以上两个结果字典，如果全为空，需要提前实例化 .utils.develop.ObjectInspector(structure_mode=True) ，并用 inspect(result) 方法进行结果结构分析
    }
    PARAM_MAP = {}  # 模型推理参数统一接口映射字典。如置信度参数 conf ，非最大值抑制参数 iou ，尺寸参数 size 等
    RESULT_MAP = {}  # 模型推理结果统一接口映射字典。如检测框属性 box ，置信度评分属性 conf ，掩码属性 mask ，特征向量参数 embed 等
    classes = None  # 如果模型子类是分类或检测模型带分类参数的，可以自定义分类标签字典。

    # PU-0：推理分发三态（由 _predict_process 按此分发，子类按需覆写）：
    #   "multiscale" 现状检测类：经 _format_source 后走 multiscale_predict 多尺度扫描；
    #   "single"     mask/分类型：经 _format_source 后以固定 size 直调 _predict，不做多尺度扫描；
    #   "direct"     超分/图像变换型：跳过 _format_source 与扫描，原始 source 位置参数直进 _predict。
    predict_mode = "multiscale"
    PREDICT_MODES = ("multiscale", "single", "direct")

    # PU-0：辅助输入白名单（如 kps/bbox/embedding）。命中者不入
    # default_parameters、_prepare_kwargs 不过滤；逐批对齐复用既有
    # _get_current_item_args(batch_align_args=...) 机制，本属性只保保留。
    AUX_INPUTS: Tuple[str, ...] = ()

    def __init__(self):
        # self.init_data(device)
        self.name = self.__class__.__name__

        # 记录预测目标的原始信息：感知哈希，原始数据、形状、对象类型、数据类型及形状类型
        self.source_phashes: Optional[List[str]] = None  # 允许 None 或字符串列表
        self.orig_source: Optional[Union[np.ndarray, torch.Tensor, PIL.Image]] = None  # 支持多种数据对象类型
        self.orig_otype: Optional[Type] = None  # 原始目标对象类型，对应 orig_source 的数据对象类型
        self.orig_dtype: Optional[Union[np.dtype, torch.dtype, PIL.Image.mode, str]] = None  # 原始数据类型
        self.orig_format: Optional[str] = None  # 形状类型，图像对象如 "hwc", "bchw", "bhwc", "wh"(即 PIL.Image 对象) 等，音频对象如 "cs", "sc", "bcs", "bsc" 等
        self.orig_shape: Optional[Tuple[int, ...]] = None  # 原始图像 shape (h, w, c) 或 (b, h, w, c) 元组，PIL 对象的 shape 为 (w, h)
        self.orig_size: Optional[Tuple[int, int]] = None  # 原始图像高、宽 (h, w) 元组

        # 记录推理设备，预处理模式是否是验证模式，及实际检测参数
        self.device = "cpu"  # 模型推理设备，默认为 "cpu"
        self.valid = False  # 模型推理是否使用验证模式，默认为 False
        self.args = {}  # 仅缓存实际推理参数，不缓存与模型基础推理类默认参数重复的参数。

        # 缓存原始检测结果，格式化结果数据，及原始结果数据索引
        self.prepared_source = None  # 缓存格式化好的推理用源数据，推理成功后清除，以节约内存。
        self.results = None  # 模型原始输出结果。格式为 List[Union[Dict, Object, List[Any], Tuple[Any, ...],np.ndarray, torch.Tensor]]。list 长度对应 source 的 batch_size，每个元素为对应单一维度 source 的推理结果。因为不同模型对 batch 的支持不同，所以本类统一将 batch 中的每个元素单独存储为 list，但是内部的格式仍然是模型原始输出结构。
        self.formated_results = None  # 结构格式化后的推理结果。格式为 List[Union[Dict, Object, np.ndarray, torch.Tensor]]，list 长度对应 source 的 batch_size，每个元素为格式化后的单一维度 source 的推理结果。

        # 由子类初始化时调用 _init_accessor() 创建结果访问器
        self.results_accessor = None  # 提取 results 中不同数据的简称映射访问器
        self.attr_mapping = None  # 实例的简写属性 -> 原始访问路径的映射字典
        # 不要在这里调用 _init_accessor()，否则会导致不同推理子类的访问器混乱
        # self._init_accessor() # 根据子类自己在 predict_config 中定义的模型结果属性/键名字典配置，会创建自己的结果访问器

    # 创建新访问器（此方法由具体模型推理子类初始化时调用，不同配置会创建新访问器）
    def _init_accessor(self):
        # 判断结果类型并设置结构信息
        if self.predict_config.get("result_attributes") is not None:
            self.result_attr = self.predict_config["result_attributes"]
            is_dict = False  # 对象型结果
        elif self.predict_config.get("result_keys") is not None:
            self.result_attr = self.predict_config["result_keys"]
            is_dict = True  # 字典型结果
        else:
            raise ValueError("No result attributes or keys found in model config.")

        # result_attr 是本模型的结果数据结构
        logger.debug(f"{self.name} Calling _init_simp")

        # 创建访问器实例
        logger.info(f"{self.name} Calling _init_accessor with {self.result_attr} and {is_dict} and {self.RESULT_MAP}")
        self.results_accessor = AbbrMapAccessor.create_accessor(
            data_structure=self.result_attr,
            is_dict=is_dict,
            custom_map=self.RESULT_MAP
        )
        self.attr_mapping = self.results_accessor.mapping
        # self.results_accessor 的调用方式为 self.results_accessor("attr_name", results)

        logger.info(f"{self.name} Initialized! Got Available methods Mapping: {self.attr_mapping} in {self.results_accessor}")

    def _ensure_accessor(self):
        """PU-0 惰性建访问器：results_accessor 为 None 时自动 _init_accessor()。

        非结构型结果（predict_config 无 result_attributes/result_keys，如
        mask/标量元组）时 _init_accessor 抛 ValueError，此处吞掉并保留
        None，不让 get() 因缺访问器崩溃；其余异常照常上抛。
        """
        if getattr(self, "results_accessor", None) is not None:
            return
        try:
            self._init_accessor()
        except ValueError as e:
            logger.debug(f"{self.name} 非结构型结果，跳过惰性建访问器: {e}")

    # 加载模型，由子类根据自己模型需要的加载方式实现
    def _load(self, model_path, **kwargs):
        pass

    # 私有化推理方法，由子类根据自己模型需要的推理方式实现
    # 支持多尺度推理的模型，args 可以定义为统一 size:int 参数，并自己实现 size 参数的传入
    def _predict(self, *args, **kwargs):
        pass

    # PU-0-FIX：get_conf 双形态。真方法会遮蔽 __getattr__ 的 get_* 动态
    # 分发，故必须显式区分两种历史调用：
    #   扫描形态 get_conf("conf", data=result)：generic_segment_alg 的
    #     get_value_func 约定，best-effort 经 results_accessor 提取 conf，
    #     无 accessor/取不到值返回 None（不抛异常）。
    #   节点形态 get_conf(sort_method=..., index=..., dst_type=...) /
    #     get_conf(source) / 裸 get_conf()：原 __getattr__ → _custom_get
    #     语义，从 formated_results/results 提取并走 PostProcessor.run
    #     （face_nodes.py:88 InsightFaceAnalysis 等依赖此形态）。
    def get_conf(self, *args, **kwargs):
        if "data" in kwargs:
            attr_name = args[0] if args else "conf"
            if getattr(self, "results_accessor", None) is None:
                return None
            try:
                return self.results_accessor(attr_name, data=kwargs["data"])
            except Exception as e:
                logger.debug(f"{self.name}.get_conf({attr_name!r}) 取值失败，返回 None: {e}")
                return None
        return self._custom_get("conf", *args, **kwargs)

    def _has_conf_capability(self) -> bool:
        """PU-0-FIX：多尺度闸门按“能否提取 conf”判能力，不按是否覆写。

        基线六个既有子类均未覆写 get_conf，却经 __getattr__→_custom_get
        与 results_accessor 正常提取 conf 并参与扫描。判据：
        ① RESULT_MAP 含 "conf"；② results_accessor 的 mapping/包含关系
        含 "conf"（先惰性建访问器兜底）；③ 子类显式覆写 get_conf。
        """
        if "conf" in (getattr(self, "RESULT_MAP", None) or {}):
            return True
        self._ensure_accessor()
        accessor = getattr(self, "results_accessor", None)
        if accessor is not None:
            try:
                mapping = getattr(accessor, "mapping", None)
                if mapping and "conf" in mapping:
                    return True
            except Exception:
                pass
            try:
                if "conf" in accessor:
                    return True
            except Exception:
                pass
        for cls in type(self).__mro__:
            if cls is PredictorBase:
                break
            if "get_conf" in cls.__dict__:
                return True
        return False

    def _resolve_fixed_size(self, kwargs) -> Any:
        """single 模式固定 size 解析：调用方传入 > default_parameters 默认 > 640。"""
        defaults = self.predict_config.get("default_parameters") or {}
        mapped_key = (self.PARAM_MAP or {}).get("size")
        candidates = []
        if mapped_key:
            candidates.append(mapped_key)
        candidates.extend(["size", "imgsz", "det_size"])
        for key in candidates:
            if key in kwargs and kwargs[key] is not None:
                return kwargs[key]
        for key in candidates:
            if key in defaults and defaults[key] is not None:
                return defaults[key]
        return 640

    def _dispatch_predict(self, source, **kwargs):
        """按 predict_mode 分发单次推理（_predict_process 的唯一分发入口）。"""
        mode = getattr(self, "predict_mode", "multiscale")
        if mode not in self.PREDICT_MODES:
            logger.warning(f"{self.name} 未知 predict_mode={mode!r}，回退 multiscale")
            mode = "multiscale"
        if mode == "direct":
            # 原始 source 位置参数直进 _predict，不注入 source 关键字
            return self._predict(source, **kwargs)
        if mode == "single":
            return self._predict(self._resolve_fixed_size(kwargs), source=source, **kwargs)
        return self.multiscale_predict(source, **kwargs)

    def get(self, source, **kwargs):
        """获取完整推理结果（固定方法，无需动态创建）"""
        logger.info(f"调用 get 方法，参数: source type: {type(source)}, kwargs: {kwargs.keys()}")
        # 处理参数
        sort_method = kwargs.pop("sort_method", "original")
        index = kwargs.pop("index", None)
        dst_type = kwargs.pop("dst_type", None)
        # 防御性编程，剔除部分推理库默认参数 source，只使用自己的位置参数 source。
        if "source" in kwargs:
            kwargs.pop("source")
        # 剩余参数认为都是预测参数（因为后处理是 PredictorBae 的封闭方法，所以参数确定。而预测器是可扩展的，参数不确定。）

        # PU-0：首次调用时惰性建访问器，避免子类漏调 _init_accessor()
        self._ensure_accessor()

        # 执行推理并获取结果
        self.results = self._predict_process(source, **kwargs)

        self.formated_results = PostProcessor.format_results(self.results) if self.results else []
        
        # 应用后处理
        return PostProcessor.run(self.formated_results, sort_method=sort_method, index=index, dst_type=dst_type)

    def __getattr__(self, name):
        """仅动态创建 get_* 方法"""
        if name.startswith("get_"):
            # 动态方法支持位置参数和关键字参数
            attr_name = name[4:]
            return lambda *args, **kwargs: self._custom_get(attr_name, *args, **kwargs)
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

    def _custom_get(self, attr_name, *args, **kwargs):
        """动态创建获取 results 某属性的提取方法"""
        logger.debug(f"动态创建属性访问方法: get_{attr_name}，位置参数: {args}，关键字参数: {kwargs.keys()}")
        
        # 从位置参数中获取 source
        source = args[0] if len(args) >= 1 else None
        
        results = kwargs.pop("data", None)  # 分离 data 参数，因为他一定不属于推理参数
        logger.debug(f"Popped results: type={type(results)}, is None={results is None}")
        # 如果没有外部传入的 results，且 self.formated_results 为 False，且 source 为 True，则先调用 get()
        if results is None:
            logger.debug(f"No results passed, checking self.formated_results and source")
            if source:
                results = self.get(source, **kwargs)  # 调用 get() 生成 results 和 formated_results
            elif self.formated_results:
                results = self.formated_results
            elif self.results:
                results = self.results
            else:
                logger.error(f"没有传入 results 或 source，{self.name} 也没有有效的 results 属性")
                results = None  # 修正变量名拼写错误

        value = None
        if results:
            # 提取属性值（PU-0：惰性建访问器兜底漏调 _init_accessor 的子类）
            self._ensure_accessor()
            logger.debug(f"Calling self.results_accessor({attr_name}, data=...)")
            value = self.results_accessor(attr_name, data=results)
            logger.debug(f"self.results_accessor returned: type={type(value)}, value={value}")

            # 应用后处理
            sort_method = kwargs.pop("sort_method", None)
            index = kwargs.pop("index", None)
            dst_type = kwargs.pop("dst_type", None)
            if self.results and (sort_method or index or dst_type):
                value = PostProcessor.run(attr_name, sort_method=sort_method, index=index, dst_type=dst_type, predictor=self)

        return value

    # ----------------- 推理流程辅助方法 -----------------

    def _collect_source_attributes(self, source):
        """
        收集原始源数据属性（在格式化之前）
        重点：这里收集的是原始输入source的属性
        """
        logger.info(f"Collecting source attributes for data type: {type(source)}")
        format, size, shape, otype, dtype = OpsFormat.check(source, extra=True)
        attributes = {
            # 原始输入的哈希值
            "source_phash": get_phash(source, format),
            # 原始数据类型和形状
            "orig_type": otype,
            "orig_dtype": dtype,
            "orig_shape": shape,
            # 原始格式、尺寸信息
            "orig_format": format,
            "orig_size": size,
        }
        logger.info(f"Source attributes: {attributes}")
        return attributes

    def _format_source(self, source):
        """严格按需求格式化源数据"""
        format = self.predict_config["source"]["format"]
        dtype = self.predict_config["source"]["dtype"]
        logger.info(f"Format source to {format} with dtype {dtype}")

        if isinstance(format, list):
            format = format[0].lower()
        else:
            format = format.lower()
        if isinstance(dtype, list):
            dtype = dtype[0]
        
        # 1. 目标为非批量格式 (HWC/CHW) - 添加B维度并拆分为列表
        if not format.startswith(('b', '1')):
            # 添加B前缀创建批量格式
            batch_format = 'b' + format
            formated = OpsFormat.image(source, dst_format=batch_format, dst_dtype=dtype, copy=True)
            logger.info(f"Formated source to list of {format} with dtype {dtype} ")
            return [formated[i] for i in range(formated.shape[0])]
        
        # 2. 目标为固定批量1格式 (1HWC/1CHW) - 转换为B格式并拆分为列表
        if format.startswith('1'):
            # 将"1"替换为"b"
            batch_format = 'b' + format[1:]
            formated = OpsFormat.image(source, dst_format=batch_format, dst_dtype=dtype, copy=True)
            logger.info(f"Formated source to list of {str(1)+format} with dtype {dtype} ")
            return [formated[i][None, ...] for i in range(formated.shape[0])]
        
        # 3. 目标为批量格式 (BHWC/BCHW) - 直接格式化，且不封装为列表
        logger.info(f"Formated source to {format} with dtype {dtype} ")
        return OpsFormat.image(source, dst_format=format, dst_dtype=dtype, copy=True)

    def _prepare_kwargs(self, kwargs):
        """统一关键字参数处理流程"""
        # 1. 获取模型默认参数和参数映射
        default_params = self.predict_config["default_parameters"]
        param_map = self.PARAM_MAP
        
        # 记录关键信息
        logger.debug(f"Class name: {self.name}")
        logger.debug(f"Default parameters keys: {list(default_params.keys())}")
        logger.debug(f"Parameter map: {param_map}")
        logger.debug(f"Incoming parameters: {list(kwargs.keys())}")
        
        # 2. 创建映射后字典（只包含用户传入的参数）
        mapped_kwargs = {}

        # PU-0：辅助输入白名单——命中者不入 default_parameters、不被过滤，
        # 逐批对齐复用 _get_current_item_args(batch_align_args=...) 机制。
        aux_inputs = set(getattr(self, "AUX_INPUTS", ()) or ())

        # 3. 应用参数映射（简单 1:1 映射）
        for key, value in kwargs.items():
            # 检查是否是映射键
            mapped_key = param_map.get(key, key)

            # 辅助输入直通：按映射后键或原键命中白名单即保留，不查默认参数表
            if mapped_key in aux_inputs or key in aux_inputs:
                mapped_kwargs[mapped_key] = value
                logger.debug(f"Auxiliary input {key} → {mapped_key} retained (not filtered)")
                continue

            # 只保留有效键（防止传入无效参数）
            if mapped_key in default_params:
                mapped_kwargs[mapped_key] = value
                logger.debug(f"Mapped parameter {key} → {mapped_key}")
            else:
                logger.warning(f"Ignored invalid parameter `{key}` for {self.name}")

        # 4. 返回只包含用户传入的有效参数
        logger.info(f"{self.name} user parameters: {mapped_kwargs}")
        return mapped_kwargs

    def _check_cache(self, curr_attributes, valid_kwargs, curr_valid):
        """
        检查缓存是否可用（多重因素检查）
        判断依据:
          1. 原始输入是否相同（哈希值）
          2. 参数是否相同
          3. 验证模式是否相同
          4. 结果是否存在
        """
        # 基本检查：缓存结果是否存在
        if self.results is None or not self.results:
            return False
            
        # 1. 检查验证模式是否一致
        if curr_valid != self.valid:
            return False
            
        # 2. 检查原始输入是否相同
        if self.source_phash != curr_attributes["source_phash"]:
            return False
            
        # 3. 检查参数是否匹配
        if self.args != valid_kwargs:
            return False
            
        # 4. 检查输入类型是否相同
        if self.orig_type != curr_attributes["orig_type"]:
            return False
        if self.orig_dtype != curr_attributes["orig_dtype"]:
            return False

        # 5. 检查输入形状是否相同
        if self.orig_shape != curr_attributes["orig_shape"]:
            return False
        if self.orig_size != curr_attributes["orig_size"]:
            return False
            
        # 6. 检查输入格式是否相同
        if self.orig_format != curr_attributes["orig_format"]:
            return False
            
        return True

    def _update_cache(self, curr_attributes, valid_kwargs, curr_valid):
        """
        更新缓存（记录原始输入属性）
        """
        self.source_phash = curr_attributes["source_phash"]  # 源数据的哈希值列表（每 batch 对应一段 hash）
        self.orig_type = curr_attributes["orig_type"]  # 数据类的类型，即 type(source)
        self.orig_dtype = curr_attributes["orig_dtype"]  # 数据类的数据类型，即 source.dtype
        self.orig_format = curr_attributes["orig_format"]  # 数据类的格式，即 "bhwc" 或 "bchw" 等语义化维度顺序的表达式（通过 OpsFormat 等类检测获得）
        self.orig_shape = curr_attributes["orig_shape"]  # 数据类的形状，即 source.shape
        self.orig_size = curr_attributes["orig_size"]  # 数据类的尺寸，规范为 (height, width) 的格式（通过 OpsFormat 等类检测获得）
        self.valid = curr_valid  # 是否使用验证模式进行推理（即使用所有 size 进行推理，仅限可用 size 参数的推理类）
        self.args = valid_kwargs  # 推理参数。已经过 _predict_process() 函数处理的有效参数

    def release_source_cache(self):
        """
        释放格式化后的源数据副本（因为完成推理后只需要缓存结果数据，格式化的源数据只是中间步骤不需要缓存）
        """
        try:
            if isinstance(self.prepared_source, list):
                # 列表格式：释放每个元素
                for img in self.prepared_source:
                    if isinstance(img, np.ndarray):
                        img.setflags(write=True)
                        img.fill(0)
                self.prepared_source.clear()
                logger.debug(f"{self.name} released formatted list data")
            elif isinstance(self.prepared_source, np.ndarray):
                # 张量格式：直接释放
                self.prepared_source.setflags(write=True)
                self.prepared_source.fill(0)
                logger.debug(f"{self.name} released formatted tensor data")
            elif isinstance(self.prepared_source, torch.Tensor):
                # 框架张量：无法直接释放，依赖GC
                logger.debug(f"{self.name} formatted tensor data will be GC'd")
        except Exception as e:
            logger.warning(f"Memory release warning: {str(e)}")
        finally:
            # 强制垃圾回收
            import gc
            gc.collect()

    def _get_current_item_args(self, 
            batch_align_args: List[str], 
            index: int, 
            **valid_kwargs
        ) -> Dict[str, Any]:
        """
        准备当前批次项的参数
        """
        # 1. 复制基础参数
        item_kwargs = valid_kwargs.copy()

        # 2. 处理批次对齐参数
        if batch_align_args:
            for arg_name in batch_align_args:
                if arg_name in valid_kwargs:
                    arg_value = valid_kwargs[arg_name]

                    # 尝试按索引提取
                    try:
                        if isinstance(arg_value, (list, tuple, np.ndarray)):
                            item_kwargs[arg_name] = arg_value[index]
                        elif torch.is_tensor(arg_value):
                            item_kwargs[arg_name] = arg_value[index]
                        elif hasattr(arg_value, '__getitem__'):
                            item_kwargs[arg_name] = arg_value[index]
                        else:
                            item_kwargs[arg_name] = arg_value
                    except (IndexError, KeyError):
                        # 索引超出范围时使用默认值
                        item_kwargs[arg_name] = None

        return item_kwargs

    def _predict_process(self, 
            source: Union[torch.Tensor, np.ndarray], 
            valid: bool = False, 
            batch_align_args: List[str] = None, 
            **kwargs
        ) -> List[Any]:
        """
        简化的预测流程处理，支持批次对齐参数
        """
        try:
            # 1. 收集原始源数据属性
            curr_attributes = self._collect_source_attributes(source)

            # PU-0：direct 模式跳过 _format_source，原始 source 直进 _predict；
            # prepared_source 不指向用户原始数据，避免 release_source_cache 误清零。
            is_direct = getattr(self, "predict_mode", "multiscale") == "direct"

            # 2. 格式化源数据（direct 除外）
            self.prepared_source = None if is_direct else self._format_source(source)

            # 3. 准备参数
            valid_kwargs = self._prepare_kwargs(kwargs)

            # 4. 检查缓存是否可用
            if self._check_cache(curr_attributes, valid_kwargs, valid):
                logger.info(f"{self.name} Using cached results")
                return self.results

            # 5. 更新缓存
            self._update_cache(curr_attributes, valid_kwargs, valid)

            # 6. 执行预测（按 predict_mode 分发）
            if is_direct:
                try:
                    result = self._dispatch_predict(source, **valid_kwargs)
                except Exception as e:
                    logger.error(f"Direct processing failed: {str(e)}")
                    self.results = []
                else:
                    self.results = result if isinstance(result, list) else [result]
            elif isinstance(self.prepared_source, list):
                # 列表格式：逐项预测
                results = []
                for i, s in enumerate(self.prepared_source):
                    # 准备当前项的参数
                    item_kwargs = self._get_current_item_args(
                        batch_align_args, i, **valid_kwargs
                    )

                    # 执行预测
                    try:
                        result = self._dispatch_predict(s, **item_kwargs)
                        results.append(result)
                    except Exception as e:
                        logger.error(f"Failed to process source {i}: {str(e)}")
                        results.append(None)
                self.results = results
            else:
                # 张量格式：批量预测
                try:
                    self.results = self._dispatch_predict(self.prepared_source, **valid_kwargs)
                except Exception as e:
                    logger.error(f"Batch processing failed: {str(e)}")
                    self.results = []

            return self.results
        finally:
            self.release_source_cache()

    def _log_result_details(self, index, result, total):
        """记录结果详细信息"""
        if result is None:
            logger.warning(f"{self.name}._predict_process IS list[{index+1}/{total}] source Got Empty result")
            return
        
        logger.debug(f"{self.name}._process_predict IS list source[{index+1}/{total}] got result of type: {type(result)}")
        
        # 根据结果类型记录详细信息
        if isinstance(result, list):
            for i, r in enumerate(result):
                logger.info(f"{self.name}._process_predict IS list[{index+1}] source: Got result items [{i+1}/{len(result)}] of type: {type(r)}.")
        elif hasattr(result, "boxes"):
            logger.info(f"{self.name}._process_predict IS list[{index+1}] source: Got result with {len(result.boxes)} boxes.")
        elif hasattr(result, "masks"):
            logger.info(f"{self.name}._process_predict IS list[{index+1}] source: Got result with {len(result.masks)} masks.")
        elif hasattr(result, "keypoints"):
            logger.info(f"{self.name}._process_predict IS list[{index+1}] source: Got result with {len(result.keypoints)} keypoints.")
        else:
            logger.info(f"{self.name}._process_predict IS list[{index+1}] source: Got result of type {type(result)}")

    # 多尺度预测
    def multiscale_predict(self, source, **kwargs):
        # PU-0-FIX 显式降级：仅当无 conf 提取能力（accessor/RESULT_MAP
        # 均无 "conf" 且未覆写 get_conf）时才降级为单次调用并打日志；
        # 降级调用补 size 位置参数（_resolve_fixed_size），与
        # (size, **kwargs) 形态子类签名兼容，不再漏传 size 致 TypeError。
        if not self._has_conf_capability():
            logger.warning(
                f"{self.name}.multiscale_predict 无 conf 提取能力，"
                f"显式降级为单次 _predict(size, source=..., **kwargs)"
            )
            try:
                return self._predict(self._resolve_fixed_size(kwargs), source=source, **kwargs)
            except Exception as e:
                logger.error(f"{self.name} 显式降级单次 _predict 失败: {e}")
                return None

        try:
            from ..vision_algorithm.inference import generic_segment_alg
        except ImportError as e:
            logger.error(f"导入 generic_segment_alg 失败: {e}")
            return None
        
        logger.info(f"{self.name}.multiscale_predict 开始处理: {type(source)}")
        
        try:
            # 1. 获取图像宽高
            if hasattr(self, 'orig_size') and self.orig_size:
                h, w = self.orig_size
                logger.debug(f"原始图像尺寸（高度，宽度）: ({h}, {w})")
            else:
                # 直接从源数据推断尺寸
                if isinstance(source, np.ndarray) and source.ndim == 3:
                    h, w, c = source.shape
                    logger.debug(f"从源数据推断尺寸: {h}x{w}")
                elif isinstance(source, np.ndarray) and source.ndim == 4:
                    h, w, c = source.shape[1:]
                    logger.debug(f"从源数据推断尺寸(批处理): {h}x{w}")
                else:
                    logger.warning("无法确定图像尺寸，使用默认值")
                    h, w = 256, 256
        except Exception as e:
            logger.error(f"获取图像尺寸失败: {e}")
            h, w = 256, 256
            
        # 2. 动态调整尺寸计算（带错误处理）
        try:
            # 动态尺寸计算逻辑保持不变
            if min(w, h) > 1280:
                pre_w, pre_h = short_side_to(w, h, 256, 32)
                min_size = min(pre_w, pre_h)
                pre_w, pre_h = (w + 31) // 32 * 32, (h + 31) // 32 * 32
                max_size = min(max(pre_w, pre_h), 3328)
            else:
                pre_w, pre_h = (w // 2) // 32 * 32, (h // 2) // 32 * 32
                min_size = min(pre_w, pre_h, 256)
                max_size = (max(w, h) + 31) // 32 * 32
                
            logger.debug(f"计算后尺寸: min_size={min_size}, max_size={max_size}")
        except Exception as e:
            logger.error(f"尺寸计算失败: {e}")
            min_size, max_size = 256, 512
        
        # 3. 初始化目标置信度（带错误处理）
        try:
            model_conf_key = self.PARAM_MAP.get("conf", "conf")
            target_value = kwargs.get(model_conf_key, kwargs.get("conf", 0.75))
            kwargs["conf"] = target_value * 0.75  # 推理过滤的置信度阈值设置为目标置信度的 75%
            logger.debug(f"目标置信度: {target_value} (映射自 '{model_conf_key}')")
        except Exception as e:
            logger.error(f"获取置信度失败: {e}")
            target_value = 0.75
        
        # 4. 处理验证模式标志
        valid = kwargs.pop("valid", False) or self.valid
        max_iter = None if valid else 10
        logger.info(f"验证模式: {valid}, 最大迭代: {max_iter}")
        
        # 5. 准备传递给推理算法的参数
        kwargs["source"] = source
        
        # 6. 打印关键调试信息
        logger.debug(f"准备调用 generic_segment_alg with:")
        logger.debug(f"  left_size={min_size}, right_size={max_size}")
        logger.debug(f"  max_iter={max_iter}, min_value={target_value}")
        logger.debug(f"  inference_func={self._predict.__name__}")
        logger.debug(f"  get_value_func={self.get_conf.__name__}")
        logger.debug(f"  其他参数: {list(kwargs.keys())}")

        # 7. 调用优化算法并记录详细信息
        try:
            logger.info("调用 generic_segment_alg...")
            best_result, best_value, best_size, history = generic_segment_alg(
                left_size=min_size,
                right_size=max_size,
                max_iter=max_iter,
                target_value=target_value,
                inference_func=self._predict,
                get_value_func=self.get_conf,
                mode= "valid" if valid else "smart",
                **kwargs
            )
            logger.info(f"generic_segment_alg 返回: best_value={best_value}, best_size={best_size}, history length={len(history)}")
            return best_result
        except Exception as e:
            logger.error(f"generic_segment_alg 调用失败: {e}")
            # 后备方案：直接调用 _predict
            try:
                logger.warning("尝试直接调用 _predict 后备方案")
                return self._predict(source=source, **kwargs)
            except Exception as fallback_e:
                logger.error(f"后备方案失败: {fallback_e}")
                return None

    # get_class_name 和 get_names_dict 、 _validate_names_dict 方法是专为包含 classes 属性的模型推理子类设计的类别字典处理工具方法。
    def get_class_name(self, cls_tensor, names_dict=None):
        """
        包含 classes 属性的模型推理子类，将张量或数组形式的索引转为类别名列表
        
        参数:
            cls_tensor (torch.Tensor): 类别索引张量
            
        返回:
            list[str] or None: 类别名称列表（与输入长度相同），输入为 None 时返回 None
        """
        logger.info(f"get_class_name 调用: cls_tensor={cls_tensor} 在 {self.classes} 上获取类别名称")
        # 1. 处理 None 输入
        if cls_tensor is None:
            logger.warning(f"{self.name} get_class_name 输入为 None")
            return None

        # 2. 处理空张量
        if cls_tensor.numel() == 0:
            logger.warning(f"{self.name} get_class_name 输入为空张量")
            return []

        # 3. 如果模型没有类别信息，返回 "Object" 列表
        if self.classes is None:
            names_dict = getattr(self, "names", None)
            if names_dict is None:
                logger.warning(f"{self.name} 没有 classes 属性，返回 'Object' 列表")
                return ["Object"] * len(cls_tensor)
            else:
                return [names_dict[i] for i in cls_tensor]

        # 4. 获取类别名称字典 (索引 -> 类别名称)
        if names_dict is None:
            names_dict =  self.get_names_dict()

        if names_dict:
            # 4. 确保在 CPU 上
            if cls_tensor.device.type != "cpu":
                cls_tensor = cls_tensor.cpu()

            # 5. 直接映射，处理无效索引
            class_names = []
            for idx in cls_tensor:
                # 处理无效索引
                if idx is None or torch.isnan(idx) or torch.isinf(idx):
                    logger.warning(f"{self.name} get_class_name 遇到无效索引: {idx}，返回 'Object' 作为类别名。")
                    class_names.append("Object")
                    continue

                # 转换为整数
                try:
                    int_idx = int(idx.item())
                except Exception:
                    class_names.append("Object")
                    continue

                # 查找类名
                class_name = names_dict.get(int_idx, "Object")
                class_names.append(class_name)
                logger.info(f"{self.name} get_class_name 通过 int_idx: {int_idx} 返回类别名: {class_name}")
        
        return class_names

    def get_names_dict(self):
        """
        获取模型 classes 字典（如果有），并规范化为以索引为键，类别名为值的规范化字典
        优先级：
          1. model.names (索引为键的字典) → 验证格式（以此为规范化）
          2. model.names (列表形式) → 转换为字典
          3. model.classes (类名为键的字典) → 翻转（推理子类自定义 classes 属性是类别名为键，索引号为值的字典）
          4. 返回 None
        """
        # 1. 尝试获取 model.names (字典格式)
        if hasattr(self.model, "names") and isinstance(self.model.names, dict):
            # 验证字典格式：键应为整数，值应为字符串
            if self._validate_names_dict(self.model.names):
                logger.debug(f"{self.name} 使用 model.names (已验证字典格式)")
                return self.model.names
            else:
                logger.warning(f"{self.name} model.names 格式无效，尝试其他来源")
        
        # 2. 尝试获取 model.names (列表形式)
        if hasattr(self.model, "names") and isinstance(self.model.names, list):
            logger.debug(f"{self.name} 使用 model.names (列表格式)")
            return {idx: name for idx, name in enumerate(self.model.names)}
        
        # 3. 尝试获取 self.classes (字典格式)
        if hasattr(self, "classes") and isinstance(self.classes, dict):
            logger.debug(f"{self.name} 使用 self.classes (翻转字典)")
            # 尝试翻转字典：类名→索引 → 索引→类名
            try:
                return {idx: name for name, idx in self.classes.items()}
            except Exception as e:
                logger.error(f"翻转 classes 字典失败: {str(e)}")
                return None
        
        # 4. 没有类别信息
        logger.warning(f"{self.name} 及其模型没有提供类别信息")
        return None
    
    def _validate_names_dict(self, names_dict):
        """
        验证 names 字典格式是否为 {int: str}
        """
        if not names_dict:
            return False
            
        # 检查前5个键值对（如果字典很大）
        sample_keys = list(names_dict.keys())[:5]
        
        # 验证键是否为整数
        if not all(isinstance(k, int) for k in sample_keys):
            logger.warning(f"names 字典包含非整数键: {sample_keys}")
            return False
            
        # 验证值是否为字符串
        sample_values = list(names_dict.values())[:5]
        if not all(isinstance(v, str) for v in sample_values):
            logger.warning(f"names 字典包含非字符串值: {sample_values}")
            return False
            
        return True

    # 辅助函数用于打印预测日志
    def print_predict_log(self, predict_log):
        predict_log_str = ", ".join(predict_log)
        log_items = predict_log_str.split(", ")
        for item in log_items:
            print(item.strip())

    def helper(self):
        print(f"{self.name} Simplified Method Mapping creation complete:")
        for abbr_name, orig_path in self.attr_mapping.items():
            print(f"{self.__class__.__name__}.get_{abbr_name}() -> by {self.results_accessor(abbr_name)} to extract {orig_path}")

    sort_method = ["original", "area", "exact", "conf", "confarea", "confexact", "mask"]  # PU-0：mask 为非结构型直通形态，不排序、不索引


import dataclasses
import inspect
from collections.abc import Iterable

def is_cusotm_object(obj, allowlist=None, denylist=None, use_default_filters=True):
    """判断对象是否为自定义结果对象（用户代码或指定第三方库的非内置类型）"""
    # 1. 特殊处理 None 或类对象
    if obj is None or inspect.isclass(obj):
        cls = obj if inspect.isclass(obj) else type(None)
        module_name = cls.__module__
        
        # 初始化并校验白名单和黑名单
        if use_default_filters:
            if allowlist is None:
                allowlist = ('my_module.', 'third_party_lib.')
            if denylist is None:
                denylist = (
                    'builtins', '__builtin__', 'enum', 'dataclasses', 'typing',
                    'sys', 'os', 'json', 'datetime'
                )
        else:
            allowlist = () if allowlist is None else allowlist
            denylist = () if denylist is None else denylist
        
        # 检查类是否在白名单
        if any(module_name == prefix or module_name.startswith(prefix + '.') for prefix in allowlist):
            return True
        # 检查类是否在黑名单
        if module_name in denylist:
            return False
        # 其他情况按默认规则处理类
        return not (module_name.startswith('builtins.') or module_name.startswith('__builtin__.'))
    
    # 2. 初始化并校验白名单和黑名单（针对实例）
    if use_default_filters:
        if allowlist is None:
            allowlist = ('my_module.', 'third_party_lib.')
        elif not isinstance(allowlist, Iterable) or isinstance(allowlist, (str, bytes)):
            raise TypeError("allowlist must be an iterable (not a string)")

        if denylist is None:
            denylist = (
                'builtins', '__builtin__', 'enum', 'dataclasses', 'typing',
                'sys', 'os', 'json', 'datetime'
            )
        elif not isinstance(denylist, Iterable) or isinstance(denylist, (str, bytes)):
            raise TypeError("denylist must be an iterable (not a string)")
    else:
        allowlist = () if allowlist is None else allowlist
        denylist = () if denylist is None else denylist

    cls = obj.__class__
    module_name = cls.__module__

    # 3. 排除基础类型
    if isinstance(obj, (
        bool, int, float, str, list, dict, tuple, set,
        bytes, bytearray, complex, type(None)
    )):
        return False

    # 4. 优先判断 dataclass 实例（排除类本身，且模块在白名单或非内置）
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        if (module_name in allowlist or 
            any(module_name.startswith(prefix + '.') for prefix in allowlist) or
            not (module_name.startswith('builtins.') or module_name.startswith('__builtin__.'))):
            return True

    # 5. 尝试匹配白名单模块
    if any(module_name == prefix or module_name.startswith(prefix + '.') for prefix in allowlist):
        return True

    # 6. 排除黑名单模块的对象
    if module_name in denylist:
        return False

    # 7. 非内置模块的类实例
    if not (module_name.startswith('builtins.') or module_name.startswith('__builtin__.')):
        return True

    # 8. 兜底：检查是否有自定义属性特征（适用于禁用默认过滤的场景）
    if hasattr(obj, '__dict__') or hasattr(obj, '__slots__'):
        return True

    # 9. 默认视为非自定义
    return False



class PostProcessor:
    @staticmethod
    def format_results(results: Any) -> Any:
        """
        内部方法：格式化结果（减少嵌套层次）
        特别处理 InsightFace 的字典列表嵌套结构
        """
        # 确保结果是列表（兼容单结果场景）
        if not isinstance(results, list):
            return [results] if results is not None else []

        if len(results) == 0: return []  # results 空列表表示是经过推理的空结果。而 None 表示未进行推理，所以格式化为空列表

        formatted = []
        for item in results:
            if item is None:
                formatted.append(None)
                continue

            # 处理列表/元组中的字典列表（InsightFace 典型结构）
            if isinstance(item, (list, tuple)) and all(isinstance(x, dict) for x in item):
                formatted.append(PostProcessor._stack_dict_list(item))
            # 处理单元素列表（解包）；PU-0：元组一律原样保留
            # （如 (gender, age)、(mask,) 这类非结构型结果不拆包）
            elif isinstance(item, list) and len(item) == 1:
                formatted.append(item[0])
            # ndarray/Tensor/元组/原始字典/对象直接保留（同对象直通）
            else:
                formatted.append(item)

        # 如果所有结果都是 None，则返回空列表
        if all(isinstance(f, type(None)) for f in formatted):
            formatted = []

        if formatted:
            if isinstance(formatted[0], dict): # 如果结果都是字典，则返回字典列表
                logger.warning(f"Formatted results type: {type(formatted)}, length: {len(formatted)}, items type: {type(formatted[0]) if formatted else None}, keys name: {formatted[0].keys()}")
            else:
                logger.warning(f"Formatted results type: {type(formatted)}, length: {len(formatted)}, items type: {type(formatted[0]) if formatted else None}, attribute name: {[attr for attr in dir(formatted[0]) if not attr.startswith('__') and not attr.endswith('__')]}")

            if hasattr(formatted[0], 'boxes'):
                logger.warning(f"Formatted results boxes of subattribute name: {[attr for attr in dir(formatted[0].boxes) if not attr.startswith('__') and not attr.endswith('__')] if formatted else str(None)}")

        return formatted

    @staticmethod
    def _stack_dict_list(dict_list: List[Dict]) -> Dict:
        """
        内部方法：堆叠字典列表中的同键值（将列表中的字典合并为单个字典）
        示例：[{'a':1}, {'a':2}] → {'a': [1,2]}
        保留键的原始顺序（按首次出现的顺序）
        """
        stacked = {}
        # 按顺序收集所有唯一的键（保留首次出现的顺序）
        all_keys = []
        for d in dict_list:
            for key in d.keys():
                if key not in all_keys:
                    all_keys.append(key)

        for key in all_keys:
            values = [d.get(key) for d in dict_list]
            stacked[key] = PostProcessor._try_stack_values(values)

        return stacked

    @staticmethod
    def _try_stack_values(values: List[Any]) -> Any:
        """
        内部方法：尝试堆叠同类型值（支持 numpy/PyTorch 数组）
        """
        # 过滤 None 值
        valid_values = [v for v in values if v is not None]
        if not valid_values:
            return values  # 全为 None 时返回原始列表

        # 检查类型一致性
        first_type = type(valid_values[0])
        if not all(isinstance(v, first_type) for v in valid_values):
            return values  # 类型不一致时返回原始列表

        # 尝试堆叠
        try:
            if isinstance(valid_values[0], np.ndarray):
                return np.stack(valid_values)
            elif isinstance(valid_values[0], torch.Tensor):
                return torch.stack(valid_values)
            elif isinstance(valid_values[0], (int, float)):
                return np.array(valid_values)
            else:
                return values  # 不支持的类型返回原始列表
        except Exception as e:
            logger.debug(f"Stack failed: {str(e)}. Return raw values.")
            return values

    @staticmethod
    def run(attr: Union[List[Union[np.ndarray, torch.Tensor, dict]], str], 
            sort_method: Optional[str] = "original",
            index: Optional[int] = None,
            dst_type: Optional[Union[np.ndarray, torch.Tensor]] = None,
            predictor: Optional[PredictorBase] = None,
            **kwargs
            ) -> Any:
        """
        结果后处理提取值（排序、索引选择、类型转换）
        参数：
            attr: 待处理的结果属性值（可以是 results 的 attr_values 列表或 attr_name 字符串）。注意不可以是 results。
            sort_method: 排序方式，默认为 "original"。可选 "original"、"conf"（大部分模型默认的排序）、"area"、"exact"、"confarea"、"exactarea"
            index: 索引选择，默认 None 即为获取所有结果。当数值超出索引范围时，返回最后一个结果。
            dst_type: 目标类型，默认 None 即为不转换数据类型。可选 np.ndarray、torch.Tensor
            predictor: 预测器，默认 None。当 attr 为 attr_name 时，用于从内部属性中提取对应属性值及其他配套属性。
            kwargs: 其他参数。当 attr 是 attr_values 时，用于排序的 confs、masks、boxes 等属性。如未传入，则影响排序相关功能。
        """
        # 步骤1：整理参数。确认 attr 类型和配套参数
        # 检查是否符合格式化(list 内部元素为 字典、自定义对象、np、torch)
        if isinstance(attr, str) and predictor:
            values = predictor.results_accessor(attr, data=predictor.formated_results)
        elif isinstance(attr, list) and attr:
            # 修正：允许列表中的元素为字典、自定义对象、np、torch
            # 检查每个元素是否为合法类型（字典、自定义对象、np、torch）
            valid_types = (dict, np.ndarray, torch.Tensor)
            # 假设自定义对象的判断函数为 is_custom_object（需根据实际情况实现）
            # 这里暂时移除对自定义对象的强制检查，或确保字典被包含在合法类型中
            if all(isinstance(item, valid_types) or (isinstance(item, object) and not isinstance(item, (list, tuple, set, str))) for item in attr):
                values = attr
            else:
                raise ValueError(f"attr list of items must be a [dict, custom object, np.ndarray, torch.Tensor], but got {type(attr[0])}")
        else:
            values = attr

        if predictor:
            confs = predictor.results_accessor("conf", data=predictor.formated_results) if hasattr(predictor.attr_mapping, "conf") else None
            masks = predictor.results_accessor("mask", data=predictor.formated_results) if hasattr(predictor.attr_mapping, "mask") else None
            boxes = predictor.results_accessor("box", data=predictor.formated_results) if hasattr(predictor.attr_mapping, "box") else None
        else:
            confs = kwargs.get("confs", None)
            masks = kwargs.get("masks", None)
            boxes = kwargs.get("boxes", None)

        # PU-0：mask 结果形态直通——sort_method=="mask" 或 values 全为
        # ndarray/Tensor（掩码/概率图）时不排序、不索引，仅保留类型转换。
        is_mask_result = sort_method == "mask" or PostProcessor._is_mask_result(values)
        effective_sort = "original" if is_mask_result else sort_method
        effective_index = None if is_mask_result else index

        # 循环 values 中的每个元素
        processed_values = []
        for i, value in enumerate(values):
            # 2.1：排序
            sorted_value = PostProcessor._single_sort(value, effective_sort, conf=confs[i] if confs else None,
                                                     mask=masks[i] if masks else None, box=boxes[i] if boxes else None)
            # 2.2：选择索引
            indexed_value = PostProcessor._single_index(sorted_value, effective_index)
            # 2.3：类型转换
            converted_value = PostProcessor._single_convert(indexed_value, dst_type)
            processed_values.append(converted_value)

        return processed_values

    @staticmethod
    def _is_mask_result(values: Any) -> bool:
        """PU-0：values 是否为纯掩码/数组形态（列表且元素全是 ndarray/Tensor）。"""
        return (
            isinstance(values, list)
            and len(values) > 0
            and all(isinstance(v, (np.ndarray, torch.Tensor)) for v in values)
        )

    @staticmethod
    def _single_sort(value: Any, sort_method: str, conf: Any = None, mask: Any = None, box: Any = None) -> Any:
        """内部方法：根据方法对结果排序"""
        if not isinstance(value, list) or len(value) <= 1 or sort_method in ("original", "mask"):
            return value

        # 示例：按置信度排序（假设每个元素有 'det_score' 字段）
        if sort_method == "conf":
            return sorted(value, key=lambda x: x.get('det_score', 0), reverse=True)
        elif sort_method == "area":
            return sorted(value, key=lambda x: (x['bbox'][3]-x['bbox'][1])*(x['bbox'][2]-x['bbox'][0]), reverse=True)
        # 可扩展其他排序方法...
        else:
            logger.warning(f"Unsupported sort method: {sort_method}. Return original order.")
            return value

    @staticmethod
    def _single_index(value: Any, index: Optional[int]) -> Any:
        """内部方法：选择指定索引的结果"""
        if index is not None and isinstance(value, list) and 0 <= index < len(value):
            return value[index]
        return value

    @staticmethod
    def _single_convert(value: Any, target_type: Optional[Union[np.ndarray, torch.Tensor]]) -> Any:
        """内部方法：转换结果数据类型"""
        if target_type is None or not hasattr(value, '__iter__'):
            return value  # 非列表或无需转换时返回原始值

        # 列表类型转换
        try:
            if target_type == np.ndarray:
                return np.array(value)
            elif target_type == torch.Tensor:
                return torch.tensor(value)
        except Exception as e:
            logger.warning(f"Type conversion failed: {str(e)}. Keep original type.")
        
        return value
