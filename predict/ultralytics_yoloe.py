'''
from typing import List, Tuple, Union, Optional, Dict
import torch
import numpy as np
from pathlib import Path

import clip

from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor, YOLOEVPDetectPredictor
from ultralytics.nn.text_model import TextModel
from ultralytics.utils.torch_utils import smart_inference_mode

from .predictor import PredictorBase
from ..utils.common_utils import OpsType, OpsVisionFormat
from ..operations.box import OpsBox
from ..utils.logger import logger

import traceback

class CustomTextModel(TextModel):
    """完全自定义的文本模型实现"""
    
    def __init__(self, device: torch.device, model_path: str):
        """
        初始化自定义文本模型
        
        Args:
            device: 计算设备
            model_path: 本地模型文件路径
        """
        super().__init__()
        self.encoder = torch.jit.load(model_path, map_location=device)
        self.tokenizer = clip.tokenize
        self.device = device

    def tokenize(self, texts: List[str]) -> torch.Tensor:
        return self.tokenizer(texts).to(self.device)

    @smart_inference_mode()
    def encode_text(self, texts: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return self.encoder(texts).to(dtype)


class UltralyticsYOLOE(PredictorBase):
    def __init__(self, model_path, device, **kwargs):
        super().__init__(**kwargs)
        self.model = self._load(model_path, device, text_model_path=kwargs.get('text_model_path', None))
        self.device = device

    @classmethod
    def _load(cls, model_path, device, text_model_path=None):
        # 加载主模型
        model = YOLOE(model_path).to(device)

        # 自定义文本模型
        if text_model_path:
            if not Path(text_model_path).exists():
                raise FileNotFoundError(f"Text model not found: {text_model_path}")

            # 用自定义文本模型实例覆盖 Ultralytics 的文本模型
            custom_text_model = CustomTextModel(torch.device(device), text_model_path)
            model.model.text_model = custom_text_model

            # 关键：覆盖文本嵌入生成方法
            def patched_get_text_pe(names):
                tokens = custom_text_model.tokenize(names)
                return custom_text_model.encode_text(tokens)
            model.model.get_text_pe = patched_get_text_pe

            # 验证
            test_emb = model.model.get_text_pe(["test"])
            logger.info(f"Custom text model loaded. Test embedding shape: {test_emb.shape}")

        return model

    def _prepare_kwargs(self, kwargs):
        """YOLOE专用参数处理"""
        # 1. 调用父类基础参数处理
        kwargs = super()._prepare_kwargs(kwargs)
        
        # 2. 处理 YOLOE 特有的文本提示
        if "texts" in kwargs:
            texts = kwargs["texts"]
            if isinstance(texts, str):
                kwargs["texts"] = [t.strip() for t in texts.split(",")]
        
        # 3. 处理 YOLOE 特有的视觉提示（如果有边界框）
        if "bboxes" in kwargs:
            # 确保源数据已格式化
            if not hasattr(self, 'prepared_source') or self.prepared_source is None:
                raise RuntimeError("Source data must be formatted before preparing vpe")
            
            # 准备最终的vpe张量
            kwargs["vpe"] = self._prepare_vpe(kwargs.pop("bboxes"))
        
        return kwargs
    
    def _prepare_vpe(self, bboxes):
        """准备最终的vpe张量（BNHW形状）"""
        # 1. 验证边界框格式
        boxes_arr, ndim, sdim = OpsBox.validate(bboxes)
        
        # 2. 获取格式化后的源数据信息
        if isinstance(self.prepared_source, list):
            # 列表格式：每项是单张图像
            b = len(self.prepared_source)
            dst_shapes = []
            src_sizes = self.orig_size  # 使用PredictorBase记录的原始尺寸
            
            for img in self.prepared_source:
                # 获取格式化后的尺寸和目标尺寸
                format, size, shape = OpsVisionFormat.check(img, extra=False)
                dst_shapes.append(size)
        else:
            # 张量格式：批量处理
            b = self.prepared_source.shape[0]
            format, size, shape = OpsVisionFormat.check(self.prepared_source, extra=False)
            dst_shapes = size
            src_sizes = self.orig_size
        
        # 3. 处理批次维度
        if ndim == 2:
            boxes_arr = [boxes_arr] * b
        elif len(boxes_arr) != b:
            boxes_arr = boxes_arr[:b]  # 截断
            if len(boxes_arr) < b:
                boxes_arr += [np.zeros((0, 4), dtype=np.float32)] * (b - len(boxes_arr))
        
        # 4. 为每个批次生成类别ID（从0到n-1）
        cls_arr = []
        for boxes in boxes_arr:
            n = boxes.shape[0]
            cls_arr.append(np.arange(n, dtype=np.int32))
        
        # 5. 创建vpe张量 (使用实际源代码中的方法)
        vpe_list = []
        for i in range(b):
            # 创建单张图像的vpe
            vpe_single = self._create_single_vpe(
                boxes_arr[i], 
                cls_arr[i],
                dst_shape=dst_shapes[i],  # 目标尺寸
                src_shape=src_sizes[i]    # 原始尺寸
            )
            
            # 如果是列表格式，保持batch=1的张量形式
            if isinstance(self.prepared_source, list):
                vpe_list.append(vpe_single)
            else:
                vpe_list.append(vpe_single)
        
        # 6. 根据源数据格式决定返回类型
        if isinstance(self.prepared_source, list):
            return vpe_list  # 返回batch=1的张量列表
        else:
            return torch.stack(vpe_list).to(self.prepared_source.device)  # 返回批量张量
    
    def _create_single_vpe(self, bboxes, cls, dst_shape, src_shape):
        """为单张图像创建vpe张量（使用源代码中的方法）"""
        # 1. 创建YOLOEVPDetectPredictor实例
        predictor = YOLOEVPDetectPredictor()
        
        # 2. 设置提示
        predictor.set_prompts({
            "bboxes": bboxes,
            "cls": cls
        })
        
        # 3. 调用实际存在的处理方法
        return predictor._process_single_image(
            dst_shape=dst_shape,
            src_shape=src_shape,
            category=cls,  # 使用类别数组
            bboxes=bboxes
        )

    def _predict(self, size, **kwargs):
        """执行预测的核心方法"""
        source = args_copy.pop("source")
        # TODO：按 size 指定的尺寸预处理源数据
        try:
            # 1. 处理文本提示
            if "texts" in kwargs:
                names = [c.strip() for c in kwargs.pop("texts").split(",")]
                logger.info(f"文本提示: {names}")
                if names:
                    try:
                        # 同时获取类名和嵌入向量
                        embeddings = self.model.get_text_pe(names)
                        if embeddings.ndim == 2:
                            embeddings = embeddings[None, ...]
                        logger.info(f"文本嵌入形状: {embeddings.shape}")
                        
                        # 正确调用 set_classes (同时传入类名和嵌入向量)
                        logger.debug("设置文本类别...")
                        self.model.set_classes(names, embeddings)  # 关键修复：同时传入两个参数
                        logger.debug("文本类别设置成功")
                    except Exception as text_e:
                        logger.error(f"处理文本提示失败: {str(text_e)}\n{traceback.format_exc()}")
            
            # 2. 处理视觉提示
            visual_prompts = None
            if "bboxes" in kwargs:
                try:
                    bboxes = kwargs.pop("bboxes")
                    logger.debug(f"原始边界框: {bboxes}")
                    bboxes, ndim, sdim = OpsBox.validate(bboxes)
                    logger.debug(f"验证后边界框: {bboxes}")
                    visual_prompts = {"bboxes": bboxes}
                except Exception as bbox_e:
                    logger.error(f"处理边界框失败: {str(bbox_e)}\n{traceback.format_exc()}")
                    visual_prompts = None

            if "cls" in kwargs:
                try:
                    cls = kwargs.pop("cls")
                    logger.debug(f"原始类别: {cls}")
                    cls = OpsType.convert(cls, dtype=np.int32)
                    logger.debug(f"转换后类别: {cls}")
                    visual_prompts = visual_prompts or {}
                    visual_prompts["cls"] = np.array(cls)
                except Exception as cls_e:
                    logger.error(f"处理类别失败: {str(cls_e)}\n{traceback.format_exc()}")
                    visual_prompts = None

            # 3. 准备推理参数
            args_copy = kwargs.copy()
            args_copy.update(imgsz=size)
            logger.debug(f"推理参数: {args_copy}")
            
            # 4. 执行推理
            try:
                if visual_prompts:
                    logger.info("使用视觉提示进行推理")
                    results = self.model.predict(
                        source, 
                        visual_prompts=visual_prompts,
                        predictor=YOLOEVPSegPredictor,
                        **args_copy
                    )
                else:
                    logger.info("使用常规推理")
                    results = self.model.predict(source, **args_copy)
            except Exception as predict_e:
                logger.error(f"推理失败: {str(predict_e)}\n{traceback.format_exc()}")
                raise
            
            # 5. 处理结果
            return results[0] if isinstance(results, list) and len(results) == 1 else results
        
        except Exception as main_e:
            logger.error(f"_predict 方法失败: {str(main_e)}\n{traceback.format_exc()}")
            raise

    predict_config = {
        "info": {
            "baselib": "Ultralytics.YOLOE",
            "version": "8.3.166",
            "support": ["object_detection", "instance_segmentation"],
        },
        "source": {
            "type": "image",
            "format": "hwc",
            "dtype": np.uint8,
        },
        "default_parameters": {
            # ultralytics 库推理通用参数
            "source": "ultralytics/assets",  # str 指定推理的数据源。可以是图像路径、视频文件、目录、URL 或用于实时馈送的设备 ID。支持多种格式和来源，可灵活应用于不同类型的输入。
            "conf": 0.25,  # float 设置检测的最小置信度阈值。如果检测到的对象置信度低于此阈值，则将不予考虑。调整该值有助于减少误报。
            "iou": 0.7,  # float 非最大抑制 (NMS) 的交叉重叠(IoU) 阈值。较低的数值可以消除重叠的方框，从而减少检测次数，这对减少重复检测非常有用。
            "imgsz": 640,  # Union[int, Tuple[int,int]]定义用于推理的图像大小。可以是一个整数 640 或一个（高度、宽度）元组。适当调整大小可以提高检测效率 精确度 和处理速度。
            "rect": True,  # bool 如果启用，则会对图像的较短边进行最小填充，直到其可以被步幅整除，从而提高推理速度。如果禁用，则会在推理过程中将图像填充为正方形。
            "half": False,  # bool 启用半精度（FP16）推理，可加快支持的 GPU 上的模型推理速度，同时将对精度的影响降至最低。
            "device": None,  # str 指定用于推理的设备（例如：cpu, cuda:0 ......）。允许用户选择CPU 、特定GPU 或其他计算设备执行模型。
            "batch": 1,  # int 指定推理的批量大小（仅当来源为 目录、视频文件或 .txt 文件).更大的批次规模可以提供更高的吞吐量，缩短推理所需的总时间。
            "max_det": 300,  # int 每幅图像允许的最大检测次数。限制模型在单次推理中可以检测到的物体总数，防止在密集场景中产生过多的输出。
            "vid_stride": 1,  # int 视频输入的帧间距。允许跳过视频中的帧，以加快处理速度，但会牺牲时间分辨率。值为 1 时处理每一帧，值越大跳帧越多。
            "stream_buffer": False,  # bool 决定是否对接收到的视频流帧进行排队。如果 False在这种情况下，旧帧会被丢弃，以容纳新帧（针对实时应用进行了优化）。如果 True会将新帧在缓冲区中排队，确保不会跳过任何帧，但如果推理的 FPS 低于流的 FPS，就会造成延迟。
            "visualize": False,  # bool 在推理过程中激活模型特征的可视化，从而深入了解模型 "看到 "了什么。这对调试和模型解释非常有用。
            "augment": False,  # bool 可对预测进行测试时间增强（TTA），从而在牺牲推理速度的情况下提高检测的鲁棒性。
            "agnostic_nms": False,  # bool 启用与类别无关的非最大抑制 (NMS)，可合并不同类别的重叠方框。这在多类检测场景中非常有用，因为在这种场景中，类的重叠很常见。
            "classes": None,  # list[int] 根据一组类别 ID 过滤预测结果。只有属于指定类别的检测结果才会返回。这对于在多类检测任务中集中检测相关对象非常有用。
            "retina_masks": False,  # bool 返回高分辨率分割掩码。如果启用，返回的掩码 (masks.data) 将与原始图像大小一致。如果禁用，它们将与推理过程中使用的图像大小一致。
            "embed": None,  # List[int] 指定从中提取特征向量或嵌入的层。这对聚类或相似性搜索等下游任务非常有用。
            "project": None,  # str 保存预测结果的项目目录名称，如果 save 已启用。
            "name": None,  # str 预测运行的名称。用于在项目文件夹内创建一个子目录，在下列情况下存储预测输出结果 save 已启用。
            "stream": False,  # bool 通过返回结果对象生成器，而不是一次性将所有帧加载到内存中，从而实现对长视频或大量图像的高效内存处理。
            "verbose": True,  # bool 控制是否在终端显示详细的推理日志，提供预测过程的实时反馈。
            # Ultralytics YOLOE 模型特有参数
            "texts": None,          # 文本提示，List[str]
            #"visual_prompts": None,  # 视觉提示，Dict[str, np.ndarray]。将其键拆解为 "bboxes" 和 "cls" 参数。
            #{  # 视觉提示支持的键值说明
            "bboxes": None,  # 视觉提示框 [[x1,y1,x2,y2], ...]。(n, 4) 形状 np.array ，float32 类型。
            "cls": None,  # 类别提示 [cls, ...] 。(n, 1) 形状 np.array ，整数型。长度与 bboxes 相同。
            #},
        },
        "result_attributes": {
            "orig_img": np.ndarray,  # 原始图像作为一个 numpy 数组
            "orig_shape": tuple,  # 原始图像尺寸 (高度, 宽度)
            "path": str,  # 图像文件路径
            "save_dir": str,  # 预测结果的保存目录
            "speed": dict,  # 预处理、推理、后处理的速度字典
            "_keys": tuple,  # 属性名称元组
            "names": dict,  # 类别ID到类别名称的映射字典
            "boxes": {
                "data": torch.Tensor,  # 包含检测框及置信度、类别数据的原始张量，[x1, y1, x2, y2, conf, cls]
                "orig_shape": tuple,  # 原始图像尺寸 (高度, 宽度)
                "is_track": bool,  # 标记检测框数据是否包含跟踪ID
                "xyxy": torch.Tensor,  # 检测框在 [x1, y1, x2, y2] 格式下的坐标
                "conf": torch.Tensor,  # 每个检测框的置信度分数
                "cls": torch.Tensor,  # 每个检测框的类别标签
                "id": torch.Tensor,  # 每个检测框的跟踪ID（如果可用）
                "xywh": torch.Tensor,  # 检测框在 [center_x, center_y, width, height] 格式下的坐标
                "xyxyn": torch.Tensor,  # 归一化 [x1, y1, x2, y2] 检测框坐标，相对于 orig_shape
                "xywhn": torch.Tensor,  # 归一化 [center_x, center_y, width, height] 检测框坐标
            },
            "keypoints": {
                "data": torch.Tensor,  # 包含关键点数据的原始张量
                "orig_shape": tuple,  # 原始图像尺寸 (高度, 宽度)
                "has_visible": bool,  # 标记是否有可见性信息可用于关键点
                "xy": torch.Tensor,  # 关键点坐标在 [x, y] 格式下
                "xyn": torch.Tensor,  # 归一化关键点坐标在 [x, y] 格式下，相对于 orig_shape
                "conf": torch.Tensor,  # 每个关键点的置信度值（如果可用）
            },
            "masks": {
                "data": np.ndarray,  # 包含掩码数据的原始张量或数组
                "orig_shape": tuple,  # 原始图像尺寸 (高度, 宽度)
                "xy": list,  # 像素坐标的段列表
                "xyn": list,  # 归一化段列表
            },
            "obb": {
                "data": torch.Tensor,  # 包含OBB框坐标及其相关数据的原始张量
                "orig_shape": tuple,  # 原始图像尺寸 (高度, 宽度)
                "is_track": bool,  # 标记OBB框数据是否包含跟踪ID
                "xywhr": torch.Tensor,  # OBB框在 [x_center, y_center, width, height, rotation] 格式下的坐标
                "conf": torch.Tensor,  # 每个OBB框的置信度分数
                "cls": torch.Tensor,  # 每个OBB框的类别标签
                "id": torch.Tensor,  # 每个OBB框的跟踪ID（如果可用）
                "xyxyxyxy": torch.Tensor,  # OBB框在 8 点 [x1, y1, x2, y2, x3, y3, x4, y4] 格式下的坐标
                "xyxyxyxyn": torch.Tensor,  # 归一化 8 点坐标，相对于 orig_shape
                "xyxy": torch.Tensor,  # 轴对齐的检测框在 [x1, y1, x2, y2] 格式下的坐标
            },
            "probs": {
                "data": torch.Tensor,  # 包含分类概率的原始张量或数组
                "orig_shape": None,  # 原始图像尺寸 (高度, 宽度)，此字段未使用
                "top1": int,  # 概率最高的类别的索引
                "top5": list,  # 概率最高的五个类别的索引列表
                "top1conf": torch.Tensor,  # 概率最高的类别的置信度分数
                "top5conf": torch.Tensor,  # 概率最高的五个类别的置信度分数列表
            }
        },
        "result_keys": None,
    }

    PARAM_MAP = {
        # "conf": "conf",
        # "iou": "iou",
        # 只需要映射与接口名不一致的参数
        "size": "imgsz",
    }

    RESULT_MAP = {
            "box":"boxes,xyxy",  # 检测框统一接口名 box
            "conf":"boxes,conf",  # 置信度统一接口名 conf
            "label":"boxes,cls",  # 检测框对应的标签统一接口名 label
            "mask":"masks,data",  # 掩码统一接口名 mask
            "kps":"keypoints,xy",  # 关键点统一接口名 kps
            "obb": "obb,xyxyxyxy",  # OBB框统一接口名 obb
            "prob":"probs,data",  # 概率统一接口名 prob
    }
'''