from typing import List, Tuple, Union

import torch
import numpy as np
from PIL import Image

from ultralytics import YOLO

from .predictor import PredictorBase
'''
NOTSET（0）：这是默认的日志级别，如果未显式设置日志级别，将使用此级别。通常，这意味着继承自父日志器的级别。
DEBUG（10）：详细的信息，通常仅在诊断问题时使用。
INFO（20）：确认一切按预期运行的消息。
WARNING（30）：表明有潜在问题的情况，但软件仍可正常运行。
ERROR（40）：发生错误，软件无法执行某些功能。
CRITICAL（50）：严重的错误，表明软件可能无法继续运行。
'''

from ..utils.logger import logger


class UltralyticsYOLO(PredictorBase):

    def __init__(self, model_path=None, **kwargs):
        # 继承父类的初始化方法
        super().__init__()
        # 初始化当前模型推理基础类/库的实例
        self.name = (f"UltralyticsYOLO")
        if model_path is not None:
            self.model = UltralyticsYOLO._load(model_path, **kwargs)

        # 子类初始化自己的简写映射访问器
        # self._init_simp()
        self._init_accessor()

    @classmethod
    def _load(cls, model_path, **kwargs):
        device = kwargs.get("device", "cpu")
        model = YOLO(model_path)
        model.to(torch.device(device))
        return model

    def _predict(self, size, **kwargs):
        args_copy = kwargs.copy()
        source = args_copy.pop("source")  # 这里的 source 是单一的 hwc 形状的 numpy 数组，而不是 self.prepared_source 基类预处理的 hwc 形状的 numpy 数组列表
        logger.info(f"{self.name} got source shpae: {source.shape}, & dtype:{source.dtype}, size: {size}")
        args_copy.update(imgsz=size)
        result = self.model.predict(source, **args_copy)
        logger.warning(f"{self.name}._predict Got result type: {type(result)}")
        return result[0] if isinstance(result, list) and len(result) == 1 else result  # Numpy 为输入时，即使没有 batch 也会返回 list，所以这里需要为单一批次降维

    predict_config = {
        "info": {
            "baselib": "UltraLaytics.YOLO",
            "version": "8.3.34",
            "author": "Ultralytics",
            "repo": "https://github.com/ultralytics/",
            "type": ["object_detection", "instance_segmentation", "pose_detection", "classification"],
            "description": "支持 YOLO 各版本检测、分割、姿态估计、分类等任务，支持多种数据格式输入，支持多种后处理方式，支持多种模型输出格式。",
        },
        "source": {
            "type": "image",
            "format": ["hwc", "bchw", "pil"],  # 输入数据格式，对应 dtype 列表顺序
            "dtype": [np.uint8, torch.float32, "rgb"],  # 输入数据类型，对应 format 列表顺序
        },
        "default_parameters":{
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
        },
        "result_type": Union[List[object], object],  # 预测结果的类型，带 batch 维度的目标是列表，无 batch 维度的目标是单个对象。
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

    # 预测类别参数
    classes = {
        "person":0,
        "bicycle":1,
        "car":2,
        "motorcycle":3,
        "airplane":4,
        "bus":5,
        "train":6,
        "truck":7,
        "boat":8,
        "traffic light":9,
        "fire hydrant":10,
        "stop sign":11,
        "parking meter":12,
        "bench":13,
        "bird":14,
        "cat":15,
        "dog":16,
        "horse":17,
        "sheep":18,
        "cow":19,
        "elephant":20,
        "bear":21,
        "zebra":22,
        "giraffe":23,
        "backpack":24,
        "umbrella":25,
        "handbag":26,
        "tie":27,
        "suitcase":28,
        "frisbee":29,
        "skis":30,
        "snowboard":31,
        "sports ball":32,
        "kite":33,
        "baseball bat":34,
        "baseball glove":35,
        "skateboard":36,
        "surfboard":37,
        "tennis racket":38,
        "bottle":39,
        "wine glass":40,
        "cup":41,
        "fork":42,
        "knife":43,
        "spoon":44,
        "bowl":45,
        "banana":46,
        "apple":47,
        "sandwich":48,
        "orange":49,
        "broccoli":50,
        "carrot":51,
        "hot dog":52,
        "pizza":53,
        "donut":54,
        "cake":55,
        "chair":56,
        "couch":57,
        "potted plant":58,
        "bed":59,
        "dining table":60,
        "toilet":61,
        "tv":62,
        "laptop":63,
        "mouse":64,
        "remote":65,
        "keyboard":66,
        "cell phone":67,
        "microwave":68,
        "oven":69,
        "toaster":70,
        "sink":71,
        "refrigerator":72,
        "book":73,
        "clock":74,
        "vase":75,
        "scissors":76,
        "teddy bear":77,
        "hair drier":78,
        "toothbrush":79,
        }