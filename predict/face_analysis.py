from typing import Dict, List, Union

import torch
import numpy as np

from insightface.app import FaceAnalysis

from .predictor import PredictorBase
from ..utils.mask_utils import mask_from_keypoints
from ..utils.logger import logger

class InsightFace(PredictorBase):
    def __init__(self, model_path=None, **kwargs):
        # 继承父类的初始化方法
        super().__init__()
        # 初始化当前模型推理基础类/库的实例
        self.name = "InsightFaceAdvanced"
        if model_path is not None:
            self.session, self.ctx_id = self._load(model_path, **kwargs)

        # 子类初始化自己的简写映射访问器
        self._init_accessor()
        self.helper()

    # 通过 InsightFace 库实例化一套模型组，所以不使用这个load方法
    def _load(self, model_path, **kwargs):
        """统一接口模型加载方法"""
        # 关键参数提取与校验
        name = kwargs.pop("name", "buffalo_l")
        providers = kwargs.pop("providers", "CPUExecutionProvider")
        ctx_id = max(0, int(kwargs.pop("ctx_id", 0)))  # 严格从kwargs移除

        # 执行提供者配置
        provider_options = [{"device_id": ctx_id}] if providers == "CUDAExecutionProvider" else None

        # 初始化日志（包含关键参数）
        logger.debug(f"初始化参数: name={name}, path={model_path}, device={ctx_id}, providers={providers}")

        session = FaceAnalysis(
            name=name,  # 须指定默认值或强制校验
            root=model_path,  # 对应原root参数
            providers=[providers],
            provider_options=provider_options
        )

        # 模型准备阶段
        session.prepare(ctx_id=ctx_id)
        return session, ctx_id  # session 是 InsightFace 库的 FaceAnalysis 类实例

    def _predict(self, size, **kwargs):  # size 是基类提供的统一推理尺寸接口参数，不可修改
        source = kwargs.get("source", None)  # 这里的 source 是单一的 hwc 形状的 numpy 数组，而不是 self.prepared_source 基类预处理的 hwc 形状的 numpy 数组列表
        logger.debug(f"{self.name} got source shpae: {source.shape}, & dtype:{source.dtype}, size: {size}")
        self.session.det_model.input_size=(size, size)  # det_model: <insightface.model_zoo.retinaface.RetinaFace object at 内存地址>

        result = self.session.get(source) if source is not None else None
        if not result:
            logger.warning(f"{self.name} is not Got results! type: {type(result)}")
            logger.debug(f"session: {self.session}, det_model: {self.session.det_model}, FA.det_size: {self.session.det_size}, input_size: {self.session.det_model.input_size}, source shape: {source.shape}, dtype: {source.dtype}")
        else:
            logger.info(f"{self.name} Got results! type: {type(result)}")
            if isinstance(result, (list, tuple)):
                logger.info(f"{self.name} Got results!\
                        items counts: {len(result)}, \
                        items type: {type(result[0])}")
        return result  # 因为这里不是包含 batch 的整个 source 的预测结果，所以是 result 而不是 results

    def get_mask_68(self, method, index, source=None, **kwargs):
        """
        根据 InsightFace 检测结果中人脸的 landmark_3d_68 生成 mask。

        参数：
        results (list): InsightFace 检测人脸返回结果，每张人脸字典的列表。

        返回：
        mask (torch.Tensor): 检测到的人脸 mask。
        """
        if self.results is None:
            self._process_predict(source, **kwargs)

        masks = []
        for result in self.results:
            if result is not None and "landmark_3d_68" in result:
                m_68 = mask_from_keypoints(np.stack(result["landmark_3d_68"]), self.shape)
                masks.append(torch.from_numpy(m_68))
        mask = torch.cat(masks) if len(masks) > 0 else None

        return mask

    # 辅助函数用于打印预测日志
    def print_predict_log(self, predict_log):
        predict_log_str = ", ".join(predict_log)
        log_items = predict_log_str.split(", ")
        for item in log_items:
            logger.debug(item.strip())

    # 模型信息及配置单
    predict_config = {
        # 模型基本信息（不影响预测，仅作为文档，可根据需要进行编写）
        "info":{
            "name":"insightface",
            "version":"0.73",
            "type":"face_analysis",
            "repo":"https://github.com/deepinsight/insightface",
            "paper":"https://arxiv.org/abs/1703.09507",
            "desc":f"返回结果包含人脸边界框、置信度、5点关键点、2d106点关键点、3d68点关键点、姿态、年龄、性别、特征向量。"
                f"整合预测类 FaceAnalysis 类，返回结果的格式是列表嵌套字典，每个字典代表一个检测到的人脸。不支持 batch 模式预测。"
            },
        # 【必备】模型推理的数据需求。用于数据预处理
        "source":{
            "type": "image",  # 模型推理需要的数据类型
            "format": "hwc",  # 模型推理需要的数据形状维度顺序
            "dtype": np.uint8,   # 模型推理需要的数据类型
            },
        # 【必备】模型推理的支持参数及默认值。用于参数合法性校验和自动补齐
        "default_parameters": {
            "providers": "CPUExecutionProvider",  # 模型初始化设备，或"CUDAExecutionProvider"
            "ctx_id": 0,  # 模型初始化 cuda 的索引号，默认0
            "det_size": (640,640),  # 预测 size
            "det_thresh": 0.5,  # 置信度过滤阈值，默认值 0.5。即 confidence （conf）阈值。
            "nms": 0.4,  # 非极大值抑制（Non-Maximum Suppression）阈值，默认值 0.4。即 IoU 阈值，用于过滤重叠的检测框。
            "max_face": -1,  # 每幅图像返回的最大检测数。限制单次推理可检测到的目标总数，防止密集场景产生过多输出。
            "vis": False,  # 在推理过程中激活模型特征的可视化（Vision），默认值 False。从而深入了解模型 "看到 "了什么。这对调试和模型解释非常有用。
            },
        # 模型推理的输出结果格式（未来扩展直接根据 type 规范化数据输出结构的方法）
        "result_type": List[Dict[str, Union[int, np.ndarray]]],
        # 对象型推理结果属性名
        "result_attributes": None,
        # 字典型推理结果的键名
        "result_keys": {
            "bbox": np.float32,
            # 定义为四元组(x1, y1, x2, y2)，代表检测到的人脸边界框的左上角坐标(x1, y1)和右下角坐标(x2, y2)。
            # 类型: 列表，每个元素为NumPy数组，每个数组形状为(4,)，即(d,)，表示一张图片中检测到的所有人脸的边界框。
            # 示例: [array([x1, y1, x2, y2], dtype=float32), array([x1, y1, x2, y2], dtype=float32)]
            "det_score": np.float32,
            # 标量值，代表模型对于检测到人脸的置信度分数。
            # 类型: 列表，每个元素为1个浮点数（FLOAT），即人脸检测的置信度分数。
            # 示例: [score1, score2]
            "age": int,
            # 整数，代表预测的年龄。
            # 类型: 列表，每个元素为1个整数（INT），即预测的年龄。
            # 示例: [age1, age2]
            "gender": int,
            # 二进制整数（0代表女性，1代表男性）
            # 类型: 列表，每个元素为二进制整数（INT），即预测的性别信息。
            # 示例: [gender1, gender2]，具体格式依据实际返回（如字符串或整数）。
            "kps": np.float32,
            # 关键点坐标，每个关键点为(x, y)坐标对
            # 类型: 列表，每个元素为NumPy数组，数组形状为(5, 2)，即(n, d)，表示5个关键点的二维坐标。
            # 示例: [array([[x1,y1],[x2,y2],……[x5,y5]], dtype=float32), array([[x1,y1],[x2,y2],……[x5,y5]], dtype=float32)]
            "landmark_2d_106": np.float32,
            # 关键点坐标，每个关键点为(x, y)坐标对
            # 类型: 列表，每个元素为NumPy数组，数组形状为(106, 2)，即(n, d)，表示106个关键点的面部细节二维坐标。
            # 示例: [array([[x1,y1],[x2,y2],……[x106,y106]], dtype=float32), array([[x1,y1],[x2,y2],……[x106,y106]], dtype=float32)]
            "landmark_3d_68": np.float32,
            # 关键点坐标，每个关键点为3维(x, y, z)
            # 类型: 列表，每个元素为NumPy数组，数组形状为(68, 3)，即(n, d)，表示68个关键点的面部细节三维坐标。
            # 示例: [array([[x1,y1,z1],[x2,y2,z2],……[x68,y68,z68]], dtype=float32), array([[x1,y1,z1],[x2,y2,z2],……[x68,y68,z68]], dtype=float32)]
            "pose": np.float32,
            # 表示检测到的人脸姿态信息，每个姿态由三个元素组成
            # 类型: 列表，每个元素为NumPy数组，每个数组形状为(3,)，即(d,)，分别对应于一个面部的姿态信息。
            # 示例: [[pitch1, yaw1, roll1], [pitch2, yaw2, roll2]]
            # pitch: 俯仰角，正值表示抬头，负值表示低头。
            # yaw: 偏航角，正值表示向右转头，负值表示向左转头。
            # roll: 翻滚角，正值表示脸部右侧抬起，负值表示脸部左侧抬起。
            "embedding": np.float32,
            # 人脸特征向量，固定256维长度的浮点数列表，表示人脸的高维特征表示。
            # 类型: 列表，每个元素为NumPy数组，每个数组形状为(256,)，即(d,)，表示人脸的嵌入向量。
            # 示例: [array([n1,n2,……n256], dtype=float32), array([n1,n2,……n256], dtype=float32)]
            # 通过这样的归类和格式整理，我们可以清晰地看到每种数据类型的结构，便于在实际应用中进行数据处理和分析。
            },
    }

    # 统一的参数接口映射
    PARAM_MAP = {
        "conf":"det_thresh",
        "iou":"nms",
        "size":"det_size",
    }
    # 统一的结果属性接口映射
    RESULT_MAP = {
        "box": "bbox",
        "conf": "det_score",
        "embed": "embedding",
    }

    # 检测、分割、分析、分类模型，预测结果获取方法字典
    """
    is_dict: 是否字典型数据格式。
    custom_map: 自定义映射关系，主要把最常用的如：box、conf、mask、kps、embed等数据提取用统一的命名方式映射出来，便于不同模型统一调用语法。
    key: 对象型数据，输入子对象名、属性名；字典型数据，输入子字典名、键名。
    """


THRESHOLDS = { # from DeepFace
        "VGG-Face": {"cosine": 0.68, "euclidean": 1.17, "L2_norm": 1.17},
        "Facenet": {"cosine": 0.40, "euclidean": 10, "L2_norm": 0.80},
        "Facenet512": {"cosine": 0.30, "euclidean": 23.56, "L2_norm": 1.04},
        "ArcFace": {"cosine": 0.68, "euclidean": 4.15, "L2_norm": 1.13},
        "Dlib": {"cosine": 0.07, "euclidean": 0.6, "L2_norm": 0.4},
        "SFace": {"cosine": 0.593, "euclidean": 10.734, "L2_norm": 1.055},
        "OpenFace": {"cosine": 0.10, "euclidean": 0.55, "L2_norm": 0.55},
        "DeepFace": {"cosine": 0.23, "euclidean": 64, "L2_norm": 0.64},
        "DeepID": {"cosine": 0.015, "euclidean": 45, "L2_norm": 0.17},
        "GhostFaceNet": {"cosine": 0.65, "euclidean": 35.71, "L2_norm": 1.10},
    }

