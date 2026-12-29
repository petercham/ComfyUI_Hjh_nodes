# PU-2 施工票头（审计关口 CONDITIONAL 5 条必改点，逐条落实）：
# 1. 节点路径不走基类 get()：remove_bg/prepare_inputs/clip_image_by_mask/
#    input_size/predict 同名兼容入口保留原签名与语义；_predict 只承载实现本体。
# 2. registry.py 仅作惰性发现面，不替换 model_nodes 三工厂、不被节点引用。
# 3. 权重缺失阶段只交付结构/mock 级证据，runtime 对拍记 BLOCKED（见测试）。
# 4. 降级冒烟：未知文件名仍 MODEL_SETTINGS KeyError、ORT 原始异常直通，
#    不新增任何错误包装。
# 5. 禁区零触碰：predictor.py / face_predict.py / birefnet / __init__.py /
#    三个节点文件。
import onnxruntime
import numpy as np
import cv2
import os

from ..utils.logger import logger
from .predictor import PredictorBase

def get_inputs(session):
    inputs = session.get_inputs()
    input_names = []
    for inp in inputs:  
        input_names.append(inp.name)

    input_cfg = inputs[0]
    input_shape = input_cfg.shape
    input_shape = input_shape
    input_size = tuple(input_shape[2:4][::-1])
    
    return (input_names, input_size,)

def get_outputs(session):
    outputs = session.get_outputs()
    output_names = []
    for out in outputs:  
        output_names.append(out.name)
    return output_names

MODEL_SETTINGS = {
    "isnet-anime.onnx": {
        "mean": (0.485, 0.456, 0.406),
        "std": (1.0, 1.0, 1.0),
        "size": (1024, 1024),
    },
    "isnet-general-use.onnx": {
        "mean": (0.485, 0.456, 0.406),
        "std": (1.0, 1.0, 1.0),
        "size": (1024, 1024),
    },
    "u2net.onnx": {
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "size": (320, 320),
    },
    "u2net_human_seg.onnx": {
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "size": (320, 320),
    },
    "u2net_cloth_seg.onnx": {
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "size": (768, 768),
    },
    # MODNet official photographic portrait matting (ZHKKKe/MODNet onnx/inference_onnx.py):
    # input [1,3,512,512] RGB, normalize (x-127.5)/127.5 on 0-255 pixels, i.e.
    # mean/std 0.5/0.5 after prepare()'s /np.max normalization; output [1,1,H,W] alpha in [0,1].
    "modnet_photographic_portrait_matting.onnx": {
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
        "size": (512, 512),
    },
    # rembg ben3 session (danielgatis/rembg rembg/sessions/ben3.py): ONNX export
    # already applies sigmoid, output alpha in [0,1]; ImageNet mean/std, 1024x1024.
    "ben3.onnx": {
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "size": (1024, 1024),
    },
}

class RemoveBackground(PredictorBase):
    # PU-2：mask 概率图型，走 single 固定尺寸直调 _predict，不做多尺度扫描。
    # _format_source 只做 hwc/uint8 格式归一；归一化数学（/np.max + mean/std）
    # 唯一入口是 prepare()，由 _predict/remove_bg 调用，不得叠加处理。
    predict_mode = "single"
    predict_config = {
        "source": {
            "type": "image",
            "format": "hwc",
            "dtype": np.uint8,
        },
        "default_parameters": {},
        "result_type": None,
        "result_attributes": None,  # 非结构型结果（mask ndarray），不建访问器
        "result_keys": None,
    }
    PARAM_MAP = {}
    RESULT_MAP = {}  # 非结构型结果，不补映射（审签必改点 1）

    def __init__(self, modle_path, provider='CUDAExecutionProvider', device=0):
        super().__init__()
        self.session = self._load(modle_path, provider, device)
        self.input_names, self.input_size = get_inputs(self.session)
        self.output_names = get_outputs(self.session)
        model_name = os.path.basename(modle_path)
        settings = MODEL_SETTINGS[model_name]
        # get_inputs 只在图维度为整数时能读出 (W, H)；动态维度导出
        # （如 Xenova/modnet 的 ['batch_size', 3, 'height', 'width']）
        # 会得到符号名，回退到 MODEL_SETTINGS 登记的固定推理尺寸。
        if not all(isinstance(d, int) for d in self.input_size):
            self.input_size = tuple(settings["size"])
        self.mean = settings["mean"]
        self.std = settings["std"]
        
        logger.debug(f"model_name loaded, mean: {self.mean}, std: {self.std}, input_names: {self.input_names}, input_size: {self.input_size}, output_names: {self.output_names}")

        self.orig_shape = None

    def _load(self, model_path, provider='CUDAExecutionProvider', device=0):
        """PU-2：基类加载钩子，委托既有 classmethod load() 构建 ORT 会话。

        报错口径不变：InferenceSession 的原始异常直通，不新增包装。
        """
        return type(self).load(model_path, provider, device)

    def _predict(self, size, source=None, **kwargs):
        """PU-2：single 模式实现本体——prepare（唯一归一化入口）+ predict。

        size 忽略：节点已按 input_size 预缩放；基类 get() 路径的固定 size
        仅作分发参数。返回 mask ndarray（与 predict() 一致，不包元组）。
        """
        prepared_image = self.prepare(source)
        return self.predict(prepared_image)

    @classmethod
    def load(cls, model_path,provider='CUDAExecutionProvider', device=0):
        
        if provider == "CUDAExecutionProvider":
            provider_options =[{'device_id': device}]
        else:
            provider_options = None

        session = onnxruntime.InferenceSession(
            model_path,
			providers=[provider], 
			provider_options=provider_options
        )
        
        return session
    
    def remove_bg(self, image,):
        logger.debug(f"image.shape: {image.shape}")
        prepared_image = self.prepare(image)
        mask = self.predict(prepared_image)
    
        return mask,
    
    def prepare(self, img_np):
        im_ary = img_np / np.max(img_np)
        tmpImg = np.zeros((im_ary.shape[0], im_ary.shape[1], 3))
        tmpImg[:, :, 0] = (im_ary[:, :, 0] - self.mean[0]) / self.std[0]
        tmpImg[:, :, 1] = (im_ary[:, :, 1] - self.mean[1]) / self.std[1]
        tmpImg[:, :, 2] = (im_ary[:, :, 2] - self.mean[2]) / self.std[2]

        return np.expand_dims(tmpImg.transpose((2, 0, 1)).astype(np.float32), axis=0)
    
    def clip_image_by_mask(self, image_np, mask_np, threshold):
        logger.debug(f"image_np.shape: {image_np.shape}, mask_np.shape: {mask_np.shape}")
        
         # 将image的形状调整为(h, w, 3)
        # image_np = np.transpose(image_np[0], (1, 2, 0))
        image_np = image_np[0]
        
        # 创建一个新的RGBA图像数组，初始化为0
        rgba_image = np.zeros((image_np.shape[0], image_np.shape[1], 4), dtype=np.float32)

        # 将image的RGB通道复制到RGBA图像的RGB通道
        rgba_image[:, :, :3] = image_np

        # 将mask作为Alpha通道
        rgba_image[:, :, 3] = mask_np

        # 根据阈值处理Alpha通道
        rgba_image[:, :, 3] = np.where(rgba_image[:, :, 3] < threshold, 0.0, rgba_image[:, :, 3])

        # 根据Alpha通道的值处理RGB通道
        rgba_image[:, :, :3] = np.where(rgba_image[:, :, 3, np.newaxis] < threshold, 0.0, rgba_image[:, :, :3])

        return rgba_image

    def predict(self, image,):
        inputs={self.input_names[0]: image}

        ort_outs = self.session.run(
            self.output_names,
            inputs
        )

        pred = ort_outs[0][:, 0, :, :]

        ma = np.max(pred)
        mi = np.min(pred)

        pred = (pred - mi) / (ma - mi)
        mask = np.squeeze(pred)
        
        logger.debug(f"mask.shape: {mask.shape},")

        return mask

    def prepare_inputs(self, target_image, ):
        target_image_np = target_image.clone().numpy()
        # target_face_kps = target_kps.clone().numpy()
        # weight = np.array([weight], dtype = np.float64)
        return target_image_np,