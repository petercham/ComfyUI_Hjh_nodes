# PU-4 施工票头（审计关口 CONDITIONAL §7 六条必改点，逐条落实）：
# 1. 命名方案钉死：原类改名 InswapperCore（除类名与内部 load 自引用外
#    方法体逐字不变）；公开名 Inswapper 改为 PredictorBase 薄包装持有
#    核心实例、构造后转发，禁止原地子类化冒充薄包装。
# 2. 转发清单入票：prepare_inputs / m2o_swap_face / swap_face / forward /
#    prepare_crop_frame / normalize_crop_frame / prepare_source_embedding /
#    load classmethod / 状态 property 逐项显式转发，禁 __getattr__ 兜底；
#    m2o_swap_face 转发时首参必须替换为核心实例，不得透传调用方实例
#    （节点 face_nodes.py:1661 把包装实例本身再传一次）。
# 3. _predict 与基类 get() 边界：predict_mode="direct"；_predict 委托
#    m2o_swap_face 且假定入参已过 prepare_inputs，不重复转换；节点路径
#    不走基类 get()（列表返回 + 吞异常双理由）。
# 4. 验收分层：结构/mock 级必交付（fake ORT 会话 + mock onnx.load，
#    几何真实运行）；runtime 对拍 max abs diff == 0 显式 BLOCKED（见
#    tests/test_predictor_base_l3_face.py）。
# 5. 保真红线：blend_frame 权重约定、load 二元组 (session, model) 返回
#    形状不对称、PROCESS_LIMIT=5 限流逐字保留。
# 6. 禁区零触碰：predictor.py / face_nodes.py / model_nodes.py /
#    face_predict.py / __init__.py / utils/** / 其余 predict 文件；不新增
#    registry 条目；super().__init__() 先于核心实例构造。
import onnxruntime
import onnx
import numpy as np
import cv2
import torch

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

def create_static_box_mask(crop_size, face_mask_blur, face_mask_padding):
	blur_amount = int(crop_size[0] * 0.5 * face_mask_blur)
	blur_area = max(blur_amount // 2, 1)
	box_mask = np.ones(crop_size).astype(np.float32)
	box_mask[:max(blur_area, int(crop_size[1] * face_mask_padding / 100)), :] = 0
	box_mask[-max(blur_area, int(crop_size[1] * face_mask_padding / 100)):, :] = 0
	box_mask[:, :max(blur_area, int(crop_size[0] * face_mask_padding / 100))] = 0
	box_mask[:, -max(blur_area, int(crop_size[0] * face_mask_padding / 100)):] = 0
	if blur_amount > 0:
		box_mask = cv2.GaussianBlur(box_mask, (0, 0), blur_amount * 0.25)
	return box_mask

arcface_128_v2_template= np.array(
	[
		[ 0.36167656, 0.40387734 ],
		[ 0.63696719, 0.40235469 ],
		[ 0.50019687, 0.56044219 ],
		[ 0.38710391, 0.72160547 ],
		[ 0.61507734, 0.72034453 ]
	]
)

def estimate_matrix_by_face_landmark_5(face_landmark_5, crop_size):
    normed_warp_template = arcface_128_v2_template * crop_size
    affine_matrix = cv2.estimateAffinePartial2D(face_landmark_5, normed_warp_template, method = cv2.RANSAC, ransacReprojThreshold = 100)[0]
    return affine_matrix

def warp_face_by_face_landmark_5(temp_vision_frame, face_landmark_5, crop_size):
	affine_matrix = estimate_matrix_by_face_landmark_5(face_landmark_5, crop_size)
	crop_vision_frame = cv2.warpAffine(temp_vision_frame, affine_matrix, crop_size, borderMode = cv2.BORDER_REPLICATE, flags = cv2.INTER_AREA)
	return crop_vision_frame, affine_matrix

def implode_pixel_boost(crop_vision_frame, pixel_boost_total, model_size):
	pixel_boost_vision_frame = crop_vision_frame.reshape(model_size[0], pixel_boost_total, model_size[1], pixel_boost_total, 3)
	pixel_boost_vision_frame = pixel_boost_vision_frame.transpose(1, 3, 0, 2, 4).reshape(pixel_boost_total ** 2, model_size[0], model_size[1], 3)
	return pixel_boost_vision_frame

def explode_pixel_boost(temp_vision_frames, pixel_boost_total, model_size, pixel_boost_size):
	crop_vision_frame = np.stack(temp_vision_frames, axis = 0).reshape(pixel_boost_total, pixel_boost_total, model_size[0], model_size[1], 3)
	crop_vision_frame = crop_vision_frame.transpose(2, 0, 3, 1, 4).reshape(pixel_boost_size[0], pixel_boost_size[1], 3)
	return crop_vision_frame

def paste_back(temp_vision_frame, crop_vision_frame, crop_mask, affine_matrix):
	inverse_matrix = cv2.invertAffineTransform(affine_matrix)
	temp_size = temp_vision_frame.shape[:2][::-1]
	inverse_mask = cv2.warpAffine(crop_mask, inverse_matrix, temp_size).clip(0, 1)
	inverse_vision_frame = cv2.warpAffine(crop_vision_frame, inverse_matrix, temp_size, borderMode = cv2.BORDER_REPLICATE)
	paste_vision_frame = temp_vision_frame.copy()
	paste_vision_frame[:, :, 0] = inverse_mask * inverse_vision_frame[:, :, 0] + (1 - inverse_mask) * temp_vision_frame[:, :, 0]
	paste_vision_frame[:, :, 1] = inverse_mask * inverse_vision_frame[:, :, 1] + (1 - inverse_mask) * temp_vision_frame[:, :, 1]
	paste_vision_frame[:, :, 2] = inverse_mask * inverse_vision_frame[:, :, 2] + (1 - inverse_mask) * temp_vision_frame[:, :, 2]
	return paste_vision_frame

def blend_frame(temp_vision_frame, paste_vision_frame, blend_weight=100):
	face_enhancer_blend = 1 - (blend_weight / 100)
	temp_vision_frame = cv2.addWeighted(temp_vision_frame, face_enhancer_blend, paste_vision_frame, 1 - face_enhancer_blend, 0)
	return temp_vision_frame

# import matplotlib.pyplot as plt
class InswapperCore:
    PROCESS_LIMIT = 5
    def __init__(self, model_path,provider='CUDAExecutionProvider', device=0):
        self.name = (f"Inswapper")
        self.session,model = InswapperCore.load(model_path, provider, device)
        p = self.session.get_providers()
        if "CUDAExecutionProvider" in p:
           logger.debug("Inswapper Model is loaded on CUDA.")
        else:
           logger.debug("Inswapper Model is not loaded on CUDA.")

        self.input_std = [ 1.0, 1.0, 1.0 ]
        self.input_mean = [ 0.0, 0.0, 0.0 ]
        
        self.emap = onnx.numpy_helper.to_array(model.graph.initializer[-1])
        
        self.input_names, self.input_size = get_inputs(self.session)
        self.output_names = get_outputs(self.session)

    # pixel_boost_size 128, 256, 512, 1024
    def swap_face(self, target_img, target_kps, source_embedding, pixel_boost_size,blend_weight=70):
        pixel_boost_total = pixel_boost_size[0] // self.input_size[0]
        crop_vision_frame, affine_matrix = warp_face_by_face_landmark_5(target_img, target_kps, pixel_boost_size)
        temp_vision_frames = []
        crop_masks = []

        box_mask = create_static_box_mask(crop_vision_frame.shape[:2][::-1],0.3,0.3)
        crop_masks.append(box_mask)

        source_embedding =self.prepare_source_embedding(source_embedding)

        pixel_boost_vision_frames = implode_pixel_boost(crop_vision_frame, pixel_boost_total, self.input_size)
        for pixel_boost_vision_frame in pixel_boost_vision_frames:
            pixel_boost_vision_frame = self.prepare_crop_frame(pixel_boost_vision_frame)
            pixel_boost_vision_frame = self.forward(source_embedding, pixel_boost_vision_frame)
            pixel_boost_vision_frame = self.normalize_crop_frame(pixel_boost_vision_frame)

            temp_vision_frames.append(pixel_boost_vision_frame)
        crop_vision_frame = explode_pixel_boost(temp_vision_frames, pixel_boost_total, self.input_size, pixel_boost_size)

        crop_mask = np.minimum.reduce(crop_masks).clip(0, 1)
        paste_vision_frame = paste_back(target_img, crop_vision_frame, crop_mask, affine_matrix)

        vision_frame = blend_frame(target_img, paste_vision_frame, blend_weight)

        return vision_frame
    
    def m2o_swap_face(self, inswpper, source_embedding, target_image_np, target_face_kps,  pixel_boost_size=(128,128),blend_weight=70):
        s_len = source_embedding.shape[0]
        t_len = target_face_kps.shape[0]
        # logger.debug(s_len,t_len)
        
        if s_len == 1:
            embedding = source_embedding[0]
            for i in range(min(t_len, self.PROCESS_LIMIT)):
                kps = target_face_kps[i]
                target_image_np = inswpper.swap_face(target_image_np, kps, embedding, pixel_boost_size, blend_weight)
        else:
            for i in range(min(s_len, t_len, self.PROCESS_LIMIT)):
                embedding = source_embedding[i]
                kps = target_face_kps[i]
                target_image_np = inswpper.swap_face(target_image_np, kps, embedding, pixel_boost_size, blend_weight)

        return target_image_np

    def forward(self, source_embedding, crop_vision_frame):
        face_swapper_inputs = {
             self.input_names[0]: crop_vision_frame,
             self.input_names[1]: source_embedding
        }

        output = self.session.run(None, face_swapper_inputs)
        return output[0][0]

    def prepare_inputs(self, source_embedding, target_image, target_face_kps, pixel_boost_size=128,blend_weight=70):
        # if isinstance(target_image, torch.Tensor):
        #      source_embedding = source_embedding.clone()

        source_embedding = np.array(source_embedding)
        source_embedding = np.expand_dims(source_embedding, axis=1)
        target_face_kps = target_face_kps.clone().numpy() if isinstance(target_face_kps, torch.Tensor) else target_face_kps
        target_image_np = target_image.clone().numpy() if isinstance(target_image, torch.Tensor) else target_image
        
        return source_embedding, target_image_np, target_face_kps, (pixel_boost_size,pixel_boost_size),blend_weight
    
    def prepare_crop_frame(self, crop_vision_frame):
        # crop_vision_frame = (crop_vision_frame[:, :, ::-1]*255).astype(np.uint8)

        crop_vision_frame = crop_vision_frame[:, :, ::-1] # / 255.0
        crop_vision_frame = (crop_vision_frame - self.input_mean) / self.input_std
        crop_vision_frame = crop_vision_frame.transpose(2, 0, 1)
        crop_vision_frame = np.expand_dims(crop_vision_frame, axis = 0).astype(np.float32)
        return crop_vision_frame
    
    def normalize_crop_frame(self, crop_vision_frame):
        crop_vision_frame = crop_vision_frame.transpose(1, 2, 0)
        crop_vision_frame = crop_vision_frame.clip(0, 1)
        crop_vision_frame = crop_vision_frame[:, :, ::-1] #* 255
        # crop_vision_frame.astype(np.uint8)

        return crop_vision_frame

    def prepare_source_embedding(self, embedding):
        source_embedding = embedding.reshape((1, -1))
        source_embedding = np.dot(source_embedding, self.emap) / np.linalg.norm(source_embedding)
        
        return source_embedding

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
        return session, onnx.load(model_path)

class Inswapper(PredictorBase):
    """PU-4 薄包装：持有 InswapperCore 实例，构造后逐项显式转发。

    节点路径（face_nodes.py:1657-1661）只调 prepare_inputs +
    m2o_swap_face，返回裸 ndarray，绝不走基类 get()（基类会把结果
    包成列表且吞异常）。m2o_swap_face 首参是被调的 swapper 对象
    （核心内调 inswpper.swap_face），节点传入的是包装实例本身；
    转发时必须以被持的核心实例替换该首参，不得透传调用方实例。
    _predict 委托 m2o_swap_face，假定入参已过 prepare_inputs，不
    重复转换。状态以 property 委托核心实例，禁止构造时拷贝快照。
    """

    PROCESS_LIMIT = 5
    predict_mode = "direct"
    predict_config = {
        "source": {
            "type": "image",
            "format": "bhwc",  # direct 模式不经 _format_source
            "dtype": None,
        },
        "default_parameters": {},
        "result_type": None,
        "result_attributes": None,  # 整图输出非结构型，不建访问器
        "result_keys": None,
    }
    PARAM_MAP = {}
    RESULT_MAP = {}  # 整图直通，不补映射
    AUX_INPUTS = ("source_embedding", "target_face_kps", "pixel_boost_size", "blend_weight")

    def __init__(self, model_path, provider='CUDAExecutionProvider', device=0):
        super().__init__()
        self._core = InswapperCore(model_path, provider, device)

    @classmethod
    def load(cls, model_path, provider='CUDAExecutionProvider', device=0):
        # 保真：InswapperCore.load 返 (session, model) 二元组，
        # 与 FaceEnhance 单返回的不对称形状不统一
        return InswapperCore.load(model_path, provider, device)

    def _predict(self, source_embedding, target_image_np, target_face_kps, pixel_boost_size=(128, 128), blend_weight=70):
        return self._core.m2o_swap_face(
            self._core, source_embedding, target_image_np, target_face_kps,
            pixel_boost_size, blend_weight)

    def swap_face(self, target_img, target_kps, source_embedding, pixel_boost_size, blend_weight=70):
        return self._core.swap_face(target_img, target_kps, source_embedding, pixel_boost_size, blend_weight)

    def m2o_swap_face(self, inswpper, source_embedding, target_image_np, target_face_kps, pixel_boost_size=(128, 128), blend_weight=70):
        # 首参陷阱钉死：忽略调用方传入的实例，以核心实例替换后转发
        return self._core.m2o_swap_face(
            self._core, source_embedding, target_image_np, target_face_kps,
            pixel_boost_size, blend_weight)

    def forward(self, source_embedding, crop_vision_frame):
        return self._core.forward(source_embedding, crop_vision_frame)

    def prepare_inputs(self, source_embedding, target_image, target_face_kps, pixel_boost_size=128, blend_weight=70):
        return self._core.prepare_inputs(source_embedding, target_image, target_face_kps, pixel_boost_size, blend_weight)

    def prepare_crop_frame(self, crop_vision_frame):
        return self._core.prepare_crop_frame(crop_vision_frame)

    def normalize_crop_frame(self, crop_vision_frame):
        return self._core.normalize_crop_frame(crop_vision_frame)

    def prepare_source_embedding(self, embedding):
        return self._core.prepare_source_embedding(embedding)

    @property
    def session(self):
        return self._core.session

    @property
    def input_names(self):
        return self._core.input_names

    @property
    def input_size(self):
        return self._core.input_size

    @property
    def output_names(self):
        return self._core.output_names

    @property
    def emap(self):
        return self._core.emap

    @property
    def input_mean(self):
        return self._core.input_mean

    @property
    def input_std(self):
        return self._core.input_std