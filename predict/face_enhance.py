# PU-4 施工票头（审计关口 CONDITIONAL §7 六条必改点，逐条落实）：
# 1. 命名方案钉死：原类改名 FaceEnhanceCore（除类名与内部 load 自引用外
#    方法体逐字不变）；公开名 FaceEnhance 改为 PredictorBase 薄包装持有
#    核心实例、构造后转发，禁止原地子类化冒充薄包装。
# 2. 转发清单入票：prepare_inputs / m2o_enhance_face / enhance_face /
#    forward（weigth 拼写保真）/ load classmethod / 状态 property 逐项
#    显式转发，禁 __getattr__ 兜底。
# 3. _predict 与基类 get() 边界：predict_mode="direct"；_predict 委托
#    m2o_enhance_face 且假定入参已过 prepare_inputs，不重复转换；节点
#    路径不走基类 get()（列表返回 + 吞异常双理由）。
# 4. 验收分层：结构/mock 级必交付（fake ORT 会话，几何真实运行）；
#    runtime 对拍 max abs diff == 0 显式 BLOCKED（见
#    tests/test_predictor_base_l3_face.py）。
# 5. 保真红线：blend_frame 权重约定、load 单返回形状、modle_path /
#    weigth 拼写逐字保留；既存缺陷 FaceEnhance.paste_back 类级访问已坏
#    （模块级函数非类方法）与 prepare_inputs 死分支登记不修。
# 6. 禁区零触碰：predictor.py / face_nodes.py / model_nodes.py /
#    face_predict.py / __init__.py / utils/** / 其余 predict 文件；不新增
#    registry 条目；super().__init__() 先于核心实例构造。
import onnxruntime
import torch
import numpy as np
import cv2

from ..utils.common_utils import OpsVisionFormat, OpsResize, to_np
from ..utils.logger import logger
from .predictor import PredictorBase

def get_inputs(session):
    inputs = session.get_inputs()
    input_names = []
    for inp in inputs:  
        input_names.append(inp.name)

    input_cfg = inputs[0]
    input_shape = input_cfg.shape
    input_size = tuple(input_shape[2:4][::-1])
    
    return (input_names, input_size,)

def get_outputs(session):
    outputs = session.get_outputs()
    output_names = []
    for out in outputs:  
        output_names.append(out.name)
    return output_names


WARP_TEMPLATES= {
    'arcface_112_v1': np.array(
    [
        [ 0.35473214, 0.45658929 ],
        [ 0.64526786, 0.45658929 ],
        [ 0.50000000, 0.61154464 ],
        [ 0.37913393, 0.77687500 ],
        [ 0.62086607, 0.77687500 ]
    ]),
    'arcface_112_v2': np.array(
    [
        [ 0.34191607, 0.46157411 ],
        [ 0.65653393, 0.45983393 ],
        [ 0.50022500, 0.64050536 ],
        [ 0.37097589, 0.82469196 ],
        [ 0.63151696, 0.82325089 ]
    ]),
    'arcface_128_v2': np.array(
    [
        [ 0.36167656, 0.40387734 ],
        [ 0.63696719, 0.40235469 ],
        [ 0.50019687, 0.56044219 ],
        [ 0.38710391, 0.72160547 ],
        [ 0.61507734, 0.72034453 ]
    ]),
    'ffhq_512': np.array(
    [
        [ 0.37691676, 0.46864664 ],
        [ 0.62285697, 0.46912813 ],
        [ 0.50123859, 0.61331904 ],
        [ 0.39308822, 0.72541100 ],
        [ 0.61150205, 0.72490465 ]
    ])
}

def estimate_matrix_by_face_landmark_5(face_landmark_5, warp_template, crop_size):
    normed_warp_template = warp_template * crop_size
    affine_matrix = cv2.estimateAffinePartial2D(face_landmark_5, normed_warp_template, method = cv2.RANSAC, ransacReprojThreshold = 100)[0]
    return affine_matrix

def warp_face_by_face_landmark_5(temp_vision_frame, face_landmark_5, warp_template, crop_size):
    affine_matrix = estimate_matrix_by_face_landmark_5(face_landmark_5, warp_template, crop_size)
    crop_vision_frame = cv2.warpAffine(temp_vision_frame, affine_matrix, crop_size, borderMode = cv2.BORDER_REPLICATE, flags = cv2.INTER_AREA)
    return crop_vision_frame, affine_matrix

def create_static_box_mask(crop_size, face_mask_blur, face_mask_padding):
    blur_amount = int(crop_size[0] * 0.5 * face_mask_blur)
    blur_area = max(blur_amount // 2, 1)
    box_mask= np.ones(crop_size).astype(np.float32)
    box_mask[:max(blur_area, int(crop_size[1] * face_mask_padding[0] / 100)), :] = 0
    box_mask[-max(blur_area, int(crop_size[1] * face_mask_padding[2] / 100)):, :] = 0
    box_mask[:, :max(blur_area, int(crop_size[0] * face_mask_padding[3] / 100))] = 0
    box_mask[:, -max(blur_area, int(crop_size[0] * face_mask_padding[1] / 100)):] = 0
    if blur_amount > 0:
        box_mask = cv2.GaussianBlur(box_mask, (0, 0), blur_amount * 0.25)
    return box_mask

def prepare_crop_frame(crop_vision_frame):
    # crop_vision_frame = crop_vision_frame[:, :, ::-1]  # BGR to RGB ，模型推理需要 RGB，如果使用 opencv 读取图片，则需要这步
    crop_vision_frame = (crop_vision_frame - 0.5) / 0.5
    crop_vision_frame = np.expand_dims(crop_vision_frame.transpose(2, 0, 1), axis = 0)
    crop_vision_frame = crop_vision_frame.astype(np.float32)
    return crop_vision_frame

def normalize_crop_frame(crop_vision_frame):
    crop_vision_frame = np.clip(crop_vision_frame, -1, 1)
    crop_vision_frame = (crop_vision_frame + 1) / 2
    crop_vision_frame = crop_vision_frame.transpose(1, 2, 0)
    crop_vision_frame = (crop_vision_frame)
    # crop_vision_frame = crop_vision_frame[:, :, ::-1]  # RGB to BGR
    return crop_vision_frame

def paste_back(temp_vision_frame , crop_vision_frame, crop_mask, affine_matrix):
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
    face_enhancer_blend = blend_weight / 100
    temp_vision_frame = cv2.addWeighted(temp_vision_frame, 1 - face_enhancer_blend, paste_vision_frame, face_enhancer_blend, 0)
    return temp_vision_frame

class FaceEnhanceCore:
    def __init__(self, modle_path, provider='CUDAExecutionProvider', device=0):
        self.name = "FaceEnhance"
        self.session = FaceEnhanceCore.load(modle_path, provider, device)
        self.input_names, self.input_size = get_inputs(self.session)
        self.output_names = get_outputs(self.session)

        self.orig_shape = None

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
    
    def enhance_face(self, vision_frame, kps, weight, blend_weight=100):
        crop_vision_frame, affine_matrix = warp_face_by_face_landmark_5(vision_frame, kps,WARP_TEMPLATES["ffhq_512"], self.input_size)
        box_mask = create_static_box_mask(crop_vision_frame.shape[:2][::-1], 0.2, (0, 0, 0, 0))
        crop_masks = [
            box_mask
        ]

        crop_vision_frame = prepare_crop_frame(crop_vision_frame)
        crop_vision_frame = self.forward(crop_vision_frame, weight)
        crop_vision_frame = normalize_crop_frame(crop_vision_frame)
        crop_mask = np.minimum.reduce(crop_masks).clip(0, 1)
        paste_vision_frame = paste_back(vision_frame, crop_vision_frame, crop_mask, affine_matrix)
        vision_frame = blend_frame(vision_frame, paste_vision_frame, blend_weight)

        return vision_frame
        
    def m2o_enhance_face(self, vision_frame, kpss, weight, blend_weight=100):
        
        for kps in kpss:
            vision_frame = self.enhance_face(vision_frame, kps, weight, blend_weight)
        
        return vision_frame

    def forward(self, frame, weigth=1.0):
        inputs={}
        for input in self.input_names:
            if input == 'input':
                inputs[input] = frame
            else:
                inputs[input] = weigth

        return self.session.run(self.output_names, inputs)[0][0]

    def prepare_inputs(self, target_image, target_kps, weight, blend_weight):
        target_face_kps = target_kps.clone().numpy() if isinstance(target_kps, torch.Tensor) else \
            target_kps if isinstance(target_kps, np.ndarray) else \
            np.array(target_kps) if isinstance(target_kps, (list, tuple)) else \
            target_kps.numpy() if isinstance(target_kps, list) else None

        target_image_np = OpsVisionFormat.image(target_image, dst_format="bhwc", dst_dtype=np.float32, copy=True)
        logger.info(f"{self.name} target_image_np shape: {target_image_np.shape}")

        if target_face_kps is None or target_image_np is None:
            logger.warning(f"{self.name} Invalid input target_image type: {type(target_image)} or target_face_kps type:{type(target_face_kps)}")
            return None, None, weight, blend_weight

        weight = np.array([weight], dtype = np.float32)
        logger.info(f"{self.name} prepared target_image_np shape: {target_image_np.shape}, target_face_kps shape: {target_face_kps.shape}, weight: {weight}, blend_weight: {blend_weight}")
        return target_image_np, target_face_kps, weight, blend_weight

    '''
    def prepare_inputs(self, target_image, target_kps, weight, blend_weight):
        target_face_kps = target_kps.clone().numpy()
        target_image_np = target_image.clone().numpy()
        weight = np.array([weight], dtype = np.float64)
        return target_image_np, target_face_kps, weight, blend_weight
    '''

class FaceEnhance(PredictorBase):
    """PU-4 薄包装：持有 FaceEnhanceCore 实例，构造后逐项显式转发。

    节点路径（face_nodes.py:1688-1693）只调 prepare_inputs +
    m2o_enhance_face，返回裸 ndarray，绝不走基类 get()（基类会把结果
    包成列表且吞异常）。_predict 委托 m2o_enhance_face，假定入参已过
    prepare_inputs，不重复转换。原类公开方法面经转发保持可达；状态以
    property 委托核心实例，禁止构造时拷贝快照。
    """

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
    AUX_INPUTS = ("kpss", "weight", "blend_weight")

    def __init__(self, modle_path, provider='CUDAExecutionProvider', device=0):
        super().__init__()
        self._core = FaceEnhanceCore(modle_path, provider, device)

    @classmethod
    def load(cls, model_path, provider='CUDAExecutionProvider', device=0):
        # 保真：FaceEnhanceCore.load 单返回 session，不对称形状不统一
        return FaceEnhanceCore.load(model_path, provider, device)

    def _predict(self, vision_frame, kpss, weight, blend_weight=100):
        return self._core.m2o_enhance_face(vision_frame, kpss, weight, blend_weight)

    def enhance_face(self, vision_frame, kps, weight, blend_weight=100):
        return self._core.enhance_face(vision_frame, kps, weight, blend_weight)

    def m2o_enhance_face(self, vision_frame, kpss, weight, blend_weight=100):
        return self._core.m2o_enhance_face(vision_frame, kpss, weight, blend_weight)

    def forward(self, frame, weigth=1.0):
        return self._core.forward(frame, weigth)

    def prepare_inputs(self, target_image, target_kps, weight, blend_weight):
        return self._core.prepare_inputs(target_image, target_kps, weight, blend_weight)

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

    # orig_shape 不设 property：PredictorBase.__init__ 已以实例属性
    # 置 None（与核心实例初始值一致），只读 property 会拦截该赋值。