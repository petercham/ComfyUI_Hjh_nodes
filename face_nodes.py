import cv2
import torch
import numpy as np
from PIL import Image, ImageOps, ImageSequence, ImageFile, ImageDraw
import json

# import insightface
# logger.debug(f"Insightface ver: {insightface.__version__}")
# from insightface.app import FaceAnalysis

# from .utils.face_process_utils import call_face_crop, color_transfer, Face_Skin
from .utils.image_utils import Plot, tensor_to_pil, tensor_to_np, np_to_tensor, np_to_mask, crop_by_box, paste_into_box
from .utils.common_utils import OpsResize, Sort, format_box, batch_dimension_to_list, box_into_image, box_within_image, box_to_mask, relative_coord, relative_box, box_to_square
from .utils.mask_utils import get_mask_max_inter, get_mask_max_iou, get_box_max_iou
from .operations.box import OpsBox
from .predict.face_shaper import AILGN_FEATURE_TYPE as align_type
from .predict.face_analysis import InsightFace
from .config import *
from .utils.path_utils import get_path
from .mask_nodes import CropBox

import logging

# 设置日志记录器
#logger = logging.getLogger("FaceNodes")
#logger.propagate = False
#logger.setLevel(logging.DEBUG)
'''
NOTSET（0）：这是默认的日志级别，如果未显式设置日志级别，将使用此级别。通常，这意味着继承自父日志器的级别。
DEBUG（10）：详细的信息，通常仅在诊断问题时使用。
INFO（20）：确认一切按预期运行的消息。
WARNING（30）：表明有潜在问题的情况，但软件仍可正常运行。
ERROR（40）：发生错误，软件无法执行某些功能。
CRITICAL（50）：严重的错误，表明软件可能无法继续运行。
'''
#handler = logging.StreamHandler()
#formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
#handler.setFormatter(formatter)
#logger.addHandler(handler)
from .utils.logger import logger

category_global = "HJH-Tools 🎨/Face"


class InsightFaceAnalysis:
    def __init__(self):
        self.name = self.__class__.__name__
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "insightface": ("INSIGHTFACE",),
                "conf": ("FLOAT", {"default": 0.9, "min": 0, "max": 0.99, "step": 0.01}),
                "iou": ("FLOAT", {"default": 0.8, "min": 0, "max": 1, "step": 0.01}),
                "sort_method": (["original", "area", "excat", "conf", "confarea", "confexact"],),
                "valid": ("BOOLEAN", {"default": False}),
                "debug": ("BOOLEAN", {"default": False}),
            },
            "hiden": {"dst_type": "original"},
        }

    RETURN_TYPES = ("IMAGE", "INT", "BOX", "FLOAT", "KEYPOINT", "KEYPOINT", "KEYPOINT", "COORD", "INT", "INT", "ARRAY")
    RETURN_NAMES = ("debug_image", "face_counts", "bboxes", "det_scores", "kps", "landmarks_2d_106", "landmarks_3d_68", "poses", "ages", "genders", "embeds")
    OUTPUT_IS_LIST = (False, True, True, True, True, True, True, True, True, True, True)
    FUNCTION = "predict"
    CATEGORY = category_global

    def predict(self, image, insightface, conf, iou, valid=False, sort_method="original", debug=False, dst_type="original"):
        logger.warning(f"{self.name} start! image.shape: {image.shape}")
        mif = insightface

        logger.info(f"{self.name} predict by {mif.name}, with source(shape): {image.shape}, conf: {conf}, iou: {iou}, valid: {valid}, sort_method: {sort_method}")
        results = mif.get(source=image, conf=conf, iou=iou, valid=valid, sort_method=sort_method)
        logger.info(f"{self.name} type(results): {type(results)}, len(results): {len(results)}, in results items len and type: {[(r.shape if isinstance(r, torch.Tensor) else ((len(r) if r is not None else 'None'), type(r))) for r in results]}")

        # 初始化结果列表
        face_counts, bboxes, det_scores, kps, landmarks_2d_106, landmarks_3d_68, poses, ages, genders, embeds = [], [], [], [], [], [], [], [], [], []

        if not results:
            # 如果没有检测到人脸，直接返回原始图像
            return (image, [0], [], [], [], [], [], [], [], [], [])
        
        # 提取结果（仅排序，不索引和转换数据类型）
        bboxes = mif.get_box(sort_method=sort_method, index=None, dst_type=None)
        logger.info(f"bbox type: {type(bboxes[0])}")
        det_scores = mif.get_conf(sort_method=sort_method, index=None, dst_type=None)
        kps = mif.get_kps(sort_method=sort_method, index=None, dst_type=None)
        landmarks_2d_106 = mif.get_106(sort_method=sort_method, index=None, dst_type=None)
        landmarks_3d_68 = mif.get_68(sort_method=sort_method, index=None, dst_type=None)
        poses = mif.get_pose(sort_method=sort_method, index=None, dst_type=None)
        ages = mif.get_age(sort_method=sort_method, index=None, dst_type=None)
        genders = mif.get_gender(sort_method=sort_method, index=None, dst_type=None)
        embeds = mif.get_embed(sort_method=sort_method, index=None, dst_type=None)

        # 计算每张图像的人脸数量
        logger.warning(f"检测到的人脸结果 type: {type(results)}，元素数量：{len(results)} 元素类型: {type(results[0])}")  # , 元素内容: {results[0].keys()}")
        face_counts = [len(batch_bboxes) for batch_bboxes in bboxes]
        
        # 如果需要调试，绘制调试图像
        if debug:
            debug_image = self._plot(image, bboxes, kps, landmarks_2d_106, landmarks_3d_68)
        else:
            # 不需要调试时，直接使用原始图像
            debug_image = image
        logger.warning(f"image.shape: {image.shape}, type(results): {type(results)}")
        logger.debug(f"face_counts: {face_counts}, type(items) bboes: {type(bboxes[0])}, det_scores: {type(det_scores[0])}, kps: {type(kps[0])}, poses: {type(poses[0])}, ages: {type(ages[0])}, genders: {type(genders[0])}, embeds: {type(embeds[0])}")
        return (debug_image, face_counts, bboxes, det_scores, kps, landmarks_2d_106, landmarks_3d_68, poses, ages, genders, embeds)

    def _plot(self, image, bboxes, kps, landmarks_2d_106, landmarks_3d_68):
        """
        绘制调试图像
        参数:
        - image: 原始图像 (B, H, W, C)
        - bboxes: 边界框列表 (每个元素是 (N,4) 数组)
        - kps: 关键点列表 (每个元素是 (N,5,2) 数组)
        - landmarks_2d_106: 2D 106点列表 (每个元素是 (N,106,2) 数组)
        - landmarks_3d_68: 3D 68点列表 (每个元素是 (N,68,3) 数组)
        返回:
        - 绘制后的调试图像
        """
        plot = Plot()
        debug_images = []
        
        # 遍历每张图像
        for i, img in enumerate(image):
            img_debug = img.unsqueeze(0)  # 添加批量维度
            norm = plot._normalize_image(img_debug)  # 统一规范化图像
            
            # 如果有边界框，绘制边界框
            if i < len(bboxes) and len(bboxes[i]) > 0:
                img_debug = plot.box(img_debug, bboxes[i], (0, 1.0, 0), width=2, norm=norm)
            
            # 定义不同类型的关节点颜色
            colors = [(1.0, 0, 0), (1.0, 1.0, 0), (0, 0, 1.0)]  # 红色, 黄色, 蓝色
            
            # 绘制2D 106点
            if i < len(landmarks_2d_106) and len(landmarks_2d_106[i]) > 0:
                # 展平2D 106点 (N*106, 2)
                lm_2d_106_flat = landmarks_2d_106[i].reshape(-1, 2)
                img_debug = plot.point(img_debug, lm_2d_106_flat, color=colors[1], radius=2, norm=norm)
            
            # 绘制3D 68点 (只取前两维坐标)
            if i < len(landmarks_3d_68) and len(landmarks_3d_68[i]) > 0:
                # 展平3D 68点 (N*68, 3) -> 只取前两维 (N*68, 2)
                lm_3d_68_flat = landmarks_3d_68[i][:, :, :2].reshape(-1, 2)
                img_debug = plot.point(img_debug, lm_3d_68_flat, color=colors[2], radius=2, norm=norm)
            
            # 绘制关键点
            if i < len(kps) and len(kps[i]) > 0:
                # 展平关键点 (N*5, 2)
                kp_flat = kps[i].reshape(-1, 2)
                img_debug = plot.point(img_debug, kp_flat, color=colors[0], radius=2, norm=norm)
            
            debug_images.append(img_debug.squeeze(0))  # 移除批量维度
        
        # 合并所有调试图像
        return torch.stack(debug_images)


from .predict.face_predict import FaceDetection
class FaceDetectorAdv:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "face_detection_adv": ("FACEDETECTION",),
                "image": ("IMAGE",),
                "faces_limit":("INT", {"default": 0, "min": 0, "max": 99, "step": 1}),
                "conf":("FLOAT", {"default": 0.8, "min": 0, "max": 1, "step": 0.05}),
                "nms_thresh":("FLOAT", {"default": 0.5, "min": 0, "max": 1, "step": 0.05}),
                "metric":(["default","max"],),
                "valid":([False,True],),
            },
        }

    RETURN_TYPES = ("BOX", "KEYPOINT", "ARRAY", "ARRAY")
    RETURN_NAMES = ("bboxes", "kpss", "scores", "detections")
    OUTPUT_IS_LIST=(True, True, True, True)
    FUNCTION = "run"

    CATEGORY = category_global

    def run(self, face_detection_adv, image, faces_limit=0, conf=.8, nms_thresh=.5, metric='default', valid=False):
        """ 放进类函数自己处理，业务只需要直接传入 source/image 即可"""
        image_np, format_size = face_detection_adv.session.prepare_inputs(image)  
        detections=[]
        bboxes=[]
        kpss=[]
        scores = []
        for img_np in image_np:
            res = face_detection_adv.predict(img_np,faces_limit=faces_limit, nms_thresh=nms_thresh, conf=conf, metric=metric,valid=valid)
            if not isinstance(res, (list, tuple)):
                res = [res]

            res = FaceDetection.Result.create_by_face_list(res)
            detections.append(torch.tensor(res.detections) if res.detections is not None else None)
            bboxes.append(torch.tensor(res.bboxes) if res.bboxes is not None else None)
            kpss.append(torch.tensor(res.kpss) if res.kpss is not None else None)
            scores.append(torch.tensor(res.scores) if res.scores is not None else None)
        """ 需要整合到类里的部分，到这里结束。 """
        # 示例： result = face_detection_adv.predict(img, **kwargs)
        # detections = result.det
        # bbox_list = result.bbox
        # kps_list = result.kps
        # score_list = result.score
        # 默认支持 batch 维度输入，输出 length = batch 的 list，list 里的每个元素为单一图像的检测结果，都是 (n,m) 结构。而不是让业务自己再来处理组装。
        # 当前代码里，也没有体现对排序的支持。
        # 对于不会用的人，可以可视化输出：visualize = face_detection_adv.helper()
        return bboxes, kpss, scores, detections


class FaceLandmark:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "face_landmark": ("FACELANDMARK",{}),
                "image": ("IMAGE",),
                "bbox":("BOX",{}),
            },
        }

    RETURN_TYPES = ("KEYPOINT","COORD")
    RETURN_NAMES = ("landmarks","poses")
    OUTPUT_IS_LIST=(True, True)

    FUNCTION = "run"

    CATEGORY = category_global

    def run(self, face_landmark, image, bbox, ):
        image_np, bboxes = face_landmark.prepare_inputs(image,bbox)

        landmarks = []
        poses = []
        for img_np in image_np:
            landmark, pose = face_landmark.m2o_predict(img_np, bboxes)
            # landmark = landmark * (h, w, 1)
            landmarks.append(torch.tensor(np.array(landmark)))
            poses.append(torch.tensor(np.array(pose)) if pose is not None else None)

        return landmarks, poses


class FaceRecognition:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "face_recognition": ("FACERECOGNITION",{}),
                "image": ("IMAGE",),
                "kps":("KEYPOINT",{}),
            },
        }

    RETURN_TYPES = ("ARRAY",)
    RETURN_NAMES = ("embeddings",)
    OUTPUT_IS_LIST=(True, )

    FUNCTION = "run"

    CATEGORY = category_global

    def run(self, face_recognition, image, kps, ):
        image_np, kpss = face_recognition.prepare_inputs(image,kps)

        embeddings=[]
        for img_np in image_np:
            embedding = face_recognition.m2o_predict(img_np, kpss)
            embeddings.append(torch.tensor(np.array(embedding)))

        return embeddings, 


from .mask_nodes import FindMaxIouMask, GaussianBlurMask
from .utils.image_utils import apply_mask
from .segment_nodes import SegmentByFastSAM

class FaceSwapper:
    def __init__(self):
        self.name = self.__class__.__name__

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "target_image": ("IMAGE",),
            "source_image":("IMAGE",),
            "detect_model": ("INSIGHTFACE",),
            "segment_model": ("FASTSAM",),
            "swap_model": ("INSWAPPER",),
            "enhance_model": ("FACEENHANCE",),
            "conf": ("FLOAT", {"default": 0.9, "min": 0, "max": 0.99, "step": 0.01},),
            "iou": ("FLOAT", {"default": 0.9, "min": 0, "max": 0.99, "step": 0.01},),
            "pixel_boost": ("INT", {"default": 256, "min": 128, "max": 1024, "step": 128},),
            "blend": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01},),
            "mode": (["auto", "single", "positioner"],),  # 以后增加角色匹配、逐帧匹配模式
            "feature_align": (["None"] + align_type,),
            "seg_mask": ("BOOLEAN", {"default": False,},),
            "enhance_face": ("BOOLEAN", {"default": False,},),
            },}

    RETURN_TYPES = (
                    "IMAGE",
                    # "BOX", "KEYPOINT", "KEYPOINT", "BOX", "COORD", "COORD", "COORD", "KEYPOINT", "MASK", "MASK", "IMAGE", 
                    )
    RETURN_NAMES = (
                    "swapped_face",
                    # "target_boxes","target_5s", "target_68s", "rel_boxes", "pose_diffs", "tgt_poses", "src_poses", "aligned_68s", "matched_masks", "paste_masks", "cropped_images", 
                    )
    OUTPUT_IS_LIST = (
                    False,
                    # True, True, True, True, True, True, True, True, True, True, True, 
                    )

    FUNCTION = "swap_faces"
    CATEGORY = category_global

    def swap_faces(self, target_image, source_image, detect_model,
                   # embed_model, 
                    segment_model, swap_model, enhance_model, conf, iou, pixel_boost, blend=0.8, mode="single", feature_align=None, seg_mask=False, enhance_face=False):
        # 第1步：实例化需要的模型推理类
        # 1.1、人脸检测模型：负责提供人脸 box 和 5点 kps
        detector = InsightFaceAnalysis()
        # detector = FaceDetect()

        # 1.2、人脸分析模型：负责提供 68 点 3D landmarks
        # analyzer = FaceAnalysis()

        # 1.3、人脸嵌入模型：负责提供人脸特征向量 embedding
        # embedder = FaceEmbed()

        # 1.4、人脸分割模型
        segmentor = SegmentByFastSAM()
        # segmentor = VisualSegment()

        # 1.5、人脸替换模型
        swapper = FaceSwap()
        # swapper = FaceSwap()

        # 1.6、人脸增强模型
        enhancer = FaceEnhancer()

        # 第2步：准备基本的全局数据
        tgt_shape = (target_image.shape[1], target_image.shape[2])  # 获取目标图像的高宽，用于后续的图像裁剪
        src_shape = (source_image.shape[1], source_image.shape[2])  # 获取源图像的高宽，用于后续的图像裁剪
        if mode == "positionel" and src_shape != tgt_shape:
            source_image = OpsResize.crop_center(source_image.clone(), tgt_shape[1], tgt_shape[0])
            src_shape = tgt_shape  # 如果是 positional 模式，并且源图像和目标图像的尺寸不一致，则将源图像缩放到目标图像的尺寸

        empty_mask = torch.zeros((1, tgt_shape[0], tgt_shape[1]), dtype=torch.float32)  # 按target_image的尺寸创建一个 (1, h, w) 的全零掩码
        src_img = source_image[0].unsqueeze(0) if source_image.shape[0] > 1 else source_image  # 如果 source_image 的 batch 维度不为 1，则只取第一张图片

        # 第3步，处理源图和目标图的人脸
        # 3.1、源图 source 识别人脸：提取confexact最高的1张的人脸。
        _, _, src_boxes, src_confs, src_5s, src_106s, src_68s, src_poses, _, _, src_embeds = detector.predict(src_img, detect_model, conf, iou, sort_method="confexact")
        logger.info(f"{self.name} Detected. type(src_boxes): {type(src_boxes)}, len(src_boxes): {len(src_boxes)}, in src_boxes items len and type: {[(b.shape if isinstance(b, torch.Tensor) else (len(b)), type(b)) for b in src_boxes]}")
        
        src_box, src_5, src_68, src_pose, src_emd = src_boxes[0], src_5s[0], src_68s[0], src_poses[0], src_embeds[0]
        logger.warning(f"{self.name} Extracted shape. src_box: {src_box.shape}, src_5: {src_5.shape}, src_68: {src_68.shape}, src_pose: {src_pose.shape}, src_emd: {src_emd.shape}")
        src_face_count = src_box.shape[0]
        _, _, tgt_boxes, tgt_confs, tgt_5s, tgt_106s, tgt_68s, tgt_poses, _, _, _ = detector.predict(target_image, detect_model, conf, iou, sort_method="confexact")
        logger.info(f"{self.name} Detected. type(tgt_boxes): {type(tgt_boxes)}, len(tgt_boxes): {len(tgt_boxes)}, in src_boxes items len and type: {[(b.shape if isinstance(b, torch.Tensor) else (len(b)), type(b)) for b in tgt_boxes]}")

        # 3.2、根据不同的 mode 处理目标图 target 识别人脸
        if mode == "single":  # 如果 mode 为 single，则只取第 1 张来源脸
            src_box, src_5, src_68, src_pose = src_box[:1], src_5[:1], src_68[:1], src_pose[:1]  # 取第 1 张人脸的数据
        else:
            src_box, src_68, src_pose = src_box[:5], src_68[:5], src_pose[:5]  # 取最多前 5 张人脸的数据
        logger.info(f"{self.name} with {mode} mode. src_box.shape: {src_box.shape}, src_68.shape: {src_68.shape}, src_pose.shape: {src_pose.shape}")

        # 调试数据列表
        pose_diffs, aligned_68s = [], []
        target_boxes, target_5s, target_68s = [], [], []
        rel_boxes = []
        cropped_images = []
        matched_masks, paste_masks = [], []
        # 生产数据列表
        swapped_faces, enhanced_faces = [], []
        aligned_68s.append(src_68)

        # 3.3、在 target_image 的 batch 长度上循环，每次处理一张目标图的人脸数据，并完成人脸容貌对齐、人脸分割、人脸替换、人脸增强等操作。
        for i, img in enumerate(target_image):
            tgt_img = img.unsqueeze(0)
            # 从检测出的 tgt_boxes 、 tgt_5s 、tgt_68s 、tgt_poses 中取出第 i 张目标图的人脸数据。
            logger.info(f"{self.name} in target_image[{i}]. type(tgt_boxes): {type(tgt_boxes)}, len(tgt_boxes): {len(tgt_boxes)}, in tgt_boxes items len and type: {[(b.shape if isinstance(b, torch.Tensor) else (len(b)), type(b)) for b in tgt_boxes]}")
            tgt_box, tgt_5, tgt_106, tgt_68, tgt_pose = tgt_boxes[i], tgt_5s[i], tgt_106s[i], tgt_68s[i], tgt_poses[i]  # 用不上 tgt_conf 和 tgt_106
            logger.debug(f"{self.name} in target_image[{i}] type(tgt_box): {type(tgt_box)}, tgt_box.shape: {tgt_box.shape}, tgt_box: {tgt_box}")
            tgt_face_count = tgt_box.shape[0]

            # 按不同模式，从第 i 张图的检测结果中提取对应的人脸数据
            if mode == "single":
                tgt_box, tgt_5, tgt_68, tgt_pose = tgt_box[:1], tgt_5[:1], tgt_68[:1], tgt_pose[:1]  # 如果 mode 为 single，则只取第 1 张人脸
                logger.debug(f"{self.name} in target_image[{i}] with {mode} mode. type(tgt_box): {type(tgt_box)}, tgt_box.shape: {tgt_box.shape}, tgt_box: {tgt_box}")
                logger.debug(f"{self.name} in target_image[{i}] with {mode} mode. tgt_5.shape: {tgt_5.shape}, tgt_68.shape: {tgt_68.shape}, tgt_pose.shape: {tgt_pose.shape}")
            elif mode == "positioner":
                iou_boxes = [get_box_max_iou(tgt_box, src_box[b].unsqueeze(0)) for b in range(len(src_box))]  # 如果 mode 为 positioner，则取与来源脸 IoU 最大的目标脸
                # get_box_max_iou 返回的格式为 (max_iou_box, iou_indice, iou_value)
                tgt_box = torch.stack([item[0] for item in iou_boxes], dim=0)  # 通过后续向量化完成筛选，不需要直接堆叠
                iou_indices = torch.tensor([item[1] for item in iou_boxes])
                iou_values = torch.tensor([item[2] for item in iou_boxes])

                # 按 iou_values 对 tgt_boxes 进行向量化筛选
                valid_mask = iou_values > 0.5
                if not valid_mask.any():
                    logger.warning(f"{self.name} in target_image[{i}] mode is {mode}: no valid iou_boxes. , len(tgt_boxes): {len(tgt_boxes)}, iou_indices: {iou_indices}, iou_values: {iou_values}")
                    # break  # 如果没有大于 0.5 的 iou，则跳过当前 target_image 的循环_tgt_img
                    tgt_box = src_box
                    tgt_5 = src_5
                    tgt_68 = src_68
                    tgt_pose = src_pose
                    feature_align = None  # 如果没有大于 0.5 的 iou， feature_align 就没有意义，所以置为 None
                    seg_mask = False
                else:
                    iou_indices = iou_indices[valid_mask]
                    # 按 box 的 iou_indices 提取对应的 5、68 点坐标及姿态
                    tgt_box = tgt_box[iou_indices]
                    tgt_5 = tgt_5[iou_indices]
                    tgt_68 = tgt_68[iou_indices]
                    tgt_pose = tgt_pose[iou_indices]
                    logger.debug(f"{self.name} in target_image[{i}] mode is {mode}: type(tgt_box): {type(tgt_box)}, len(tgt_box): {len(tgt_box)}, in tgt_box: {tgt_box}, iou_values: {iou_values}")
                    logger.debug(f"{self.name} in target_image[{i}] mode is {mode}: tgt_5.shape: {tgt_5.shape}, tgt_68.shape: {tgt_68.shape}, tgt_pose.shape: {tgt_pose.shape}")
            elif mode == "auto":
                e = min(5, src_face_count, tgt_face_count)
                tgt_box, tgt_5, tgt_68, tgt_pose = tgt_box[:e], tgt_5[:e], tgt_68[:e], tgt_pose[:e]  # 如果 mode 为 auto，则取前 5 张人脸或源图目标图人脸数中的最小数量，用不上 tgt_106
                logger.debug(f"{self.name} in target_image[{i}] mode is {mode}: extract face count: {e}, tgt_face_count: {tgt_face_count}, src_face_count: {src_face_count}")

            target_boxes.append(tgt_box)
            target_5s.append(tgt_5)
            target_68s.append(tgt_68)
            pose_diffs.append(tgt_pose - src_pose)
            
            # 4、容貌对齐。
            aligned_img = None
            if feature_align is not None and feature_align != "None":
                # 必须使用 k68 对齐方式。因为只有 k68 才能适配 3D 姿态
                aligned_img, _, _, aligned_68 = AlignFeature().run(tgt_img, tgt_box, tgt_68, src_68, method=feature_align, target_pose=tgt_pose, source_pose=src_pose)
                aligned_68s.append(aligned_68)
            else:
                aligned_img = tgt_img
                aligned_68s.append(src_68)

            # 5、分割人脸掩码
            paste_mask = None
            if seg_mask:
                cropped_img, crop_box = CropBox().get(aligned_img, tgt_box, 1.8)  # 裁剪对齐后的图像中的人脸，注意是 n 个宽高不同的正方形人脸图
                cropped_images.append(cropped_img)
                cropped_width = cropped_img.shape[2]

                # 分割剪后的图像中的人脸，并计算人脸的 mask
                face_masks, _, _, _, _ = segmentor.predict(
                    cropped_img, 
                    segment_model, 
                    conf=0.9, 
                    iou=0.8, 
                    valid=False, 
                    text=None, 
                    box=None, 
                    use_image_center=True,  # 关键修改：使用新功能
                    sort_method="original"
                )
                logger.debug(f"{self.name} in target_image[{i}]: type(face_masks): {type(face_masks)}, len(face_masks): {len(face_masks)}, in face_masks items len and type: {[(b.shape if isinstance(b, torch.Tensor) else (len(b), type(b))) for b in face_masks]}")

                if face_masks is not None and len(face_masks) >= 0:
                    # 计算裁剪后的图像中的人脸的边界框，并计算边界框的相对位置
                    r_boxes = []
                    for ob, cb, img in zip(tgt_box, crop_box, cropped_img):
                        # 处理 kps 列表
                        box_width = cb[2] - cb[0]
                        crop_scale = cropped_width / box_width
                        logger.debug(f"{self.name} crop_scale: {cropped_width} / {box_width} = {crop_scale}, type: {type(crop_scale)}")
                        cb = cb.unsqueeze(0)  # 添加 n 维度
                        logger.debug(f"{self.name} target_box(ob): {ob}, reference_box(cb): {cb}, shape: {cb.shape}")
                        # 处理 box 列表
                        rb = OpsBox.map_to_box(ob, cb)  # 计算相对位置
                        rb = OpsBox.scale_by_coord(rb, crop_scale)  # 缩放相对框
                        r_boxes.append(rb)  # 用于匹配人脸掩码
                    # 以下两句代码是用于调试的，可以删除
                    if all([isinstance(rb, torch.Tensor) for rb in r_boxes]):
                        r_box = torch.cat(r_boxes, dim=0)
                    elif all([isinstance(rb, np.ndarray) for rb in r_boxes]):
                        r_box = np.concatenate(r_boxes, axis=0)
                    else:
                        raise TypeError("r_boxes 仅支持 torch.Tensor 或 np.ndarray")
                    rel_boxes.append(r_box)  # 记录 target_image 每个 n 维度的相对 box 列表

                    # 查找与 rel_boxes 的每个 n 维度最匹配的 mask
                    m_masks = []
                    for sm, rb in zip(face_masks, r_boxes):  # face_masks 和 r_boxes 都是长度为 n 的列表
                        # sm = sm[0] if isinstance(sm, (list, tuple)) else sm
                        logger.debug(f"{self.name} sm.shape: {sm.shape}, rb.shape: {rb.shape}, rb: {rb}")
                        matched_mask, = FindMaxIouMask().get(sm, reference_box=rb)
                        m_masks.append(matched_mask)
                    m_mask = torch.cat(m_masks, dim=0)
                    logger.debug(f"{self.name} in target_image[{i}] type(m_mask): {type(m_mask)}, m_mask.shape: {m_mask.shape}")
                    
                    matched_masks.append(m_mask)

                    # 对 matched_mask 进行高斯模糊处理
                    b_mask, = GaussianBlurMask().get(m_mask, kernel_size=32, sigma=10)
                    # 按照 crop_box 的大小和位置，将模糊后的 b_mask 贴到 empty_mask 上
                    paste_mask = paste_into_box(empty_mask, b_mask, crop_box)
                    logger.debug(f"{self.name} in target_image[{i}] type(paste_mask): {type(paste_mask)}, paste_mask.shape: {paste_mask.shape}")
                    paste_masks.append(paste_mask)
            else:  # 向调试数据列表加入空图像数据或 None
                cropped_images.append(empty_mask)
                rel_boxes.append(None)
                matched_masks.append(empty_mask)
                paste_masks.append(empty_mask)

            # 6、换脸
            if aligned_img is not None:
                tgt_img = aligned_img
            swapped_face, = swapper.run(swap_model, tgt_img, tgt_5, src_emd, pixel_boost_size=pixel_boost, blend_weight=blend)
            if paste_mask is not None:
                paste_mask = paste_mask.unsqueeze(-1).expand_as(tgt_img)
                swapped_face = tgt_img * (1 - paste_mask) + swapped_face * paste_mask
            # swapped_faces.append(swapped_face)

            # 7、人脸增强
            if enhance_face:
                logger.debug(f"{self.name} in target_image[{i}] swapped_face.shape: {swapped_face.shape}, tgt_5.shape: {tgt_5.shape}")
                enhanced_face, = FaceEnhancer().run(enhance_model, swapped_face, tgt_5, weight=0.65, blend_weight=blend)
                logger.debug(f"{self.name} in target_image[{i}] enhanced_face.shape: {enhanced_face.shape}")
            else:
                enhanced_face = swapped_face
                logger.debug(f"{self.name} in target_image[{i}] enhanced_face used swapped_face: {enhanced_face.shape}")
            swapped_faces.append(enhanced_face)

        # 8、连接换脸图
        swapped_face = torch.cat(swapped_faces, dim=0)

        return (
                swapped_face,
                # target_boxes, target_5s, target_68s, rel_boxes, pose_diffs, tgt_poses, src_poses, aligned_68s, matched_masks, paste_masks, cropped_images,
                )


from .predict.face_predict import FaceDetection
class FaceSwapperV2:
    def __init__(self):
        self.name = self.__class__.__name__

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "target_image": ("IMAGE",),
            "source_image":("IMAGE",),
            # "detect_model": ("INSIGHTFACE",),
            "face_detection_model":("FACEDETECTION",{}),
            "face_landmark_3d_model":("FACELANDMARK",{}),
            "face_recognition_model":("FACERECOGNITION",{}),
            
            
            # 需要在模型类中添加可选模型能力，避免指定非商用模型导致法律风险
            # "detect_model": ("FACEDETECT",),
            # "analysis_model": ("FACEANALYSIS",),
            # "embed_model": ("FACEEMBED",),
            # "segment_model": ("SEGMENT",),
            # "swap_model": ("FACESWAP",),
            "segment_model": ("FASTSAM",),
            "swap_model": ("INSWAPPER",),
            "conf": ("FLOAT", {"default": 0.9, "min": 0, "max": 0.99, "step": 0.01}),
            "iou": ("FLOAT", {"default": 0.9, "min": 0, "max": 0.99, "step": 0.01}),
            "mode": (["auto", "single", "positioner"],),  # 以后增加角色匹配、逐帧匹配模式
            "feature_align": (["None"] + align_type,),
            "seg_mask": ("BOOLEAN", {"default": False,}),
            "enhance_face": ("BOOLEAN", {"default": False,}),
            },
            "optional":{
                "face_enhance_model":("FACEENHANCE",{}),
            }}

    RETURN_TYPES = (
                    "BOX", "KEYPOINT", "KEYPOINT", "BOX", "MASK", "MASK", "IMAGE", 
                    "IMAGE", "IMAGE")
    RETURN_NAMES = (
                    "target_boxes", "target_5s", "target_68s", "rel_boxes", "matched_masks", "paste_masks", "cropped_images", 
                    "swapped_faces", "enhanced_faces",)
    OUTPUT_IS_LIST = (
                    True, True, True, True, True, True, True, 
                    True, True,)

    FUNCTION = "swap_faces"
    CATEGORY = category_global

    def swap_faces(self, target_image, source_image, face_detection_model, face_landmark_3d_model, face_recognition_model, 
                    segment_model, swap_model, conf, iou, mode="single", feature_align=None, seg_mask=False, face_enhance_model=None, enhance_face=False):
        # 第1步：实例化需要的模型推理类
        # 1.1、人脸检测模型：负责提供人脸 box 和 5点 kps
        face_detect = FaceDetectorAdv()
        # 1.2、人脸分析模型：负责提供 68 点 3D landmarks
        face_landmark_3d = FaceLandmark()

        # 1.3、人脸嵌入模型：负责提供人脸特征向量 embedding
        face_recognition = FaceRecognition()

        # 1.4、人脸分割模型
        segmentor = SegmentByFastSAM()
        # segmentor = VisualSegment()

        # 1.5、人脸替换模型
        swapper = FaceSwap()
        # swapper = FaceSwap()

        # 1.6、人脸增强模型
        if enhance_face and face_enhance_model is not None:
            enhancer = FaceEnhancer()

        # 第2步：准备基本的全局数据
        tgt_shape = (target_image.shape[1], target_image.shape[2])  # 获取目标图像的高宽，用于后续的图像裁剪
        src_shape = (source_image.shape[1], source_image.shape[2])  # 获取源图像的高宽，用于后续的图像裁剪
        empty_mask = torch.zeros((1, tgt_shape[0], tgt_shape[1]), dtype=torch.float32)  # 按target_image的尺寸创建一个 (1, h, w) 的全零掩码
        src_img = source_image[0].unsqueeze(0) if source_image.shape[0] > 1 else source_image  # 如果 source_image 的 batch 维度不为 1，则只取第一张图片

        # 第3步，处理源图和目标图的人脸
        # 3.1、源图 source 识别人脸：提取confexact最高的1张的人脸。

        # 通过查询的结果为数组,续要从i:0 开始使用.
        src_boxes, src_5s, _, _ = face_detect.run(face_detection_model,src_img, faces_limit=5, nms_thresh=iou, conf=conf,)
        src_68s, src_poses = face_landmark_3d.run(face_landmark_3d_model, src_img, src_boxes[0])
        src_embeds, = face_recognition.run(face_recognition_model, src_img, src_5s[0])

        src_box, src_68, src_pose, src_emd = src_boxes[0], src_68s[0], src_poses[0], src_embeds[0]
        
        # 3.2、根据不同的 mode 处理目标图 target 识别人脸
        if mode == "single":  # 如果 mode 为 single，则只取第 1 张来源脸
            src_box, src_68, src_pose = src_box[:1], src_68[:1], src_pose[:1]  # 取第 1 张人脸的数据
            tgt_boxes, tgt_5s, _, _ = face_detect.run(face_detection_model, target_image,  faces_limit=1, nms_thresh=iou, conf=conf,)
        elif mode == "positioner":  # 如果 mode 为 positioner，则只取最多前 5 张来源脸
            # 校验 tgt_shape 和 src_shape 是否一致，不一致就抛出异常
            assert tgt_shape == src_shape, f"tgt_shape: {tgt_shape}, src_shape: {src_shape} must be equal!"  # 位置匹配要求目标图和源图宽高一致
            tgt_boxes, tgt_5s, _, _ = face_detect.run(face_detection_model, target_image, faces_limit=5, nms_thresh=iou, conf=conf,)
        elif mode == "auto":  # 如果 mode 为 auto，则取最多前 5 张来源脸
            tgt_boxes, tgt_5s, _, _ = face_detect.run(face_detection_model, target_image, faces_limit=5, nms_thresh=iou, conf=conf,)

        # 逐图收集 target landmark：每图以 batch=1 切片配各自 tgt_boxes[idx]，
        # 避免整批 target_image 配首图框集导致后续图 landmark 错位。
        tgt_68s, tgt_poses = [], []
        for idx, img_slice in enumerate(target_image):
            per_img_68s, per_img_poses = face_landmark_3d.run(
                face_landmark_3d_model, img_slice.unsqueeze(0), tgt_boxes[idx])
            tgt_68s.append(per_img_68s[0])
            tgt_poses.append(per_img_poses[0])
        
        logger.info(f"{self.name} {mode} mode, src_box: {src_box}, src_68.shape: {src_68.shape}, src_pose: {src_pose}")

        # 调试数据列表
        target_boxes, target_5s, target_68s = [], [], []
        rel_boxes = []
        cropped_images = []
        matched_masks, paste_masks = [], []
        # 生产数据列表
        swapped_faces, enhanced_faces = [], []

        # 3.3、在 target_image 的 batch 长度上循环，每次处理一张目标图的人脸数据，并完成人脸容貌对齐、人脸分割、人脸替换、人脸增强等操作。
        for i, img in enumerate(target_image):
            tgt_img = img.unsqueeze(0)
            logger.info(f"{self.name} in target_image [{i}]: type(tgt_boxes): {type(tgt_boxes)}, len(tgt_boxes): {len(tgt_boxes)}, in tgt_boxes items len and type: {[(b.shape if isinstance(b, torch.Tensor) else (len(b)), type(b)) for b in tgt_boxes]}")
            tgt_box, tgt_5, tgt_68, tgt_pose = tgt_boxes[i], tgt_5s[i], tgt_68s[i], tgt_poses[i]  # 用不上 tgt_conf 和 tgt_106
            logger.debug(f"{self.name} before into for type(tgt_box): {type(tgt_box)}, len(tgt_box): {len(tgt_box)}, tgt_box: {tgt_box}")

            # 按不同模式提取目标脸数据
            if mode == "single":
                tgt_box, tgt_5, tgt_68, tgt_pose = tgt_box[:1], tgt_5[:1], tgt_68[:1], tgt_pose[:1]  # 如果 mode 为 single，则只取第 1 张人脸
                logger.debug(f"{self.name} in target_image[{i}] mode is {mode}: type(tgt_box): {type(tgt_box)}, len(tgt_box): {len(tgt_box)}, tgt_box: {tgt_box}")
                logger.debug(f"{self.name} in target_image[{i}] mode is {mode}: tgt_5.shape: {tgt_5.shape}, tgt_68.shape: {tgt_68.shape}, tgt_pose.shape: {tgt_pose.shape}")
            elif mode == "positioner":
                iou_boxes = [get_box_max_iou(tgt_box, src_box[b].unsqueeze(0)) for b in range(len(src_box))]  # 如果 mode 为 positioner，则取与来源脸 IoU 最大的目标脸
                # get_box_max_iou 返回的格式为 (max_iou_box, iou_indice, iou_value)
                iou_matched_boxes = torch.stack([item[0] for item in iou_boxes], dim=0)
                iou_indices = torch.tensor([item[1] for item in iou_boxes])
                iou_values = torch.tensor([item[2] for item in iou_boxes])

                # 按 iou_values 对 tgt_boxes 进行向量化筛选
                valid_mask = iou_values > 0.5
                if not valid_mask.any():
                    logger.warning(f"{self.name} in target_image[{i}] mode is {mode}: no valid iou_boxes. iou_matched_boxes.shape: {iou_matched_boxes.shape}, iou_indices: {iou_indices}, iou_values: {iou_values}")
                    break  # 如果没有大于 0.5 的 iou，则跳过当前 target_image 的循环_tgt_img
                else:
                    tgt_box = iou_matched_boxes[valid_mask]
                    iou_indices = iou_indices[valid_mask]
                    tgt_box = iou_matched_boxes
                    # 按 box 的 iou_indices 提取对应的 5、68 点坐标及姿态
                    tgt_5 = tgt_5[iou_indices]
                    tgt_68 = tgt_68[iou_indices]
                    tgt_pose = tgt_pose[iou_indices]
                    logger.debug(f"{self.name} in target_image[{i}] mode is {mode}: type(tgt_box): {type(tgt_box)}, len(tgt_box): {len(tgt_box)}, in tgt_box: {tgt_box}, iou_values: {iou_values}")
                    logger.debug(f"{self.name} in target_image[{i}] mode is {mode}: tgt_5.shape: {tgt_5.shape}, tgt_68.shape: {tgt_68.shape}, tgt_pose.shape: {tgt_pose.shape}")
            elif mode == "auto":
                tgt_box, tgt_5, tgt_68, tgt_pose = tgt_box[:5], tgt_5[:5], tgt_68[:5], tgt_pose[:5]  # 如果 mode 为 auto，则取前 5 张人脸，用不上 tgt_106

            target_boxes.append(tgt_box)
            target_5s.append(tgt_5)
            target_68s.append(tgt_68)
            
            # 4、容貌对齐。
            aligned_img = None
            if feature_align is not None and feature_align != "None":
                # 必须使用 k68 对齐方式。因为只有 k68 才能适配 3D 姿态
                aligned_img, _, _, _ = AlignFeature().run(tgt_img, tgt_box, tgt_68, src_68, method=feature_align, target_pose=tgt_pose, source_pose=src_pose)
            else:
                aligned_img = tgt_img

            # 5、分割人脸掩码
            paste_mask = None
            if seg_mask:
                cropped_img, crop_box = CropBox().get(aligned_img, tgt_box, 1.8)  # 裁剪对齐后的图像中的人脸，注意是 n 个宽高不同的正方形人脸图
                cropped_images.append(cropped_img)
                cropped_width = cropped_img.shape[2]
                crop_center = torch.tensor([cropped_width / 2, cropped_width / 2])  # (2,) 形状的图像中心点坐标，torch.int32

                # 分割剪后的图像中的人脸，并计算人脸的 mask
                face_masks, _, _, _, _ = segmentor.predict(cropped_img, segment_model, conf=0.9, iou=0.8, valid=False, text=None, box=None, point=crop_center, sort_method="original")
                logger.debug(f"{self.name} in target_image[{i}]: type(face_masks): {type(face_masks)}, len(face_masks): {len(face_masks)}, in face_masks items len and type: {[(b.shape if isinstance(b, torch.Tensor) else (len(b), type(b))) for b in face_masks]}")

                # 计算裁剪后的图像中的人脸的边界框，并计算边界框的相对位置
                r_boxes = []
                for ob, cb, img in zip(tgt_box, crop_box, cropped_img):
                    # 处理 kps 列表
                    box_width = cb[2] - cb[0]
                    crop_scale = cropped_width / box_width
                    # logger.debug(f"{self.name} crop_scale: {cropped_width} / {box_width} = {crop_scale}, type: {type(crop_scale)}")
                    cb = cb.unsqueeze(0)  # 添加 n 维度
                    # logger.debug(f"{self.name} target_box(ob): {ob}, reference_box(cb): {cb}, shape: {cb.shape}")
                    # 处理 box 列表
                    rb = relative_box(ob, cb, crop_scale)  # 计算相对位置
                    r_boxes.append(rb)  # 用于匹配人脸掩码
                # 以下两句代码是用于调试的，可以删除
                r_box = torch.cat(r_boxes, dim=0)
                rel_boxes.append(r_box)  # 记录 target_image 每个 n 维度的相对 box 列表

                # 查找与 rel_boxes 的每个 n 维度最匹配的 mask
                m_masks = []
                for sm, rb in zip(face_masks, r_boxes):  # face_masks 和 r_boxes 都是长度为 n 的列表
                    # logger.debug(f"{self.name} sm.shape: {sm.shape}, rb.shape: {rb.shape}, rb: {rb}")
                    matched_mask, = FindMaxIouMask().get(sm, reference_box=rb)
                    m_masks.append(matched_mask)
                m_mask = torch.cat(m_masks, dim=0)
                logger.debug(f"{self.name} in target_image[{i}] type(m_mask): {type(m_mask)}, m_mask.shape: {m_mask.shape}")
                
                matched_masks.append(m_mask)

                # 对 matched_mask 进行高斯模糊处理
                b_mask, = GaussianBlurMask().get(m_mask, kernel_size=32, sigma=10)
                # 按照 crop_box 的大小和位置，将模糊后的 b_mask 贴到 empty_mask 上
                paste_mask = paste_into_box(empty_mask, b_mask, crop_box)
                logger.debug(f"{self.name} in target_image[{i}] type(paste_mask): {type(paste_mask)}, paste_mask.shape: {paste_mask.shape}")
                paste_masks.append(paste_mask)
            else:  # 向调试数据列表加入空图像数据或 None
                cropped_images.append(empty_mask)
                rel_boxes.append(None)
                matched_masks.append(empty_mask)
                paste_masks.append(empty_mask)

            # 6、换脸
            if aligned_img is not None:
                tgt_img = aligned_img
            
            swapped_face, = swapper.run(swap_model, tgt_img, tgt_5, src_emd, pixel_boost_size=128)
            if paste_mask is not None:
                paste_mask = paste_mask.unsqueeze(-1).expand_as(tgt_img)
                swapped_face = tgt_img * (1 - paste_mask) + swapped_face * paste_mask
            swapped_faces.append(swapped_face)

            # 7、人脸增强
            if enhance_face and face_enhance_model is not None:
                res = face_detect.run(face_detection_model, swapped_face, faces_limit=5, nms_thresh=iou, conf=conf,)
                swpd_5s = res[1][0]
                enhanced_face, = enhancer.run(face_enhance_model, swapped_face, swpd_5s,.90, 90)
                enhanced_faces.append(enhanced_face)
            else:
                enhanced_faces.append(swapped_face)
        return (
                target_boxes, target_5s, target_68s, rel_boxes, matched_masks, paste_masks, cropped_images,
                swapped_faces, enhanced_faces,)


#对齐人脸角度
class AlignFaceLandmark:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "target_landmark": ("KEYPOINT",),  # 人脸关键点, (n, 68, 3) 、 (n, 5, 2) 或 (n, 106, 2) 等形状的 torch.Tensor，其中 n 是人脸数
                "target_pose": ("COORD",), # 目标人脸角度，(n, 3) 或 (n, 2) 形状的 torch.Tensor，3 为 (yaw, pitch, roll)，2 为 (yaw, pitch)
                "source_landmark": ("KEYPOINT",),  # 人脸关键点, (n, 68, 3) 、 (n, 5, 2) 或 (n, 106, 2) 等形状的 torch.Tensor，其中 n 是人脸数
                "source_pose": ("COORD",),  # 源图人脸角度，(n, 3) 或 (n, 2) 形状的 torch.Tensor，3 为 (yaw, pitch, roll)，2 为 (yaw, pitch)
            },
        }

    RETURN_TYPES = ("KEYPOINT","KEYPOINT","KEYPOINT", "COORD")
    RETURN_NAMES = ("scaled_face","translated_face","aligned_face", "pose_diffs")
    FUNCTION = "run"
    CATEGORY = category_global

    def run(self, target_landmark, source_landmark, target_pose, source_pose):
        from .predict.face_align import align_landmark

        pose_diffs = target_pose - source_pose

        scaled_landmarks = []
        translated_landmarks = []
        aligned_landmarks = []
        for tl, sl, tp, sp in zip(target_landmark, source_landmark, target_pose, source_pose):
            scaled, translated, aligned = align_landmark(tl, sl, tp, sp)
            scaled_landmarks.append(scaled)
            translated_landmarks.append(translated)
            aligned_landmarks.append(aligned)

        scaled_landmark = torch.stack(scaled_landmarks, dim=0)
        translated_landmark = torch.stack(translated_landmarks, dim=0)
        aligned_landmark = torch.stack(aligned_landmarks, dim=0)
        logger.debug(f"{self.__class__.__name__} aligned_landmark shape: {aligned_landmark.shape}")

        return (scaled_landmark, translated_landmark, aligned_landmark, pose_diffs)  # 返回 (n, 68, 3) 、 (n, 5, 2) 或 (n, 106, 2) 等形状的 torch.Tensor 关键点


#对齐脸型
class AlignFeature:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "target_image": ("IMAGE",),  # 目标图像。(b,h,w,c) 形状的 torch.Tensor
                "target_box": ("BOX",),  # 目标人脸框。(b,4) 形状的 torch.Tensor
                "target_landmark": ("KEYPOINT",),  # 目标关键点。(n,68,3) 、(n,5,2) 或 (n,106,2) 等形状的 torch.Tensor
                "source_landmark": ("KEYPOINT",),  # 来源关键点。(n,68,3) 、(n,5,2) 或 (n,106,2) 等形状的 torch.Tensor
                "method": (align_type, {}),
            },
            "optional": {
                "target_pose": ("COORD",),  # 目标姿态。(n,3) 形状的 torch.Tensor
                "source_pose": ("COORD",),  # 来源姿态。(n,3) 形状的 torch.Tensor
            }
        }

    RETURN_TYPES = ("IMAGE", "KEYPOINT", "KEYPOINT", "KEYPOINT", )
    RETURN_NAMES = ("aligned_image", "scaled_landmark", "translated_landmark", "aligned_landmark", )
    FUNCTION = "run"
    CATEGORY = category_global

    def run(self, target_image, target_box, target_landmark, source_landmark, method="width_all", target_pose=None, source_pose=None):
        from .predict.face_shaper import align_feature, match_shape  # 导入对齐容貌的方法
        from .predict.face_align import align_landmark  # 导入对齐关键点的方法
        logger.debug(f"{self.__class__.__name__} target_image.shape: {target_image.shape}, target_box.shape: {target_box.shape}, target_landmark.shape: {target_landmark.shape}, source_landmark: {source_landmark.shape}, method: {method}")
        if target_pose is not None:
            logger.debug(f"{self.__class__.__name__} target_pose.shape: {target_pose.shape}")
        if source_pose is not None:
            logger.debug(f"{self.__class__.__name__} source_pose.shape: {source_pose.shape}")

        # 如果提供了姿态信息，则先对齐关键点，否则认为关键点已经对齐
        if target_pose is not None and source_pose is not None:
            scaled_landmarks = []
            translated_landmarks = []
            aligned_landmarks = []
            for tl, sl, tp, sp in zip(target_landmark, source_landmark, target_pose, source_pose):
                scaled, translated, aligned = align_landmark(tl, sl, tp, sp)
                scaled_landmarks.append(scaled)
                translated_landmarks.append(translated)
                aligned_landmarks.append(aligned)

        if isinstance(scaled_landmarks[0], np.ndarray):
            scaled_landmark = np.stack(scaled_landmarks, axis=0)
        elif isinstance(scaled_landmarks[0], torch.Tensor):
            scaled_landmark = torch.stack(scaled_landmarks, dim=0)
        else:
            raise TypeError("scaled_landmarks 仅支持 np.ndarray 或 torch.Tensor")
        if isinstance(translated_landmarks[0], np.ndarray):
            translated_landmark = np.stack(translated_landmarks, axis=0)
        elif isinstance(translated_landmarks[0], torch.Tensor):
            translated_landmark = torch.stack(translated_landmarks, dim=0)
        else:
            raise TypeError("translated_landmarks 仅支持 np.ndarray 或 torch.Tensor")
        if isinstance(aligned_landmarks[0], np.ndarray):
            source_landmark = np.stack(aligned_landmarks, axis=0)
        elif isinstance(aligned_landmarks[0], torch.Tensor):
            source_landmark = torch.stack(aligned_landmarks, dim=0)
        else:
            raise TypeError("aligned_landmarks 仅支持 np.ndarray 或 torch.Tensor")

        logger.warning(f"{self.__class__.__name__} with source_landmark shape: {source_landmark.shape} and align_type: {method}")

        aligned_list = []
        # align_feature 支持对每个 batch 维度的目标图像上的 n 张人脸进行分别划定切片区域后再对齐，支持 torch 输入，并可以直接返回切片贴回原位后的图像。
        for tgt_img in target_image:
            aligned = align_feature(tgt_img.unsqueeze(0), target_box, target_landmark, source_landmark, align_type=method)  # 对齐容貌
            aligned_list.append(aligned)
        """
        # 使用 match_shape 方法对齐，单图多人脸无法支持。
        for tgt_img, tgt, src in zip(target_image, target_landmark, source_landmark):
            tgt_np = tensor_to_np(tgt_img.unsqueeze(0))  # 将目标图像转换为 hwc 形状的 numpy 数组
            img = match_shape(tgt_np, tgt.numpy(), src.numpy(), method)
            aligned_list.append(np_to_tensor(img))
        """
        aligned_image = torch.cat(aligned_list)  # 将 numpy 数组转换为 torch.Tensor，并堆叠到一起
        return (aligned_image,
                scaled_landmark, translated_landmark, source_landmark,
                )


from .predict.face_enhance import FaceEnhance
class PasteBackCroppedFace:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "cropped_box":("BOX",),
            "cropped_image":("IMAGE",),
            "feather":("FLOAT", {"default": 0.2, "min": 0, "max": 1, "step": 0.05}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "paste_back"
    CATEGORY = category_global

    def paste_back(self,image, cropped_box, cropped_image, feather):
        # image_np = tensor_to_np(image)
        # cropped_image_np = tensor_to_np(cropped_image)

        image = FaceEnhance.paste_back(image, cropped_box, cropped_image, feather)

        return (image,)


class CropMaxFace:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "face_box": ("BOX", ),
            "must_full_face": ("BOOLEAN", {"default": False}),
            "maskface_ratio": ("FLOAT", {"default": 1.5, "min": 0, "max": 10, "step": 0.01}),
            "cropface_ratio": ("FLOAT", {"default": 2, "min": 0, "max": 10, "step": 0.01}),
            }}

    RETURN_TYPES = ("IMAGE", "MASK", "BOX", "MASK", "BOX")
    RETURN_NAMES = ("cropped_image", "cropped_face_mask", "cropped_box", "raw_face_mask", "raw_face_box")
    FUNCTION = "crop_face"
    CATEGORY = category_global

    def crop_face(self, image, face_box, must_full_face, maskface_ratio, cropface_ratio):
        logger.info("CropMaxFace processing started")
        logger.debug(f"Input image.shape: {image.shape}, face_box: {face_box}")

        batch_size, height, width, _ = image.shape
        w_tensor = torch.tensor(width, dtype=torch.int32, device=image.device)
        h_tensor = torch.tensor(height, dtype=torch.int32, device=image.device)
        default_box = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=image.device)

        # 确保 face_box 的 shape 是 (batch_size, n, 4)
        assert face_box.shape[0] == batch_size, "The first dimension of face_box must match the batch size of the image."

        # 初始化一个列表来存放每个批次中的有效人脸框
        face_box_list = []

        # 遍历每个批次
        for i in range(batch_size):
            # 获取当前批次的人脸框数量
            num_faces = face_box[i].shape[0]

            # 如果人脸框数量为 0，则使用默认的人脸框
            if num_faces == 0:
                face_box_list.append(default_box)
            else:
                # 如果必须使用完整的人脸，选择面积最大的那个
                if must_full_face:
                    areas = (face_box[i, :, 2] - face_box[i, :, 0]) * (face_box[i, :, 3] - face_box[i, :, 1])
                    max_index = torch.argmax(areas)
                    face_box_list.append(face_box[i, max_index, :])
                else:
                    # 如果不需要完整的脸，直接使用第一个脸框
                    face_box_list.append(face_box[i, 0, :])

        # 将列表中的张量堆叠成一个新的张量
        face_box = torch.stack(face_box_list)

        # 初始化结果张量
        raw_face_box = torch.empty((batch_size, 4), dtype=torch.int32, device=image.device)
        raw_face_mask = torch.zeros((batch_size, height, width), dtype=torch.float32, device=image.device)
        cropped_box = torch.empty((batch_size, 4), dtype=torch.int32, device=image.device)

        # 更新 raw_face_box
        raw_face_box = face_box

        # 创建 raw_face_mask
        for i, box in enumerate(raw_face_box):
            if not torch.equal(box, default_box):
                # 将 box 转换为整数类型
                box_int = box.to(torch.int32)
                raw_face_mask[i, box_int[1]:box_int[3], box_int[0]:box_int[2]] = 1

        # 计算裁剪尺寸
        sizes = torch.max(raw_face_box[:, 2] - raw_face_box[:, 0], raw_face_box[:, 3] - raw_face_box[:, 1])
        max_size = int(torch.max(sizes) * cropface_ratio)

        centers_x = (raw_face_box[:, 0] + raw_face_box[:, 2]) // 2
        centers_y = (raw_face_box[:, 1] + raw_face_box[:, 3]) // 2

        lefts = centers_x - max_size // 2
        tops = centers_y - max_size // 2
        rights = centers_x + max_size // 2
        bottoms = centers_y + max_size // 2

        cropped_box[:, 0] = lefts
        cropped_box[:, 1] = tops
        cropped_box[:, 2] = rights
        cropped_box[:, 3] = bottoms

        cropped_box = box_into_image(cropped_box, raw_face_mask)

        cropped_face_mask = crop_by_box(raw_face_mask, cropped_box)
        cropped_image = crop_by_box(image, cropped_box)

        return (cropped_image, cropped_face_mask, cropped_box, raw_face_mask, raw_face_box)


class CropMaxFaceList:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "face_boxes": ("BOX",),
                "must_full_face": ("BOOLEAN", {"default": False}),
                "cropface_ratio": ("FLOAT", {"default": 2, "min": 0, "max": 10, "step": 0.01}),
            },
            "optional": {},
        }

    RETURN_TYPES = ("IMAGE", "MASK", "BOX", "MASK", "BOX")
    RETURN_NAMES = ("cropped_images", "cropped_face_masks", "cropped_boxes", "raw_face_masks", "raw_face_boxes")
    INPUT_IS_LIST = True  # 所有输入参数强制转为列表
    OUTPUT_IS_LIST = (True, True, True, True, True)
    FUNCTION = "crop_face"
    CATEGORY = category_global

    def crop_face(self, images, face_boxes, must_full_face, cropface_ratio):
        logger.info("CropMaxFaceList processing started")
        logger.info(f"len(images): {len(images)}, face_boxes: {face_boxes}, must_full_face: {must_full_face}, cropface_ratio: {cropface_ratio}")
        
        # 如果参数在输入前没有正确的转为list，则沿着batch维度转成list
        if isinstance(images[0], torch.Tensor) and images[0].dim() == 4 and images[0].shape[0] > 1:
            images = batch_dimension_to_list(images[0])
        if isinstance(face_boxes[0], torch.Tensor) and face_boxes[0].dim() == 3 and face_boxes[0].shape[0] > 1:
            face_boxes = batch_dimension_to_list(face_boxes[0])

        crop_ratio = cropface_ratio[0]
        must_full_face = must_full_face[0]

        cropped_images = []
        cropped_face_masks = []
        cropped_boxes = []
        raw_face_masks = []
        raw_face_boxes = []

        size_threshold = min(images[0].shape[1], images[0].shape[2])
        default_box = torch.tensor([[0, 0, 1, 1]], dtype=torch.int32)
        default_mask = torch.zeros((1, images[0].shape[1], images[0].shape[2]), dtype=torch.float32)

        for idx, (image, boxes) in enumerate(zip(images, face_boxes)):
            logger.debug(f"CropMaxFaceList index{idx}. image.shape: {image.shape}")

            # 检查是否检测到人脸
            if boxes.numel() == 0:
                logger.info(f"index{idx}. No face detected in the image.")
                cropped_images.append(image)
                cropped_face_masks.append(default_mask)
                raw_face_masks.append(default_mask)
                cropped_boxes.append(default_box)
                raw_face_boxes.append(default_box)
            else:
                logger.info(f"index{idx}. {boxes.shape[0]} faces detected in the image.")
                # 如果必须是完整的人脸，则检查所有人脸框是否在图像内
                if must_full_face:
                    valid_face_boxes = box_within_image(image, boxes)
                    if len(valid_face_boxes) > 0:
                        # 选择面积最大的人脸框
                        raw_face_box = valid_face_boxes[torch.argmax((valid_face_boxes[:, 2] - valid_face_boxes[:, 0]) * (valid_face_boxes[:, 3] - valid_face_boxes[:, 1]))]
                        logger.debug(f"index{idx}. Must full face raw_face_box: {raw_face_box}")
                    else:
                        logger.warning(f"index{idx}. No full face detected in the image.")
                        raw_face_box = default_box[0]
                else:
                    # 如果不需要完整的脸，则直接使用第一个检测到的人脸框
                    raw_face_box = boxes[0]
                    logger.debug(f"index{idx}. No must_full_face raw_face_box: {raw_face_box}")

                x1 = int(round(raw_face_box[0].item()))
                y1 = int(round(raw_face_box[1].item()))
                x2 = int(round(raw_face_box[2].item()))
                y2 = int(round(raw_face_box[3].item()))
                logger.debug(f"index{idx}. Raw face box width: {x2 - x1}, height: {y2 - y1}")
                size = max(x2 - x1, y2 - y1)

                logger.debug(f"index{idx}. size: {size}, size_threshold: {size_threshold}, cropface_ratio: {cropface_ratio}")
                crop_size = min(size * crop_ratio, size_threshold)

                center = ((x1 + x2) // 2, (y1 + y2) // 2)
                crop_box = [int(center[0] - crop_size // 2), int(center[1] - crop_size // 2), int(center[0] + crop_size // 2), int(center[1] + crop_size // 2)]
                logger.debug(f"index{idx}. image.shape: {image.shape}, crop_box: {crop_box}")
                cropped_box = torch.tensor([crop_box], dtype=torch.int32)

                crop_x1, crop_y1, crop_x2, crop_y2 = cropped_box[0].tolist()
                cropped_image = image[:, crop_y1:crop_y2, crop_x1:crop_x2, :]

                # 克隆default_mask，并在人脸位置填充为白色（即值1.0）
                face_mask = default_mask.clone()
                face_mask[0, y1:y2, x1:x2] = 1.0

                # 创建裁剪后的掩码
                cropped_face_mask = face_mask[:, crop_y1:crop_y2, crop_x1:crop_x2]

                logger.debug(f"index{idx}. Cropped image shape: {cropped_image.shape}")
                logger.debug(f"index{idx}. Cropped face mask shape: {cropped_face_mask.shape}")
                logger.debug(f"index{idx}. Cropped box: {cropped_box}")
                logger.debug(f"index{idx}. Raw face mask shape: {face_mask.shape}")
                logger.debug(f"index{idx}. Raw face box: {raw_face_box}")

                # 将结果添加到列表中
                cropped_images.append(cropped_image)
                cropped_face_masks.append(cropped_face_mask)
                cropped_boxes.append(cropped_box)
                raw_face_masks.append(face_mask)
                raw_face_boxes.append(raw_face_box.unsqueeze(0))  # 确保raw_face_box是二维张量

        return (cropped_images, cropped_face_masks, cropped_boxes, raw_face_masks, raw_face_boxes)


class CropBestFaceList:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "face_boxes": ("BOX",),
                "face_scores": ("FLOAT", {"forceInput": True}),
                "cropface_ratio": ("FLOAT", {"default": 1.5, "min": 0, "max": 10, "step": 0.01}),
            },
            "optional": {},
        }

    RETURN_TYPES = ("IMAGE", "MASK", "BOX", "MASK", "BOX")
    RETURN_NAMES = ("cropped_images", "cropped_face_masks", "cropped_boxes", "raw_face_masks", "raw_face_boxes")
    INPUT_IS_LIST = True
    OUTPUT_IS_LIST = (True, True, True, True, True)
    FUNCTION = "crop_face"
    CATEGORY = category_global

    def crop_face(self, images, face_boxes, face_scores, cropface_ratio):
        logger.info("CropBestFaceList processing started")
        logger.info(f"len(images): {len(images)}, face_boxes: {face_boxes}, face_scores: {face_scores}, cropface_ratio[0]: {cropface_ratio[0]}")
        logger.debug(f"type(images): {type(images)}, images[0].shape: {images[0].shape}")
        logger.debug(f"type(face_boxes): {type(face_boxes)}, face_boxes[0].shape: {face_boxes[0].shape}")
        logger.debug(f"type(face_scores): {type(face_scores)}, face_scores[0].shape: {face_scores[0].shape}")
        
        # 如果参数在输入前没有正确的转为list，则沿着batch维度转成list
        if isinstance(images[0], torch.Tensor) and images[0].dim() == 4 and images[0].shape[0] > 1:
            images = batch_dimension_to_list(images[0])
            logger.debug(f"After conversion to list, images[0].shape: {images[0].shape}")
        if isinstance(face_boxes[0], torch.Tensor) and face_boxes[0].dim() == 3 and face_boxes[0].shape[0] > 1:
            logger.debug(f"After conversion to list, face_boxes[0].shape: {face_boxes[0].shape}")
            face_boxes = batch_dimension_to_list(face_boxes[0], keep_shape=False)
        if isinstance(face_scores[0], torch.Tensor) and face_scores[0].dim() == 2 and face_scores[0].shape[0] > 1:
            logger.debug(f"After conversion to list, face_scores[0].shape: {face_scores[0].shape}")
            face_scores = batch_dimension_to_list(face_scores[0], keep_shape=False)
        
        crop_ratio = cropface_ratio[0]

        cropped_images = []
        cropped_face_masks = []
        cropped_boxes = []
        raw_face_masks = []
        raw_face_boxes = []

        size_threshold = min(images[0].shape[1], images[0].shape[2])
        default_box = torch.tensor([[0, 0, 1, 1]], dtype=torch.int32)
        default_mask = torch.zeros((1, images[0].shape[1], images[0].shape[2]), dtype=torch.float32)

        for idx, (image, boxes, scores) in enumerate(zip(images, face_boxes, face_scores)):
            logger.debug(f"CropBestFaceList index{idx}. image.shape: {image.shape}")

            # 检查是否有边界框
            if boxes.numel() == 0:
                logger.info(f"index{idx}. No face detected in the image.")
                cropped_images.append(image)
                cropped_face_masks.append(default_mask)
                raw_face_masks.append(default_mask)
                cropped_boxes.append(default_box)
                raw_face_boxes.append(default_box)
            else:
                logger.info(f"index{idx}. {boxes.shape[0]} faces detected in the image.")
                logger.info(f"index{idx}. Best face score: {scores}")
                
                # 找到分数最高的索引
                max_score_index = np.argmax(scores.tolist())
                raw_face_box = boxes[max_score_index]

                x1 = int(round(raw_face_box[0].item()))
                y1 = int(round(raw_face_box[1].item()))
                x2 = int(round(raw_face_box[2].item()))
                y2 = int(round(raw_face_box[3].item()))

                logger.debug(f"index{idx}. Best face box: {raw_face_box}, width: {x2 - x1}, height: {y2 - y1}")
                size = max(x2 - x1, y2 - y1)

                logger.debug(f"index{idx}. size: {size}, size_threshold: {size_threshold}, cropface_ratio: {cropface_ratio}")
                crop_size = min(size * crop_ratio, size_threshold)

                center = ((x1 + x2) // 2, (y1 + y2) // 2)
                crop_box = [int(center[0] - crop_size // 2), int(center[1] - crop_size // 2), int(center[0] + crop_size // 2), int(center[1] + crop_size // 2)]
                
                # 确保 crop_box 的坐标在图像范围内
                crop_box[0] = max(crop_box[0], 0)
                crop_box[1] = max(crop_box[1], 0)
                crop_box[2] = min(crop_box[2], image.shape[2])
                crop_box[3] = min(crop_box[3], image.shape[1])

                logger.debug(f"index{idx}. image.shape: {image.shape}, adjusted crop_box: {crop_box}")
                cropped_box = box_into_image(torch.tensor([crop_box], dtype=torch.int32), image)

                crop_x1, crop_y1, crop_x2, crop_y2 = cropped_box[0].tolist()
                cropped_image = image[:, crop_y1:crop_y2, crop_x1:crop_x2, :]

                # 克隆default_mask，并将边界框区域填充为白色（即值1.0）
                face_mask = default_mask.clone()
                face_mask[0, y1:y2, x1:x2] = 1.0

                # 创建裁剪后的掩码
                cropped_face_mask = face_mask[:, crop_y1:crop_y2, crop_x1:crop_x2]

                logger.debug(f"index{idx}. Cropped image shape: {cropped_image.shape}")
                logger.debug(f"index{idx}. Cropped face mask shape: {cropped_face_mask.shape}")
                logger.debug(f"index{idx}. Cropped box: {cropped_box}")
                logger.debug(f"index{idx}. Raw face mask shape: {face_mask.shape}")
                logger.debug(f"index{idx}. Raw face box: {raw_face_box}")

                # 将结果添加到列表中
                cropped_images.append(cropped_image)
                cropped_face_masks.append(cropped_face_mask)
                cropped_boxes.append(cropped_box)
                raw_face_masks.append(face_mask)
                raw_face_boxes.append(raw_face_box)

        return (cropped_images, cropped_face_masks, cropped_boxes, raw_face_masks, raw_face_boxes)


class MaxFaceAnalysis:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", ),
                "face_ana_model": ("INSIGHTFACE", ),
                "must_full_face": ([False, True], ),
            },
        }
 
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING", "STRING", "STRING", "STRING", "IMAGE",)
    RETURN_NAMES = ("faces_count","maxface_score","maxface_gender","maxface_age","maxface_size","maxface_pitch(x)","maxface_yaw(y)","maxface_roll(z)","preview",)
    OUTPUT_NODE = True
    
    FUNCTION = "analysis"
  
    CATEGORY = category_global

    def analysis(self, image, face_ana_model, must_full_face):
        det_image = tensor_to_np(image)
        image_tensor = image

        # 从输入的face_ana_model使用 InsightFace 实例
        analyzer = InsightFace(face_ana_model)
        faces = analyzer.get_results(det_image)

        image_width, image_height = det_image.shape[1], det_image.shape[0]

        if faces is None or len(faces) == 0:
            logger.warning("No face found.")
            return ("0","0","0","0","0","0","0","0",image_tensor,)
        else:
            face_datas = []

        max_face = None
        max_face_size = 0
        if not must_full_face:
            max_face = faces[0]  # Use the first detected face if must_full_face is False
            max_face_size = (faces[0]["bbox"][2] - faces[0]["bbox"][0]) * (faces[0]["bbox"][3] - faces[0]["bbox"][1])
        else:
            for face in faces:
                if (0 <= face["bbox"][0] < image_width and
                    0 <= face["bbox"][1] < image_height and
                    0 <= face["bbox"][2] <= image_width and
                    0 <= face["bbox"][3] <= image_height):

                    face_size = (face["bbox"][2] - face["bbox"][0]) * (face["bbox"][3] - face["bbox"][1])
                    if face_size > max_face_size:
                        max_face_size = face_size
                        max_face = {
                            "bbox": face["bbox"],
                            "landmark_2d_106": face["landmark_2d_106"],
                            "det_score": face["det_score"],
                            "pose": face["pose"],
                            "gender": face["gender"],
                            "age": face["age"],
                            "kps": face["kps"],
                        }
                        face_datas.append(max_face)
                        break

        if max_face:
            logger.debug(f"Max face type: {type(max_face)}")
            # logger.debug(f"Max face content: {max_face}")
            draw_face_image = draw_face(det_image, faces)
            image_tensor = np_to_tensor(draw_face_image)

            return (
                str(len(faces)),
                str(max_face["det_score"]),
                str(max_face["gender"]),
                str(max_face["age"]),
                max_face_size,
                str(max_face["pose"][0]),
                str(max_face["pose"][1]),
                str(max_face["pose"][2]),
                image_tensor,
            )
        else:
            logger.warning("No full face found.")
            return ("0", "0", "0", "0", "0", "0", "0", "0", image_tensor,)


def draw_face(image_np, face_data, bbox_color=(0, 255, 255), kps_color=(0, 0, 255),
              landmark_2d_106_color=(0, 255, 0), landmark_3d_68_color=(255, 255, 0), radius=None, index=None):
    # ... (其他代码保持不变)

    # 如果指定了index，则只绘制该索引的人脸
    if index is not None:
        face_data = [face_data[index]]

    for i, face in enumerate(face_data):
        # 绘制人脸框
        if 'bbox' in face:
            bbox = np.round(face['bbox']).astype(int)
            cv2.rectangle(image_np, (bbox[0], bbox[1]), (bbox[2], bbox[3]), bbox_color, 2)

        # 绘制关键点
        if 'kps' in face:
            kps = np.round(face.get('kps', [])).astype(int)
            for kp in kps:
                cv2.circle(image_np, (kp[0], kp[1]), radius, kps_color, -1)

        # 绘制2D地标
        if 'landmark_2d_106' in face:
            landmark_2d_106 = np.round(face.get('landmark_2d_106', [])).astype(int)
            for lm in landmark_2d_106:
                cv2.circle(image_np, (lm[0], lm[1]), radius, landmark_2d_106_color, -1)

        # 绘制3D地标
        if 'landmark_3d_68' in face:
            landmark_3d_68 = np.round(face['landmark_3d_68']).astype(int)
            for lm in landmark_3d_68:
                cv2.circle(image_np, (lm[0], lm[1]), radius, landmark_3d_68_color, -1)

    return image_np

# by HJH Peter Cham
def draw_coords(image, coords, radius=2, color=(255, 0, 0)):
    assert image.shape[3] == 3, "Input image must have 3 channels (BHWC)"
    logger.debug("draw_coords Input image.shape: %s", image.shape)
    logger.debug("coords Input: %s", coords)

    # 将 coords 转换为张量
    coords_tensor = torch.tensor(coords, dtype=torch.int32, device=image.device)
    coords_tensor = coords_tensor[..., :2]  # 只取 x 和 y 坐标

    # 获取图像的高度和宽度
    height, width = image.shape[1:3]

    # 生成所有可能的偏移量
    y, x = torch.meshgrid(torch.arange(-radius, radius + 1), torch.arange(-radius, radius + 1), indexing='ij')
    offsets = torch.stack((x, y), dim=-1).to(image.device)
    offsets = offsets[torch.norm(offsets, dim=-1) <= radius]

    # 计算所有关键点的有效坐标
    coords = coords_tensor.unsqueeze(2) + offsets.unsqueeze(0).unsqueeze(0)
    valid_coords = (coords[..., 0] >= 0) & (coords[..., 0] < width) & (coords[..., 1] >= 0) & (coords[..., 1] < height)
    coords = coords[valid_coords]

    # 创建掩码张量并标记有效坐标
    mask = torch.zeros_like(image[..., 0], dtype=torch.bool)
    mask[torch.arange(mask.shape[0]).unsqueeze(-1), coords[..., 1], coords[..., 0]] = True

    # 应用掩码绘制关键点
    image[mask] = torch.tensor(color, dtype=image.dtype, device=image.device)

    logger.debug("draw_coords Output image.shape: %s", image.shape)
    return image

# by HJH Peter Cham
def mask_form_bbox(image_np, bboxes):
    logger.debug("mask_form_bbox Input image_np.shape: %s", image_np.shape)
    mask = np.zeros((image_np.shape[0], image_np.shape[1], 1), dtype=np.uint8)

    for bbox in bboxes:
        x1, y1, x2, y2 = bbox
        # 坐标值取整
        x1 = max(0, int(x1))
        y1 = max(0, int(y1))
        x2 = min(image_np.shape[1], int(x2))
        y2 = min(image_np.shape[0], int(y2))
        # logger.debug("x1, y1, x2, y2:", x1, y1, x2, y2)
        cv2.rectangle(mask, (x1, y1), (x2, y2), (255,), -1)  # -1表示填充矩形
    # logger.debug("mask.shape:", mask.shape)
    return np_to_mask(mask)

# by HJH Peter Cham
def mask_from_coords(image_np, coords):
    logger.debug("mask_from_coords Input image_np.shape: %s", image_np.shape)
    batch_size = coords.shape[0]
    mask_np = np.zeros(image_np.shape[:2], dtype=np.float32)  # 取image的第2、3个维度，即h、w创建与图像大小相同的掩码

    for i in range(batch_size):
        coords_i = coords[i].numpy()  # 转换为 numpy 数组
        points = cv2.convexHull(coords_i)  # 计算给定点集的凸包
        cv2.fillConvexPoly(mask_np, points, color=1)  # 在图像上填充一个凸多边形

    mask = torch.from_numpy(mask_np)  # 将 numpy 数组转换为 torch 张量
    return mask


class GenderAgeAnalysis:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {}),
            "gender_age_model": ("VITCLS", {}),
        }}

    RETURN_TYPES = ("IMAGE","JSON", "STRING")
    RETURN_NAMES = ("image","res_json", "res_string")
    FUNCTION = "analysis"
    CATEGORY = category_global

    def analysis(self, gender_age_model, image):
        image_pil = tensor_to_pil(image)
        g, a = gender_age_model.predict(image_pil)

        # 创建 JSON 字符串
        res_json = json.dumps({"gender": g, "age": a})
        logger.debug(res_json)

        # 格式化字符串
        formatted_string = self.format_result(res_json)

        return (image, res_json, formatted_string)

    def format_result(self, json_str):
        """
        将 JSON 字符串转换为格式化的字符串。
        只保留键值对中的值，并用 "_" 分隔。
        """
        result_dict = json.loads(json_str)
        values = list(result_dict.values())

        # 拼接所有的值
        formatted_string = "_".join(values)
        return formatted_string


class FacePose:
    """
    用于处理人脸姿态数据的类。

    该类接收一个(n,3)形状，包含人脸姿态数据的张量，并将其解析为 pitch、yaw 和 roll 角度。
    """

    @classmethod
    def INPUT_TYPES(cls):
        """
        返回一个字典，指定该类所需的输入类型。

        返回:
            dict: 包含输入类型的字典。
        """
        return {"required": {
            "face_pose": ("COORD", {}),  # 输入的姿态张量
        }}

    RETURN_TYPES = ("FLOAT", "FLOAT", "FLOAT", )  # 定义返回的数据类型
    RETURN_NAMES = ("pitch", "yaw", "roll", )  # 定义返回值的名字
    OUTPUT_IS_LIST = (True, True, True, )
    FUNCTION = "apply"  # 指定执行的方法
    CATEGORY = category_global  # 定义类别（全局变量）

    def apply(self, face_pose):
        """
        解析姿态数据。

        参数:
            pose (torch.Tensor): 包含姿态数据的张量，形状为 [n, 3]，其中 n 为人脸数量，3 分别对应 pitch、yaw 和 roll。

        返回:
            tuple: 包含 pitch、yaw 和 roll 的元组。
        """
        # 将输入张量转换为 numpy 数组以便处理
        pose_array = face_pose.numpy()
        
        # 解析 pitch、yaw 和 roll
        pitches = pose_array[:, 0]
        yaws = pose_array[:, 1]
        rolls = pose_array[:, 2]
        
        # 返回 pitch、yaw 和 roll 的元组
        return (pitches, yaws, rolls, )


# 找到和参考掩码交集最大的掩码


# from .mask_nodes import FindMaxBox, FindMaxInterMask
# from .utils.common_utils import FormatMask
class FindPersonMaskByMaxFace:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "person_mask": ("MASK",),
                "face_box": ("BOX",),
            },
            "optional": {
                "face_conf": ("FLOAT", {"forceInput": True},),
                "face_filter": (Sort.METHOD,),
            }
        }

    RETURN_TYPES = ("MASK", "BOX", )
    RETURN_NAMES = ("final_mask", "max_face_box", )
    FUNCTION = "apply"
    CATEGORY = category_global

    def apply(self, face_box, person_mask, face_filter="confexact", face_conf=None):
        """
        从给定的边界框列表中找到面积最大的框，并找到与该框掩码交集最大的掩码。
        
        参数:
            box (torch.Tensor): 边界框张量，形状为 (n, 4)，每个box为 (x1,y1,x2,y2)。
            mask (torch.Tensor): 掩码张量，形状为 (n, h, w)。
        
        返回:
            torch.Tensor: 与最大边界框掩码交集最大的掩码。
        """
        if not isinstance(face_box,torch.Tensor) or len(face_box.shape) != 2:
            face_box = format_box(face_box, torch.Tensor, ndim=2)

        # 因为 InsightFace 的 Analysis 类还没有重构完，无法实现以下排序，所以需要进行如下处理
        if face_box.shape[0] > 1:
            max_indice = Sort.box(face_box, face_filter, conf=face_conf)[0]  # 有效面积最大的 box 索引
            face_box = face_box[max_indice].unsqueeze(0)

        max_face_box = face_box

        batch, h, w = person_mask.shape
        # 默认边界框和掩码
        default_box = torch.tensor([[0, 0, 1, 1]], dtype=torch.float32, device=person_mask.device)
        empty_mask = torch.zeros((1, h, w), dtype=torch.float32, device=person_mask.device)

        # 如果没有有效的面部框、人体掩码，则直接返回对应的输入数据
        if face_box.numel() == 0 and person_mask.numel() == 0:
            logger.info("No valid Face Box and valid Person Mask found.")
            return (default_box, empty_mask, )
        elif face_box.numel() == 0:
            logger.info("No valid Face Box found.")
            final_mask = person_mask[0].unsqueeze(0) if person_mask.shape[0] > 1 else person_mask
            return (default_box, final_mask, )
        elif person_mask.numel() == 0:
            logger.info("No valid Person Mask found.")
            return (max_face_box, empty_mask, )

        logger.info(f"max_face_box.shape: {max_face_box.shape}, max_face_box: {max_face_box}")
        batch, h, w = person_mask.shape
        max_face_mask = box_to_mask(max_face_box, (h, w))
        logger.info(f"person_mask.shape: {person_mask.shape}, max_face_mask.shape: {max_face_mask.shape}")

        final_mask, _, intersection_area = get_mask_max_inter(person_mask.cpu(), max_face_mask.cpu())
        
        if intersection_area <= 1024:
            final_mask = person_mask[0].unsqueeze(0) if person_mask.shape[0] > 1 else person_mask
        return (final_mask, face_box, )


class FaceSwap:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "inswpper": ("INSWAPPER",{}),
                "target_image": ("IMAGE",),
                "target_face_kps": ("KEYPOINT",{}),
                "source_embedding": ("ARRAY",),
                "pixel_boost_size":([128,256,512,1024],),
                "blend_weight":("FLOAT",{"default":0.8, "min":0.0, "max":1.0, "step":0.01}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"
    CATEGORY = category_global

    def run(self, inswpper, target_image, target_face_kps, source_embedding, pixel_boost_size=128, blend_weight=0.8):
        # device = target_image.device

        source_embedding, target_image_np, target_face_kps, pixel_boost_size, blend_weight = inswpper.prepare_inputs(source_embedding, target_image, target_face_kps, pixel_boost_size, blend_weight * 100)

        images = []
        for image_np in target_image_np:
            image_np = inswpper.m2o_swap_face(inswpper, source_embedding, image_np, target_face_kps, pixel_boost_size,blend_weight)
            images.append(image_np)

        images = torch.from_numpy(np.array(images))

        return images,

class FaceEnhancer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "face_enhance_model": ("FACEENHANCE",{}),
                "image": ("IMAGE",),
                "kps": ("KEYPOINT", {}),
                "weight": ("FLOAT",{"default":0.5, "min":0.00, "max":1.00, "step":0.05}),
                "blend_weight": ("INT",{"default":0.8, "min":0.0, "max":1.0, "step":0.01}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("enhanced_image",)
    FUNCTION = "run"
    CATEGORY = category_global

    def run(self, face_enhance_model, image, kps, weight, blend_weight):
        logger.debug(f"FaceEnhancer input image.shape: {image.shape}, kps.shape: {kps.shape}")
        image_np, kps, weight, blend_weight = face_enhance_model.prepare_inputs(image, kps, weight, blend_weight * 100)
        logger.warning(f"FaceEnhancer formatted weight: {weight}")

        images=[]
        for img_np in image_np:
            enhanced_image = face_enhance_model.m2o_enhance_face(img_np, kps, weight, blend_weight)
            logger.debug(f"FaceEnhancer output image.shape: {enhanced_image.shape}, dtype: {enhanced_image.dtype}")
            images.append(enhanced_image)

        # enhanced_image = torch.stack([torch.from_numpy(img) for img in images], dim=0)
        enhanced_image = torch.from_numpy(np.array(images))
        logger.debug(f"FaceEnhancer output images.shape: {image.shape}, dtype: {image.dtype}")
        return enhanced_image,