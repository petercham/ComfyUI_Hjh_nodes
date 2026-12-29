import os
import sys
import hashlib
import urllib.request as request
import json
from io import BytesIO
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import torch
import torchvision.transforms as T  # 保持transform优化
import numpy as np
import cv2
from PIL import Image, ImageOps, ImageSequence, ImageFile, ImageFilter, PngImagePlugin
from PIL.PngImagePlugin import PngInfo


import node_helpers
import comfy.utils
import folder_paths
from comfy.cli_args import args

from .utils.common_utils import FormatImage, FormatMask, OpsResize, OpsType, OpsVisionFormat as OpsFormat, box_contain_align_shape, box_from_mask, box_into_shape, box_within_shape, calc_scale_to_fit_box, get_box_by_coord_align, validate_box
from .utils.image_utils import apply_mask, box_from_image, crop_by_box_batch, Plot, get_ic_image, get_rotated_corners, image_list_to_batch, image_batch_to_list, np_to_tensor, remove_alpha, rotate_and_resize, tensor_to_pil
from .utils.mask_utils import OpsMask, calc_mask_gravity, calc_inter_mask, get_ic_mask
from .utils.augment import ImageAnomalySimulator
from .vision_algorithm.composition import VisionComposition, eval_mass_score, eval_edge_score, eval_mass_score, eval_edge_score, filter_kps_by_alignment, find_nearest_and_farthest_coord
from .operations.box import OpsBox
from .operations.coord import OpsCoord
from .operations.shape import OpsShape
from .util_nodes import FitStraightEdge

from .utils.logger import logger

category_global = "HJH-Tools 🎨/Image"

from .utils.image_loader import (
    calculate_optimal_batch_size,
    process_tensors_by_orientation,
    unify_image_list_to_batch,
)

# 全局最大分辨率（与 ResizeImageListToBatch 一致）
MAX_RESOLUTION = getattr(folder_paths, "MAX_RESOLUTION", 8192)


class ResizeImageListToBatch:
    @classmethod
    def INPUT_TYPES(cls):
        #logger.info(f"{OpsResize.METHODS=}, \n{list(OpsResize.RESAMPLER_MAP.keys())=}")
        return {
            "required": {
                "image_list": ("IMAGE",),
                "width_limit": ("INT", {"default": 768, "min": 0, "max": MAX_RESOLUTION, "step": 1}),
                "height_limit": ("INT", {"default": 768, "min": 0, "max": MAX_RESOLUTION, "step": 1}),
                "method": (OpsResize.METHODS,),
                "resampler": (["auto"]+list(OpsResize.RESAMPLER_MAP.keys()),),
                "target_channels": ("INT", {"default": 3, "min": 3, "max": 4, "step": 1}),
                "orientation": (["keep", "portrait", "landscape", "auto"], {"default": "keep", 
                                "tooltip": 
                                "keep: Maintain the original orientation of all images;" 
                                "portrait: Force vertical orientation;" 
                                "landscape: Force horizontal orientation; auto: Smart orientation selection"
                                }),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT")
    RETURN_NAMES = ("image_tensor", "width", "height")
    INPUT_IS_LIST = True
    FUNCTION = "scale"
    CATEGORY = category_global

    def scale(self, image_list, width_limit, height_limit, method, resampler, target_channels, orientation):
        logger.info(f"{len(image_list)=}, {width_limit=}, {height_limit=}, {method=}, {resampler=}, {target_channels=}, {orientation=}")
        
        width_limit, height_limit = width_limit[0], height_limit[0]
        target_channels = target_channels[0]
        orientation = orientation[0]
        method = method[0]
        resampler = resampler[0]

        # 获取当前图像尺寸
        current_shapes = [img.shape for img in image_list]  # [(H, W, C), ...]
        current_sizes = [(shape[2], shape[1]) for shape in current_shapes]  # [(W, H), ...]
        logger.info(f"Current shapes: {current_shapes}, sizes: {current_sizes}")

        # 计算最优方向和尺寸
        target_width, target_height, orientation = calculate_optimal_batch_size(
                current_sizes, width_limit, height_limit, orientation
            )

        logger.info(f"Optimal size calculated: {target_width}x{target_height}, {orientation=}")
        processed_tensors, _ = process_tensors_by_orientation(image_list, orientation)
        logger.info(f"Images processed by orientation: {len(processed_tensors)}")
        processed_shapes = [img.shape for img in processed_tensors]
        logger.info(f"Processed shapes: {processed_shapes}")

        # 找到最大的通道数
        max_channels = max(shape[-1] for shape in processed_shapes)

        # 张量列表批次化
        image_tensor = unify_image_list_to_batch(
            processed_tensors,
            target_width, 
            target_height, 
            method,
            resampler,
            channels=max_channels
            )
        logger.info(f"Final tensor shape: {image_tensor.shape}")
        return (image_tensor, target_width, target_height)


def check_path(path):
    os.makedirs(path, exist_ok=True)


class ResizeImage:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "megapixels": ("FLOAT", {"default": 1.00, "min": 0.01, "max": 100.00, "step": 0.01}),
                "aspect_ratio": (OpsResize.RATIOS,),
                "orientation": (OpsResize.ORIENTATION,),
                "method": (OpsResize.METHODS,),
                "resample": (list(OpsResize.RESAMPLER_MAP.keys()),),
            },
            "optional": {
                "dst_width": ("INT", {"force_input": True}),
                "dst_height": ("INT", {"force_input": True}),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT", "INT")
    RETURN_NAMES = ("image", "width", "height", "resolution")
    FUNCTION = "resize"
    CATEGORY = category_global

    def resize(self, image, megapixels, aspect_ratio, orientation, method, resample, dst_width=None, dst_height=None):
        logger.debug("Starting resize process")
        # 换算目标分辨率百万像素换算为像素数
        target_resolution = megapixels * 1_000_000

        # 调用按指定宽高比计算目标尺寸函数
        logger.debug(f"target_resolution: {target_resolution}, source_shape: ({image.shape[1],image.shape[2]}), aspect_ratio: {aspect_ratio}")
        target_width, target_height = dst_width, dst_height
        if not target_width or not target_height:
            target_height, target_width = OpsShape.by_res_ratio(target_resolution, aspect_ratio, (image.shape[1],image.shape[2]), orientation, unit=32)
        logger.debug(f"Target size calculated: {target_width}x{target_height}")

        # 动态调用 OpsResize 类中的方法, OpsResize 类会按照输入数据的形状和数据类型返回
        resized_image = getattr(OpsResize, method)(image, target_width, target_height, resample)
        shape_type, _ = FormatImage.check_shape(resized_image)
        if not isinstance(resized_image, torch.Tensor) or resized_image.dtype != torch.float32 or shape_type != "bhwc":
            resized_image = FormatImage.to_torch(resized_image, "bhwc", torch.float32)
        logger.info(f"ResizeImage resized_image type: {type(resized_image)}, dtype: {resized_image.dtype}, shape: {resized_image.shape}")

        return (resized_image, target_width, target_height, target_width * target_height, )

class ResizeImageByLongest:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "longest_side": ("INT", {
                    "default": 1024,
                    "min": 64,
                    "max": 8192,
                    "step": 64,
                    "tooltip": "目标长边长度（像素）"
                }),
                "method": (OpsResize.METHODS, {}),
                "resample": (list(OpsResize.RESAMPLER_MAP.keys()), {}),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT", "INT")
    RETURN_NAMES = ("image", "width", "height", "resolution")
    FUNCTION = "resize_to_longest"
    CATEGORY = category_global

    def resize_to_longest(
        self,
        image: torch.Tensor,
        longest_side: int,
        method: str,
        resample: str
    ) -> Tuple[torch.Tensor, int, int, int]:
        """
        按长边缩放图像，保持宽高比，使用用户指定的 OpsResize 策略
        """
        logger.debug(f"Scaling by longest side: target={longest_side}, method={method}, input_shape={image.shape}")

        # 获取原始尺寸 (H, W)
        orig_h, orig_w = image.shape[1], image.shape[2]
        
        # 计算目标尺寸：保持宽高比，长边 = longest_side
        scale = longest_side / max(orig_h, orig_w)
        new_h = int(round(orig_h * scale))
        new_w = int(round(orig_w * scale))
        new_h = max(1, new_h)
        new_w = max(1, new_w)
        
        logger.debug(f"Target size: {new_w}x{new_h} (scale={scale:.4f})")

        # 调用用户选择的 OpsResize 方法（如 'fit', 'crop', 'fill'）
        if method not in OpsResize.METHODS:
            raise ValueError(f"Unknown resize method: {method}. Available: {OpsResize.METHODS}")
        
        resize_func = getattr(OpsResize, method)
        resized_image = resize_func(image, new_w, new_h, resample)

        # 确保输出格式
        shape_type, _ = FormatImage.check_shape(resized_image)
        if not isinstance(resized_image, torch.Tensor) or resized_image.dtype != torch.float32 or shape_type != "bhwc":
            resized_image = FormatImage.to_torch(resized_image, "bhwc", torch.float32)

        resolution = new_w * new_h
        logger.info(f"ScaleByLongestSide: {new_w}x{new_h} ({resolution} pixels), method={method}")

        return (resized_image, new_w, new_h, resolution)

class ResizeImageAdvanced:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "megapixels": ("FLOAT", {"default": 1.00, "min": 0.01, "max": 100.00, "step": 0.01}),
                "aspect_ratio": (OpsResize.RATIOS,),
                "orientation": (OpsResize.ORIENTATION,),
                "method": (OpsResize.METHODS,),
                "resample": (list(OpsResize.RESAMPLER_MAP.keys()),),
            },
            "optional": {
                "image_2": ("IMAGE",),
                "image_3": ("IMAGE",),
                "image_4": ("IMAGE",),
                "dst_width": ("INT", {"force_input": True}),
                "dst_height": ("INT", {"force_input": True}),
                "num_limit": ("INT", {"default": 1, "min": 1, "max": 4, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT", "INT")
    RETURN_NAMES = ("image_batch", "width", "height", "resolution")
    FUNCTION = "resize_images_to_batch"
    CATEGORY = category_global

    def resize_images_to_batch(self, image, aspect_ratio, megapixels, method, orientation, resample, 
        image_2=None, image_3=None, image_4=None, dst_width=None, dst_height=None, num_limit=1):
        logger.debug("Starting resize advanced process.")

        # 换算目标分辨率
        target_resolution = int(megapixels * 1e6)

        # 收集所有输入图像到列表中
        images =[image, image_2, image_3, image_4]
        _, _, _, min_shape, _ = organization_image_list(*images)
        
        logger.debug(f"target_resolution: {target_resolution}, Min Shape (Min height: {min_shape[0]}, Min width: {min_shape[1]}), aspect_ratio: {aspect_ratio}")
        target_width, target_height = dst_width, dst_height
        if not target_width or not target_height:
            logger.debug("Calculating target size...")
            target_height, target_width = OpsShape.by_res_ratio(target_resolution, aspect_ratio, min_shape, orientation, unit=32)

        logger.debug(f"Target size calculated: {target_width}x{target_height}")

        # 调整每个图像到目标尺寸并构建批次张量
        resized_images = []
        for img in images:
            if img is None:
                continue
            resized_img = getattr(OpsResize, method)(img, target_width, target_height, resample)
            shape_type, _ = FormatImage.check_shape(resized_img)
            if not isinstance(resized_img, torch.Tensor) or resized_img.dtype != torch.float32 or shape_type != "bhwc":
                resized_img = FormatImage.to_torch(resized_img, "bhwc", torch.float32)
            resized_images.append(resized_img)

        # 将调整后的图像组合成一个批次张量
        image_batch = torch.cat(resized_images, dim=0)
        logger.info(f"ResizeImageListToBatch image_batch type: {type(image_batch)}, dtype: {image_batch.dtype}, shape: {image_batch.shape}")

        return (image_batch, target_width, target_height, target_width * target_height)


# base code by HJH Peter Cham
# from .utils.mask_utils import calculate_gravity  # 
from scipy.ndimage.measurements import center_of_mass

class CropKeepPerson:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "person_mask": ("MASK",),
                "face_box": ("BOX",),
                "target_width": ("INT", {"default": 864, "min": 384, "max": 2048, "step": 16}),
                "target_height": ("INT", {"default": 1152, "min": 384, "max": 2048, "step": 16}),
                "face_res_best": ("INT", {"default": 119552, "min": 16384, "max": 1474560, "step": 256}),
                "face_res_threshold": ("INT", {"default": 179200, "min": 16384, "max": 1474560, "step": 256}),
                "face_padding": ("FLOAT", {"default": 1.25, "min": 0.01, "max": 5.00, "step": 0.01}),
                "debug": ("BOOLEAN", {"default": False}),  # 新增 debug 参数
            },
        }

    RETURN_TYPES = ("IMAGE", "BOX", "BOX", "BOX", "ARRAY", "IMAGE", "IMAGE", "INT", "INT",)
    RETURN_NAMES = ("final_image", "face_box", "crop_boxes", "norm_crop_boxes", "scale_ratio", "gravity_images", "cropped_images", "Width", "Height",)
    OUTPUT_IS_LIST = (False, False, True, True, False, True, True, False, False,)
    FUNCTION = "crop_keep_person"
    CATEGORY = category_global

    def crop_keep_person(self, image, target_width, target_height, face_box, person_mask, face_res_best, face_res_threshold, face_padding, debug):
        """
        根据给定的目标宽度和高度，以及人脸框和人体掩码，裁剪图像。
        """
        logger.debug(f"CropKeepPersonBatch is START!")
        logger.debug(f"CropKeepPersonBatch image.shape: {image.shape}")
        logger.debug(f"CropKeepPersonBatch target_width: {target_width}, target_height: {target_height}")
        logger.debug(f"CropKeepPersonBatch face_box.shape: {face_box.shape}, data: {face_box}")
        logger.debug(f"CropKeepPersonBatch person_mask.shape: {person_mask.shape}, dtype: {person_mask.dtype}")

        batch_size, height, width, channels = image.shape

        # 创建一个和 image 相同宽高的全零掩码，用于处理异常的掩码
        empty_mask = torch.zeros(1, height, width, dtype=torch.float32, device=image.device)

        # 创建一个与 batch_size 相同长度的 face_padding_tensor 向量，并填充初始的 face_padding 值
        face_padding_tensor = torch.full((batch_size,), face_padding, dtype=torch.float32, device=image.device)
        logger.info(f"original face_padding_tensor:{face_padding_tensor}.")

        # 检查 person_mask 和 face_box 是否有效
        for i in range(batch_size):
            # 检查 person_mask 是否有效，如果无效则创建全零掩码作为 person_mask
            if person_mask[i].numel() == 0 or person_mask[i].sum() == 0:
                person_mask[i] = empty_mask[0]
                logger.warning(f"CropKeepPerson No valid person_mask at batch index {i}, use Empty mask.")
            
            # 检查 face_box 是否有效，如果无效则从 person_mask 创建新的 face_box 或创建中央 box
            if face_box[i].numel() == 0 or ((face_box[i, 2] - face_box[i, 0] < 32) and (face_box[i, 3] - face_box[i, 1] < 32)):
                if person_mask[i].sum() > 0:
                    face_box[i] = box_from_mask(person_mask[i])  # 使用人体掩码创建的 box
                    face_padding_tensor[i] = 1  # 当使用 person_mask 创建 face_box 时，设置 face_padding 为 1
                    logger.warning(f"CropKeepPerson No valid face_box at batch index {i}, use person_mask created box: {face_box[i]}, and face_padding = 1.")
                else:
                    center_x = width // 2
                    center_y = height // 2
                    face_box[i] = torch.tensor([center_x - 1, center_y - 1, center_x + 1, center_y + 1], dtype=torch.float32, device=image.device)
                    logger.warning(f"CropKeepPerson No valid face_box at batch index {i}, use central box: {face_box[i]}.")

        logger.info(f"checked face_padding_tensor:{face_padding_tensor}.")

        # 计算达成目标及人脸像素数的最佳缩小比 scale_ratio
        scale_ratio = calc_scale_to_fit_box(image, target_width, target_height, face_box, face_res_best, face_res_threshold).item()
        logger.warning(f"CropKeepPersonBatch scale_ratio: {scale_ratio}")

        # 计算重心
        gravity = calc_mask_gravity(person_mask)
        logger.warning(f"CropKeepPersonBatch gravity.shape: {gravity.shape}, gravity: {gravity}")

        # 按重心调整裁剪框
        # crop_box = crop_box_with_gravity(image, target_width / scale_ratio, target_height / scale_ratio, gravity).to(torch.int32)
        crop_h, crop_w = target_height / scale_ratio, target_width / scale_ratio
        logger.debug(f"CropKeepPersonBatch crop_h: {crop_h}, crop_w: {crop_w}")
        norm_gravity = OpsCoord.norm(gravity, (height, width))
        crop_gravity = OpsCoord.denorm(norm_gravity, (crop_h, crop_w))
        crop_box = OpsShape.get_box_by_coord_align((crop_h, crop_w), crop_gravity, gravity, dtype=torch.int32)
        logger.debug(f"CropKeepPersonBatch crop_box.shape: {crop_box.shape}, crop_box: {crop_box}, crop_h: {crop_h}, crop_w: {crop_w}.")

        # 按各批次的 adjusted_crop_box 裁剪
        gravity_images = []
        crop_boxes = []
        norm_crop_boxes = []

        if debug:
            debug_image = image.clone()

        for i in range(batch_size):
            if debug:
                plot = Plot()
                # 在 debug_image 上绘制重心点
                cropped_image = plot.point(debug_image[i][None,...], gravity[i][None,...])
                # 在 debug_image 上绘制按重心调整后的裁剪框
                cropped_image = plot.box(debug_image[i][None,...], crop_box[i][None,...])
            else:
                # 单独裁剪每个图像
                cropped_image = crop_by_box_batch(image[i:i+1], crop_box[i:i+1])
            gravity_images.append(cropped_image)

        # 调整裁剪框前先放大 face_box
        # face_box_xywh = box_to_xywh(face_box)
        # scaled_face_box_xywh = box_scale(face_box_xywh, face_padding_tensor, method='center')
        # scaled_face_box = box_from_xywh(scaled_face_box_xywh).to(torch.int32)
        scaled_face_box = OpsBox.scale_by_coord(face_box, face_padding, dtype=torch.int32)
        logger.debug(f"CropKeepPersonBatch scaled_face_box.shape: {scaled_face_box.shape}, data: {scaled_face_box}")
        scaled_face_box = OpsBox.into_shape_by_deform(scaled_face_box, (height, width))
        logger.debug(f"Adjusted scaled_face_box.shape: {scaled_face_box.shape}, data: {scaled_face_box}")

        # 初始化调整后的裁剪框
        adjusted_crop_box = crop_box.clone()

        # 调整裁剪框以包含人脸框，如果应用了 face_padding 的人脸框过大，允许按不小于放大前的人脸框进行调整。
        # adjusted_crop_box = contain_box_by_pan_box(scaled_face_box, adjusted_crop_box, 1/face_padding_tensor.unsqueeze(1)).to(torch.int32)
        adjusted_crop_box = OpsBox.cover_box_by_shift(adjusted_crop_box, scaled_face_box,)
        logger.debug(f"Covered Face → adjusted_crop_box.shape: {adjusted_crop_box.shape}, data: {adjusted_crop_box}")

        # adjusted_crop_box = box_into_image(adjusted_crop_box, image)
        adjusted_crop_box = OpsBox.into_shape_by_shift(adjusted_crop_box, (height, width))
        logger.debug(f"Into Shape Shifted → adjusted_crop_box.shape: {adjusted_crop_box.shape}, data: {adjusted_crop_box}, target_shape: {target_height, target_width}")

        # 按各批次的 adjusted_crop_box 裁剪，并按目标宽高统一尺寸
        crop_boxes.append(adjusted_crop_box.to(torch.int32))
        norm_crop_boxes.append(OpsBox.norm(adjusted_crop_box, (height, width), torch.float32))
        cropped_images = []
        resized_images = []

        for i in range(batch_size):
            if debug:
                plot = Plot()
                # 在 debug_image 上绘制最终调整后的裁剪框
                cropped_image = plot.box(debug_image[i].unsqueeze(0), adjusted_crop_box[i].unsqueeze(0))
            else:
                # 单独裁剪每个图像
                cropped_image = crop_by_box_batch(image[i:i+1], adjusted_crop_box[i:i+1])
            cropped_images.append(cropped_image)
            # 将各批次的裁剪图进行缩放，统一到目标宽高
            resized_image = OpsResize.crop_center(cropped_image, target_width, target_height, resample_method="lanczos")
            resized_images.append(resized_image)

        final_image = torch.cat(resized_images, dim=0)
        logger.debug(f"CropKeepPersonBatch Shapes. final_image: {final_image.shape} crop_ratio: {target_height/crop_h}")

        if debug:
            return (final_image, face_box, crop_boxes, norm_crop_boxes, scale_ratio, gravity_images, cropped_images, target_width, target_height)
        else:
            return (final_image, face_box, crop_boxes, norm_crop_boxes, scale_ratio, gravity_images, cropped_images, target_width, target_height)


class GetImageSize:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("INT", "INT", "INT", )
    RETURN_NAMES = ("width", "height", "resolution", )

    FUNCTION = "apply"

    CATEGORY = category_global

    def apply(self, image):
        _, height, width, _ = image.shape
        resolution = height * width
        return (width, height, resolution, )


#based on nodes from pythongosssss https://github.com/pythongosssss/ComfyUI-Custom-Scripts
class ConstrainImage:
    """
    A node that constrains an image to a maximum and minimum size while maintaining aspect ratio.
    用于按照给定的最大和最小尺寸约束图像，同时保持图像的宽高比。
    """
    # 类方法，定义输入参数的类型和默认值
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),  # 图像数组
                "max_width": ("INT", {"default": 1024, "min": 0}),  # 最大宽度
                "max_height": ("INT", {"default": 1024, "min": 0}),  # 最大高度
                "min_width": ("INT", {"default": 0, "min": 0}),  # 最小宽度
                "min_height": ("INT", {"default": 0, "min": 0}),  # 最小高度
                "crop_if_required": (["yes", "no"], {"default": "no"}),  # 是否在必要时裁剪图像
            },
        }
    # 定义输出类型
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "constrain_image"  # 函数名
    CATEGORY = category_global  # 类别
    OUTPUT_IS_LIST = (True,)  # 输出是否为列表
    # 主要的图像约束方法
    def constrain_image(self, images, max_width, max_height, min_width, min_height, crop_if_required):
        crop_if_required = crop_if_required == "yes"  # 判断是否需要裁剪
        results = [None] * len(images)  # 按原输入顺序散回
        # 第一遍：逐图只算约束尺寸（公式逐字保留，仅变量来源 img.size -> image.shape）
        plans = []  # (constrained_width, constrained_height, current_width, current_height)
        for image in images:
            current_width, current_height = image.shape[2], image.shape[1]  # 获取图像当前尺寸
            ratio = current_width / current_height  # 计算宽高比
            # 计算约束后的尺寸
            constrained_width = max(min(current_width, min_width), max_width)
            constrained_height = max(min(current_height, min_height), max_height)
            # 根据宽高比调整约束尺寸
            if constrained_width / constrained_height > ratio:
                constrained_width = max(int(constrained_height * ratio), min_width)
                if crop_if_required:
                    constrained_height = int(current_height / (current_width / constrained_width))
            else:
                constrained_height = max(int(constrained_width / ratio), min_height)
                if crop_if_required:
                    constrained_width = int(current_width / (current_height / constrained_height))
            plans.append((constrained_width, constrained_height, current_width, current_height))
        if not plans:
            return (results,)  # 空 batch：与旧码零次循环等价，返回 ([],)
        # 第二遍：按 (w, h) 分组，每组一次 just_resize
        groups = {}  # (w, h) -> [(原下标, image)]，保持首次出现顺序
        for idx, ((constrained_width, constrained_height, _, _), image) in enumerate(zip(plans, images)):
            groups.setdefault((constrained_width, constrained_height), []).append((idx, image))
        for (constrained_width, constrained_height), members in groups.items():
            group_tensor = torch.stack([image[0] for _, image in members])  # BHWC float32，组内原序（剥离单图 batch 维）
            resized = OpsResize.just_resize(group_tensor, constrained_width, constrained_height, "lanczos")
            for local_idx, (idx, _) in enumerate(members):
                resized_image = resized[local_idx]  # HWC 单图
                if crop_if_required and (constrained_width > max_width or constrained_height > max_height):
                    left = max((constrained_width - max_width) // 2, 0)
                    top = max((constrained_height - max_height) // 2, 0)
                    right = min(constrained_width, max_width) + left
                    bottom = min(constrained_height, max_height) + top
                    resized_image = resized_image[top:bottom, left:right]
                results[idx] = resized_image[None,]
        return (results,)  # 返回结果列表
 
def check_path(path):
    os.makedirs(path, exist_ok=True)

class DebugPlot:
    """
    ComfyUI 节点：在图像上绘制调试信息（边界框、掩码、关键点）
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            },
            "optional": {
                "boxes": ("BOX", {"default": None}),
                "box_color": ("STRING", {"default": "#00FF00"}),
                # "box_width": ("INT", {"default": 2, "min": 1, "max": 10}),
                "masks": ("MASK", {"default": None}),
                #"mask_color": ("STRING", {"default": "#000000"}),
                "mask_alpha": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "landmarks": ("KEYPOINT", {"default": None}),
                "point_color": ("STRING", {"default": "#FF0000"}),
                # "point_radius": ("INT", {"default": 5, "min": 1, "max": 20}),
            }
        }

    INPUT_IS_LIST = True  # 所有输入项都会被强制转成列表，所以要注意提取不希望是列表的项的索引
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("debug_image",)
    FUNCTION = "plot_debug"
    CATEGORY = category_global

    def plot_debug(self, image: torch.Tensor, 
                boxes: Optional[Union[List, torch.Tensor]] = None,
                box_color: str = "#00FF00",
                # box_width: int = 2,
                masks: Optional[torch.Tensor] = None,
                # mask_color: str = "#000000",
                mask_alpha: float = 0.5,
                landmarks: Optional[Union[List, torch.Tensor]] = None,
                point_color: str = "#0000FF",
                # point_radius: int = 5,
                ) -> torch.Tensor:
        """
        在图像上绘制调试信息
        返回:
        - debug_image: 绘制后的调试图像
        """
        # 确保至少有一个调试元素
        if boxes is None and masks is None and landmarks is None:
            return image

        # 创建绘图工具实例
        plot = Plot()

        # 处理图像、颜色、参数等不应该是 list 的输入
        # ComfyUI 图像格式为 (B, H, W, C) 或 (H, W, C)
        if isinstance(image, list):
            image = image[0]
        if isinstance(box_color, list):
            box_color = box_color[0]
        #if isinstance(box_width, list):
        #    box_width = box_width[0]
        #if isinstance(mask_color, list):
        #    mask_color = mask_color[0]
        if isinstance(mask_alpha, list):
            mask_alpha = mask_alpha[0]
        if isinstance(point_color, list):
            point_color = point_color[0]
        #if isinstance(point_radius, list):
        #    point_radius = point_radius[0]

        # 统一规范化图像
        norm = plot._normalize_image(image)

        # 首先绘制掩码（如果有）
        if masks is not None:
            image = plot.mask(image, masks,# color=mask_color, 
                            alpha=mask_alpha, 
                            norm=norm)

        # 绘制边界框（如果有）
        if boxes is not None:
            image = plot.box(image, boxes, color=box_color,# width=box_width, 
                            norm=norm)

        # 绘制关键点（如果有）
        if landmarks is not None:
            image = plot.landmark(image, landmarks, color=point_color,# radius=point_radius, 
                                norm=norm)

        return (image,)


class RgbaToRgb:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "rgba_image": ("IMAGE",),
                "threshold": ("FLOAT", {"default": 0.00005, "min": 0, "max": 1, "step": 0.00001},),
            },
        }

    RETURN_TYPES = ("IMAGE", )
    RETURN_NAMES = ("rgb_image", )

    FUNCTION = "apply"
    CATEGORY = category_global

    def apply(self, rgba_image, threshold):
        # 调用外部方法进行转换
        rgb_image = remove_alpha(rgba_image, threshold)
        return (rgb_image, )


import math
import torch.nn.functional as F
class ImageStitch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_image": ("IMAGE",),
                "stitch_image": ("IMAGE",),
                "start_x": ("INT", {"default": 0, "min": -MAX_RESOLUTION, "max": MAX_RESOLUTION, "step": 1}),  # 起点x坐标
                "start_y": ("INT", {"default": 0, "min": -MAX_RESOLUTION, "max": MAX_RESOLUTION, "step": 1}),  # 起点y坐标
                "end_x": ("INT", {"default": 576, "min": -MAX_RESOLUTION, "max": MAX_RESOLUTION, "step": 1}),  # 终点x坐标
                "end_y": ("INT", {"default": 768, "min": -MAX_RESOLUTION, "max": MAX_RESOLUTION, "step": 1}),  # 终点y坐标
                "offset_y": ("INT", {"default": 0, "min": -MAX_RESOLUTION, "max": MAX_RESOLUTION, "step": 1}),  # 平行偏移量
                "offset_x": ("INT", {"default": 0, "min": -MAX_RESOLUTION, "max": MAX_RESOLUTION, "step": 1}),  # 垂直偏移量
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE",)
    RETURN_NAMES = ("stitched_image", "rotated_image",)

    FUNCTION = "apply"
    CATEGORY =category_global

    def apply(self, base_image, stitch_image, start_x, start_y, end_x, end_y, offset_y, offset_x):
        logger.debug(f"base_image.shape: {base_image.shape}")
        logger.debug(f"stitch_image.shape: {stitch_image.shape}")

        # 计算方向向量
        x = offset_x * 1
        y = offset_y * 1
        direction_vector = torch.tensor([end_x - start_x, end_y - start_y], dtype=torch.float32)
        direction_vector = direction_vector / torch.norm(direction_vector)

        # 分别计算沿Y轴和X轴的偏移向量, 再合并整体偏移向量
        offset_vector_y = direction_vector * offset_y
        offset_vector_x = torch.tensor([-direction_vector[1], direction_vector[0]]) * offset_x
        offset_vector = offset_vector_y + offset_vector_x

        # 初始化 rotated_box的值
        rotated_x1 = 0
        rotated_y1 = 0
        rotated_x2 = stitch_image.shape[2]
        rotated_y2 = stitch_image.shape[1]
        # 计算对齐图像的新位置和旋转角度
        if not (start_x == end_x and end_y >= start_y):
            angle = math.atan2(end_x - start_x, end_y - start_y) * (180 / math.pi)
            logger.info(f"rotation angle: {angle}")

            # 旋转stitch_image
            rotated_image = rotate_and_resize(stitch_image, angle)
            original_box = box_from_image(stitch_image)
            x1, y1, x2, y2 = original_box
            original_corners = [[x1, y1],[x2,y1],[x2,y2],[x1,y2]]
            logger.debug(f"original_corners: {original_corners}")
            rotated_corners = get_rotated_corners(original_box, angle)
            rotated_x1 = min(p[0] for p in rotated_corners)
            rotated_x2 = max(p[0] for p in rotated_corners)
            rotated_y1 = min(p[1] for p in rotated_corners)
            rotated_y2 = max(p[1] for p in rotated_corners)
            logger.info(f"rotated_corners: {rotated_corners}")
        else:
            rotated_image = stitch_image
            rotated_corners = [0,0],[stitch_image.shape[2],0],[stitch_image.shape[2],stitch_image.shape[1]],[0,stitch_image.shape[1]]
            logger.info(f"No rotate corners: {rotated_corners}")

        logger.debug(f"rotated_image.shape: {rotated_image.shape}")

        # 计算对齐需要的x轴和y轴偏移量
        x_offset = start_x + int(offset_vector[0]) - rotated_corners[0][0]
        y_offset = start_y + int(offset_vector[1]) - rotated_corners[0][1]

        # 计算对齐后的 align_box ，使用rotated_image的实际尺寸来确定边界
        stitched_x1 = rotated_x1 + x_offset
        stitched_x2 = rotated_x2 + x_offset
        stitched_y1 = rotated_y1 + y_offset
        stitched_y2 = rotated_y2 + y_offset
        logger.debug(f"input offset_y, offset_x:, {y}, {x}")
        logger.debug(f"offset_vector:, {offset_vector}")
        logger.info(f"x_offset, y_offset:, {x_offset}, {y_offset}")
        logger.debug(f"stitched_box: {stitched_x1}, {stitched_y1}, {stitched_x2}, {stitched_y2}")

        # 创建新图像
        base_x1, base_y1 = 0, 0
        base_x2, base_y2 = base_image.shape[2], base_image.shape[1]
        new_x1 = min(base_x1, stitched_x1)
        new_y1 = min(base_y1, stitched_y1)
        new_x2 = max(base_x2, stitched_x2)
        new_y2 = max(base_y2, stitched_y2)
        logger.debug(f"new x1,y1,x2,y2: {new_x1}, {new_x2}, {new_y1}, {new_y2}")
        new_width = int(new_x2 - new_x1)
        new_height = int(new_y2 - new_y1)
        logger.debug("new_width, new_height:", new_x1,new_y1,new_x2,new_y2)

        new_image = torch.zeros((base_image.shape[0], new_height, new_width, base_image.shape[3]), dtype=base_image.dtype)
        logger.debug(f"new_image.shape: {new_image.shape}")

        # 将base_image放入新图像中
        base_offset_x = int(base_x1 - new_x1)
        base_offset_y = int(base_y1 - new_y1)
        new_image[:, base_offset_y:base_offset_y+base_image.shape[1], base_offset_x:base_offset_x+base_image.shape[2], :] = base_image

        # 转换torch.Tensor为NumPy数组，如果它们不是
        stitch_image_np = rotated_image.numpy() if isinstance(rotated_image, torch.Tensor) else rotated_image
        new_image_np = new_image.numpy() if isinstance(new_image, torch.Tensor) else new_image

        # 找到旋转后图像的非零像素位置
        non_zero_indices = np.nonzero(stitch_image_np)
        non_zero_batches, non_zero_rows, non_zero_cols, non_zero_channels = non_zero_indices

        # 计算从new_image的原点到rotated_image左上角的偏移量
        align_offset_x = stitched_x1 - new_x1
        align_offset_y = stitched_y1 - new_y1

        # 根据偏移量更新非零像素的位置
        new_non_zero_rows = non_zero_rows + align_offset_y
        new_non_zero_cols = non_zero_cols + align_offset_x

        # 检查边界，确保不越界
        max_valid_rows = new_image_np.shape[1]
        max_valid_cols = new_image_np.shape[2]
        logger.debug(f"Max valid rows: {max_valid_rows}")
        logger.debug(f"Max valid cols: {max_valid_cols}")
        logger.debug(f"New non-zero rows range: {new_non_zero_rows.min()}, {new_non_zero_rows.max()}")
        logger.debug(f"New non-zero cols range: {new_non_zero_cols.min()}, {new_non_zero_cols.max()}")
        if new_non_zero_rows.max() == max_valid_rows:
            new_non_zero_rows = new_non_zero_rows - 1
            logger.info(f"Out of range! Correcting New non-zero rows: {new_non_zero_rows.min()}, {new_non_zero_rows.max()}")
        if new_non_zero_cols.max() == max_valid_cols:
            new_non_zero_cols = new_non_zero_cols - 1
            logger.info(f"Out of range! Correcting New non_zero cols: {new_non_zero_cols.min()}, {new_non_zero_cols.max()}")
        # 确保没有索引越界
        assert (new_non_zero_rows >= 0).all() and (new_non_zero_rows < max_valid_rows).all(), "Row indices out of bounds"
        assert (new_non_zero_cols >= 0).all() and (new_non_zero_cols < max_valid_cols).all(), "Column indices out of bounds"

        # 使用有效的索引进行赋值
        valid_indices = (new_non_zero_rows >= 0) & (new_non_zero_rows < max_valid_rows) & \
                        (new_non_zero_cols >= 0) & (new_non_zero_cols < max_valid_cols)

        # 再次检查索引数组长度一致
        assert non_zero_batches.shape[0] == non_zero_rows.shape[0] == non_zero_cols.shape[0] == non_zero_channels.shape[0], "Index arrays do not match in length"

        # 使用有效的索引进行赋值
        new_image_np[non_zero_batches[valid_indices],
        new_non_zero_rows[valid_indices],
        new_non_zero_cols[valid_indices],
        non_zero_channels[valid_indices]] = stitch_image_np[non_zero_batches, non_zero_rows, non_zero_cols, non_zero_channels]

        # 转换回torch.Tensor，如果需要的话
        new_image_tensor = torch.from_numpy(new_image_np) if isinstance(new_image, torch.Tensor) else new_image

        return (new_image_tensor, rotated_image,)


class DenoisePrintGrid:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "denoise_method": (["fft", "nlm"],)
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("denoised_image",)
    FUNCTION = "denoise"
    CATEGORY = category_global

    def denoise(self, image, denoise_method):
        # 将输入的tensor格式图像转换为OpenCV格式图像
        opencv_image = (image.numpy()[0] * 255).astype(np.uint8)
        opencv_image = cv2.cvtColor(opencv_image, cv2.COLOR_RGB2BGR)

        if denoise_method == "fft":
            denoised_image = self.denoise_fft(opencv_image)
        elif denoise_method == "nlm":
            denoised_image = self.denoise_nlm(opencv_image)
        else:
            raise ValueError("Unknown denoise method")

        # 将处理后的OpenCV格式图像转换回tensor格式
        denoised_image = cv2.cvtColor(denoised_image, cv2.COLOR_BGR2RGB)
        denoised_image = denoised_image.astype(np.float32) / 255.0

        # 将numpy数组转换回bhwc形状的tensor格式
        denoised_image = torch.from_numpy(denoised_image).unsqueeze(0)

        return (denoised_image,)

    def denoise_fft(self, opencv_image):
        denoised_image = np.zeros_like(opencv_image)
        for i in range(opencv_image.shape[2]):
            channel = opencv_image[:, :, i]
            fft_image = np.fft.fft2(channel)
            fft_image_shifted = np.fft.fftshift(fft_image)
            magnitude_spectrum = 20 * np.log(np.abs(fft_image_shifted))
            
            # 基于图像内容的自适应阈值
            localc_mean = cv2.blur(magnitude_spectrum, (15, 15))
            localc_std = cv2.blur(np.abs(magnitude_spectrum - localc_mean), (15, 15))
            threshold = localc_mean + 1.5 * localc_std
            
            fft_image_shifted[magnitude_spectrum < threshold] = 0
            
            fft_image_filtered = np.fft.ifftshift(fft_image_shifted)
            filtered_channel = np.fft.ifft2(fft_image_filtered).real
            filtered_channel = np.clip(filtered_channel, 0, 255).astype(np.uint8)
            denoised_image[:, :, i] = filtered_channel
        return denoised_image

    def denoise_nlm(self, opencv_image):
        denoised_image = np.zeros_like(opencv_image)
        for i in range(opencv_image.shape[2]):
            channel = opencv_image[:, :, i]
            denoised_channel = cv2.fastNlMeansDenoising(channel, None, h=10, templateWindowSize=7, searchWindowSize=21)
            denoised_image[:, :, i] = denoised_channel
        return denoised_image


class PSBlender:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_image": ("IMAGE",),
                "attach_image": ("IMAGE",),
                "blend_method": (["normal", "multiply", "screen", "overlay", "soft_light", "hard_light", "difference", "exclusion",
                                  "darken", "color_dodge", "linear_dodge", "lighten", "color_burn", "linear_burn", "darker_color", "lighter_color",
                                  "vivid_light", "linear_light", "pin_light", "hard_mix", "subtract", "divide",
                                  "hue", "saturation", "color", "luminosity"],)
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("blended_image",)
    FUNCTION = "ps_blend"
    CATEGORY = category_global  # 使用全局统一赋值的变量

    def ps_blend(self, base_image, attach_image, blend_method):
        base_image = (base_image.numpy()[0] * 255).astype(np.uint8)
        attach_image = (attach_image.numpy()[0] * 255).astype(np.uint8)

        # 取两者的最小并集作为统一的形状
        base_height, base_width = base_image.shape[:2]
        attach_height, attach_width = attach_image.shape[:2]
        height = max(base_height, attach_height)
        width = max(base_width, attach_width)

        # 创建黑色填充图像
        black_image = np.zeros((height, width, 3), dtype=np.uint8)

        # 将base_image和attach_image填充到黑色图像中
        black_image[:base_height, :base_width] = base_image
        base_image = black_image

        black_image = np.zeros((height, width, 3), dtype=np.uint8)
        black_image[:attach_height, :attach_width] = attach_image
        attach_image = black_image

        # 将图像从RGB颜色空间转换为BGR颜色空间，并将图像数据类型从整数类型转换为浮点类型
        base_image = cv2.cvtColor(base_image, cv2.COLOR_RGB2BGR)
        attach_image = cv2.cvtColor(attach_image, cv2.COLOR_RGB2BGR)

        base_image = base_image.astype(float)
        attach_image = attach_image.astype(float)

        if blend_method == 'normal':
            blended_image = attach_image
        elif blend_method == 'multiply':
            blended_image = base_image * attach_image / 255.0
        elif blend_method == 'screen':
            blended_image = 255 - (255 - base_image) * (255 - attach_image) / 255.0
        elif blend_method == 'overlay':
            blended_image = np.where(base_image < 128, 
                                     2 * base_image * attach_image / 255.0, 
                                     255 - 2 * (255 - base_image) * (255 - attach_image) / 255.0)
        elif blend_method == 'soft_light':
            blended_image = np.where(attach_image < 128, 
                                     base_image - (255 - 2 * attach_image) * base_image * (255 - base_image) / (255.0 * 255), 
                                     base_image + (2 * attach_image - 255) * (np.sqrt(base_image / 255.0) * 255 - base_image) / 255.0)
        elif blend_method == 'hard_light':
            blended_image = np.where(attach_image < 128, 
                                     2 * base_image * attach_image / 255.0, 
                                     255 - 2 * (255 - base_image) * (255 - attach_image) / 255.0)
        elif blend_method == 'difference':
            blended_image = np.abs(base_image - attach_image)
        elif blend_method == 'exclusion':
            blended_image = base_image + attach_image - 2 * base_image * attach_image / 255.0
        elif blend_method == 'darken':
            blended_image = np.minimum(base_image, attach_image)
        elif blend_method == 'color_dodge':
            blended_image = np.where(attach_image == 255, 255, np.minimum(255, base_image / (255 - attach_image)))
        elif blend_method == 'linear_dodge':
            blended_image = np.minimum(255, base_image + attach_image)
        elif blend_method == 'lighten':
            blended_image = np.maximum(base_image, attach_image)
        elif blend_method == 'color_burn':
            blended_image = np.where(attach_image == 0, 0, np.maximum(0, 255 - (255 - base_image) / attach_image * 255))
        elif blend_method == 'linear_burn':
            blended_image = np.maximum(0, base_image + attach_image - 255)
        elif blend_method == 'darker_color':
            base_luminance = np.sum(base_image, axis=2) / 3
            attach_luminance = np.sum(attach_image, axis=2) / 3
            # 扩展luminance到三通道
            base_luminance = np.expand_dims(base_luminance, axis=2).repeat(3, axis=2)
            attach_luminance = np.expand_dims(attach_luminance, axis=2).repeat(3, axis=2)
            blended_image = np.where(base_luminance < attach_luminance, base_image, attach_image)
        elif blend_method == 'lighter_color':
            base_luminance = np.sum(base_image, axis=2) / 3
            attach_luminance = np.sum(attach_image, axis=2) / 3
            # 扩展luminance到三通道
            base_luminance = np.expand_dims(base_luminance, axis=2).repeat(3, axis=2)
            attach_luminance = np.expand_dims(attach_luminance, axis=2).repeat(3, axis=2)
            blended_image = np.where(base_luminance > attach_luminance, base_image, attach_image)
        elif blend_method == 'vivid_light':
            blended_image = self.vivid_light(base_image, attach_image)
        elif blend_method == 'linear_light':
            blended_image = np.clip(base_image + 2 * attach_image - 255, 0, 255)
        elif blend_method == 'pin_light':
            blended_image = np.where(attach_image < 128, 
                                     np.minimum(base_image, 2 * attach_image), 
                                     np.maximum(base_image, 2 * attach_image - 255))
        elif blend_method == 'hard_mix':
            blended_image = np.where(self.vivid_light(base_image, attach_image) < 128, 0, 255)
        elif blend_method == 'subtract':
            blended_image = np.maximum(0, base_image - attach_image)
        elif blend_method == 'divide':
            blended_image = np.minimum(255, base_image / attach_image * 255)
        elif blend_method == 'hue':
            base_hsv = cv2.cvtColor(base_image.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(float)
            attach_hsv = cv2.cvtColor(attach_image.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(float)
            base_hsv[:, :, 0] = attach_hsv[:, :, 0]
            blended_image = cv2.cvtColor(base_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        elif blend_method == 'saturation':
            base_hsv = cv2.cvtColor(base_image.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(float)
            attach_hsv = cv2.cvtColor(attach_image.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(float)
            base_hsv[:, :, 1] = attach_hsv[:, :, 1]
            blended_image = cv2.cvtColor(base_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        elif blend_method == 'color':
            base_hsv = cv2.cvtColor(base_image.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(float)
            attach_hsv = cv2.cvtColor(attach_image.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(float)
            base_hsv[:, :, 0] = attach_hsv[:, :, 0]
            base_hsv[:, :, 1] = attach_hsv[:, :, 1]
            blended_image = cv2.cvtColor(base_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        elif blend_method == 'luminosity':
            base_hsv = cv2.cvtColor(base_image.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(float)
            attach_hsv = cv2.cvtColor(attach_image.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(float)
            base_hsv[:, :, 2] = attach_hsv[:, :, 2]
            blended_image = cv2.cvtColor(base_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        else:
            raise ValueError("Unsupported blend mode")

        blended_image = np.clip(blended_image, 0, 255).astype(np.uint8)
        blended_image = cv2.cvtColor(blended_image, cv2.COLOR_BGR2RGB)
        blended_image = blended_image.astype(np.float32) / 255.0
        blended_image = torch.from_numpy(blended_image).unsqueeze(0)

        return (blended_image,)

    def vivid_light(self, base_image, attach_image):
        return np.where(attach_image < 128, 
                        np.maximum(0, 255 - (255 - base_image) / (2 * attach_image) * 255), 
                        np.minimum(255, base_image / (2 * (255 - attach_image))))


from .utils.filter_utils import *
class FilterCV2:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "effect_type": (["watercolor", "oilpainting", "comic", "cartoon", "sketch", "vintage", "light_shadow", "color_enhance", "emboss", "mosaic", "vignette", "fisheye", "negetive", "pop_art", "old_movie", "stereo", "crystal", "light_shadow_separation", "color_separation", "gaussian_blur_bg", "illusion", "infrared", "dehaze"],),
                "weight": ("FLOAT", {"default": 1.0, "min": 0, "max": 2, "step": 0.1},),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("filtered_image",)
    
    FUNCTION = "apply_filter"
    CATEGORY = category_global

    def apply_filter(self, image, effect_type, weight=1.0):
        image = FormatImage.to_np(image, "bhwc", np.uint8)
        
        if effect_type == 'watercolor':
            img = apply_watercolor(image, weight)
        elif effect_type == 'oilpainting':
            img = apply_oilpainting(image, weight)
        elif effect_type == 'comic':
            img = apply_comic(image, weight)
        elif effect_type == 'cartoon':
            img = apply_cartoon(image, weight)
        elif effect_type == 'sketch':
            img = apply_sketch(image, weight)
        elif effect_type == 'vintage':
            img = apply_vintage(image, weight)
        elif effect_type == 'light_shadow':
            img = apply_light_shadow(image, weight)
        elif effect_type == 'color_enhance':
            img = apply_color_enhance(image, weight)
        elif effect_type == 'emboss':
            img = apply_emboss(image, weight)
        elif effect_type == 'mosaic':
            img = apply_mosaic(image, weight)
        elif effect_type == 'vignette':
            img = apply_vignette(image, weight)
        elif effect_type == 'fisheye':
            img = apply_fisheye(image, weight)
        elif effect_type == 'negetive':
            img = apply_negative(image, weight)
        elif effect_type == 'pop_art':
            img = apply_pop_art(image, weight)
        elif effect_type == 'old_movie':
            img = apply_old_movie(image, weight)
        elif effect_type == 'stereo':
            img = apply_stereo(image, weight)
        elif effect_type == 'crystal':
            img = apply_crystal(image, weight)
        elif effect_type == 'light_shadow_separation':
            img = apply_light_shadow_separation(image, weight)
        elif effect_type == 'color_separation':
            img = apply_color_separation(image, weight)
        elif effect_type == 'gaussian_blur_bg':
            img = apply_gaussian_blur_background(image, weight)
        elif effect_type == 'illusion':
            img = apply_illusion(image, weight)
        elif effect_type == 'infrared':
            img = apply_infrared(image, weight)
        elif effect_type == 'dehaze':
            img = apply_dehaze(image, weight)
        else:
            raise ValueError(f"Unknown effect type: {effect_type}")

        return FormatImage.to_torch(img, "bhwc", torch.float32),

class FilterEffects:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "effect_type": (["bw", "retro", "lomo", "hdr", "japanese", "movie", "sketch", "watercolor", "neon", "film", "gaussian_blur", "comic", "night", "food", "portrait", "motion", "spring", "winter"],),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("filtered_image",)
    
    FUNCTION = "apply_filter"
    CATEGORY = category_global

    def apply_filter(self, image, effect_type):
    
        filter_functions = {
            "bw": apply_bw_filter,
            "retro": apply_retro_filter,
            "lomo": apply_lomo_filter,
            "hdr": apply_hdr_filter,
            "japanese": apply_japanese_filter,
            "movie": apply_movie_filter,
            "sketch": apply_sketch_filter,
            "watercolor": apply_watercolor_filter,
            "neon": apply_neon_filter,
            "film": apply_film_filter,
            "gaussian_blur": apply_blur_filter,
            "comic": apply_comic_filter,
            "night": apply_night_filter,
            "food": apply_food_filter,
            "portrait": apply_portrait_filter,
            "motion": apply_motion_filter,
            "spring": apply_spring_filter,
            "winter": apply_winter_filter,
        }
        
        if effect_type not in filter_functions:
            raise ValueError(f"Unsupported filter type: {effect_type}")
        
        filter_function = filter_functions[effect_type]
        image = image.clone()
        for i,img in enumerate(image):
            img = tensor_to_pil(image[i].unsqueeze(0))
            filter_function(img)
            image[i] = FormatImage.to_torch(img, "bhwc", torch.float32)

        return (image,)


class ImageBatch2List:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    OUTPUT_IS_LIST = (True,)
    
    FUNCTION = "apply"
    CATEGORY = category_global
    
    def apply(self, image):
        logger.debug(f"Batch2List image.shape: {image.shape}")
        #image_list = [torch.unsqueeze(i, dim=0) for i in image]  # list中的每张图像形状仍然是4维的(1,h,w,c)
        image_list = image_batch_to_list(image)
        logger.debug(f"ImageBatch2List length: {len(image_list)}, {image_list[0].shape=}")
        return (image_list,)


class ImageList2Batch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_list": ("IMAGE",),
                "resize_by": (["index", "resolution", "side"], {}),
            },
        }

    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("batch_image", "resize_ratio")
    INPUT_IS_LIST = True

    FUNCTION = "apply"
    CATEGORY = category_global

    def apply(self, image_list, resize_by):
        """
        将图像列表转换为批次张量。
        
        参数:
            image_list (list): 包含 PIL 图像、numpy 数组或 torch 张量的列表。
            resize_by (str): 缩放方式，可以是 "index"、"resolution" 或 "side"。
        
        返回:
            torch.Tensor: 形状为 (B, H, W, C) 的批次张量。
        """
        # 如果列表长度为1，则直接格式化并返回
        if len(image_list) <= 1:
            return (FormatImage.to_torch(image_list[0]),)

        # 初始化最大高度和宽度
        max_height, max_width = 0, 0
        max_area = 0
        max_area_width, max_area_height = 0, 0
        # 记录每张图片的高度和宽度，并初始化目标高度和宽度
        images_shape = []
        target_height, target_width = 0, 0
        
        # 处理列表中的每个图像，并确定最大高度和宽度
        processed_images = []
        for img in image_list:
            img = FormatImage.to_torch(img)
            img_height, img_width = img.shape[1:3]
            images_shape.append((img_height, img_width))

            # 更新最大高度和宽度
            max_height = max(max_height, img_height)
            max_width = max(max_width, img_width)

            # 更新最大面积及其对应的宽度和高度
            area = img_height * img_width
            if area > max_area:
                max_area = area
                max_area_width, max_area_height = img_width, img_height

            processed_images.append(img)

        # 根据 resize_by 的值确定缩放的目标尺寸
        if resize_by[0] == "index":
            target_width, target_height = processed_images[0].shape[2], processed_images[0].shape[1]
        elif resize_by[0] == "resolution":
            target_width, target_height = max_area_width, max_area_height
        elif resize_by[0] == "side":
            target_width, target_height = max_width, max_height

        # 调用 image_list_to_batch 函数进行处理
        batch = image_list_to_batch(processed_images, target_size=(target_width, target_height))
        # 根据 images_shape 列表计算每张图像的缩放比例
        resize_ratio = torch.tensor([min(target_width / img_width, target_height / img_height) for img_width, img_height in images_shape])
        
        return (batch, resize_ratio,)


class ImageToNp:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image_np",)
    FUNCTION = "apply"
    CATEGORY = category_global

    def apply(self, image):
        return (FormatImage.to_np(image,),)
    

from .utils.color_space import rgb_base, rgb_90

class DrawCoordinate:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "coordinate": ("COORD",),  # 形状为 (n, 2) 或 (n, 3) 的坐标
                "color": (list(rgb_base.keys()),),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("drawn_image",)
    FUNCTION = "draw"
    CATEGORY = category_global

    def draw(self, image, coordinate, color=None):
        logger.debug(f"DrawPoint Image Shape: {image.shape}, Coordinate: {coordinate}")

        if color is None:
            color = next(iter(rgb_base))  # 默认使用 rgb_base 字典的第一个颜色的键名

        drawn_image = image.clone()

        plot = Plot()
        drawn_image = plot.point(drawn_image, coordinate, rgb_base[color])
        logger.debug(f"DrawPoint drawn_image Shape: {drawn_image.shape}")
        return (drawn_image,)


class DrawLandmark:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "landmarks": ("KEYPOINT",),  # 形状为 (n, m, 2) 或 (n, m, 3) 的坐标
                "index": ("INT", {"default": 0, "min": 0, "max": 1000, "step": 1}),
                "color": (list(rgb_base.keys()),),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("drawn_image",)
    FUNCTION = "draw"
    CATEGORY = category_global

    def draw(self, image, landmarks, index=None, color=None):
        logger.debug(f"DrawPoint Image Shape: {image.shape}, Keypoints: {landmarks.shape}")

        # 将 (n, m, 2) 或 (n, m, 3) 形状的 keypoints 平铺成 (n*m, 2) 或 (n*m, 3) 形状
        n, m, d = landmarks.shape
        flattened_keypoints = landmarks.view(n * m, d)

        if color is None:
            color = next(iter(rgb_base))  # 默认使用 rgb_base 字典的第一个颜色的键名

        # 克隆图像以避免修改原始图像
        drawn_image = image.clone()

        # 调用外部方法 绘制点
        plot = Plot()
        drawn_image = plot.point(drawn_image, flattened_keypoints, rgb_base[color])
        from .predict.face_align import draw_feature
        drawn_image = draw_feature(drawn_image, landmarks)

        # 根据index参数判断是否重新绘制特定索引的点
        if index is not None and isinstance(index, int) and 0 <= index < m:
            # 获取对应索引的关键点，需要将其形状调整回 (n, d)
            specific_keypoints = landmarks[:, index, :].contiguous().view(-1, d)
            # 使用 (0, 1.0, 1.0) 青色重新绘制这些点
            drawn_image = plot.point(drawn_image, specific_keypoints, (0, 1.0, 1.0))

        logger.debug(f"DrawPoint drawn_image Shape: {drawn_image.shape}")
        return (drawn_image,)


class DrawBox:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "box": ("BOX",)
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("drawn_image",)
    FUNCTION = "draw"
    CATEGORY = category_global

    def draw(self, image, box):
        drawn_image = image.clone()
        draw_weith = int((drawn_image.shape[1] * drawn_image.shape[2]) / (384 ** 2))
        print(f"DrawBox Image Shape: {image.shape}, Box Shape: {box.shape}, Box: {box}, Draw Weith: {draw_weith}")
        # 如果图像的维度和框的维度不一致，则只在第一个 batch 上绘制所有框
        plot = Plot()
        if image.shape[0] != box.shape[0]:
            drawn_image = plot.box(drawn_image, box)
        else:
            for b in range(drawn_image.shape[0]):
                drawn_image[b] = plot.box(drawn_image[b].unsqueeze(0), box[b].unsqueeze(0), (1.0, 0, 0), draw_weith)[0]

        logger.debug(f"DrawBox drawn_image Shape: {drawn_image.shape}")
        return (drawn_image,)

    
class UpscaleByOnnx:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "upscale_onnx": ("UPSCALE",{}),
                "image": ("IMAGE",),
            },
        }
    
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)    
    FUNCTION = "run"
    CATEGORY = category_global

    # source_embedding: 人脸特征向量 (1, 512)
    # target_image: 目标图像 tensor image
    # target_face_kps: 目标人脸关键点 (5, 2)
    def run(self, upscale_onnx, image):
    # def run(self, inswpper, target_image, target_face, source_face,):
        # print("*****",source_embedding.shape)

        upscaled_image = upscale_onnx.get(image)
        # print("*****",target_face_kps.shape)
        # upis = []
        # for i in range(image_np.shape[0]):
        #    upi = upscale_onnx.enhance(i)
        #    upis.append(upi)
        # upscaled_image_np = np.concatenate(upis, axis=0)
        # upscaled_image = FormatImage.to_torch(upscaled_image_np, "bhwc", torch.float32)

        return upscaled_image,


class ApplyMask:
    """
    将掩码应用于输入图像，生成带有人脸掩码的图像。
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
            },
            "optional": {},
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = category_global

    def apply(self, image, mask):
        device = image.device
        channels = image.shape[-1]
        # 扩展掩码维度以匹配图像维度
        if mask.ndim == 2:
            expanded_mask = mask[None, :, :, None]
        elif mask.ndim == 3:
            expanded_mask = mask[..., None]

        return (image.to(device) * expanded_mask.to(device),)
    

class SimpleImageOverlay:
    """
    将掩码图像叠加到输入图像上。
    """
    def __init__(self):
        self.name = __class__.__name__

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_image": ("IMAGE",),
                "overlay_image": ("IMAGE",),
                "threshold": ("FLOAT", {"default": 0.05, "min": 0, "max": 1, "step": 0.01}),
            },
            "optional": {
                "mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE","MASK")
    RETURN_NAMES = ("image","mask")
    FUNCTION = "apply"
    CATEGORY = category_global

    def apply(self, base_image, overlay_image, threshold=0.05, mask=None):
        if mask is not None:
            # 确保维度匹配
            logger.debug(f"{self.name} base_image.shape: {base_image.shape}, overlay_image shape: {overlay_image.shape}, mask shape: {mask.shape}")
            assert base_image.shape[0] == overlay_image.shape[0] == mask.shape[0], "批次数不一致"
            assert base_image.shape[1] == overlay_image.shape[1] == mask.shape[1], "高度不一致"
            assert base_image.shape[2] == overlay_image.shape[2] == mask.shape[2], "宽度不一致"
            assert base_image.shape[3] == overlay_image.shape[3], "通道数不一致"

            channels = overlay_image.shape[3]
            device = torch.device("cpu")
            # 扩展掩码维度以匹配图像维度
            expanded_mask = mask.unsqueeze(3).repeat(1, 1, 1, channels).to(device)
            overlay_image = overlay_image.to(device) * expanded_mask
            base_image = base_image.to(device) * (1 - expanded_mask)
            return (base_image + overlay_image, mask,)
        else:
            logger.debug(f"{self.name} base_image.shape: {base_image.shape}, overlay_image shape: {overlay_image.shape}")
            assert base_image.shape[0] == overlay_image.shape[0], "批次数不一致"
            assert base_image.shape[1] == overlay_image.shape[1], "高度不一致"
            assert base_image.shape[2] == overlay_image.shape[2], "宽度不一致"
            assert base_image.shape[3] == overlay_image.shape[3], "通道数不一致"
            # 创建一个新的图像，初始化为base_image
            new_image = base_image.clone()
            overlay_mask = (overlay_image > threshold).any(dim=3).float()
            new_image[overlay_image > threshold] = overlay_image[overlay_image > threshold]
            logger.debug(f"{self.name} overlay_mask shape: {overlay_mask.shape}")
            return (new_image, overlay_mask,)


class RemoveBG:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "rembg_model": ("REMBG",{}),
                "image": ("IMAGE",),
                "alpha_threshold":("FLOAT", {"default": 0.2, "min": 0, "max": 1, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("alpha_channel_image",)
    FUNCTION = "run"
    CATEGORY = category_global

    def run(self, rembg_model, image, alpha_threshold):
        b,h,w = image.shape[:3]
        ih,iw = rembg_model.input_size[:2]
        if (h,w) != rembg_model.input_size:
            input_image = OpsResize.just_resize(image.clone(),iw,ih,)
        else:
            input_image = image.clone()

        image_np, = rembg_model.prepare_inputs(image)
        input_image_np, = rembg_model.prepare_inputs(input_image)

        images=[]
        for i,img_np in enumerate(input_image_np):
            mask = rembg_model.remove_bg(img_np)
            if (h,w) != rembg_model.input_size:
                mask = OpsResize.just_resize(np.expand_dims(mask,axis=0),w,h)
                print(f"RemoveBG mask shape: {mask.shape}")
            print(f"RemoveBG image_np shape: {image_np[i].shape}")
            img = rembg_model.clip_image_by_mask(image_np[i][None,...], mask[0][0], alpha_threshold)
            images.append(img)

        final_image = torch.from_numpy(np.array(images))

        return final_image,


class PasteTobox:
    def __init__(self):
        self.name = self.__class__.__name__

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "fg_image": ("IMAGE",),
                "bg_image": ("IMAGE",),
                "box": ("BOX",),
                "threshold": ("FLOAT", {"default": 0.004, "min": 0.0, "max": 1.0, "step": 0.004}),
                "mode": (["normal", "2nd_exposure"],),
            },
            "optional": {
                "fg_mask": ("MASK",),
            }
        }
    
    RETURN_TYPES = ("IMAGE", "MASK")

    FUNCTION = "run"
    CATEGORY = category_global

    def run(self, fg_image, bg_image, box, threshold, mode, fg_mask=None):
        """
        将前景图像按照给定的框更新到背景图像上。

        参数：
        fg_image (torch.Tensor): 前景图像，形状为 (b, h, w, c) 的float32 型 torch 张量。
        bg_image (torch.Tensor): 背景图像，形状为 (b, h, w, c) 的float32 型 torch 张量。
        box (torch.Tensor): 框的坐标，形状为 (b, 4) 的 float32 型 torch 张量，表示为 [x1, y1, x2, y2]。
        threshold (float): 阈值，用于确定判定非零像素值。
        mode (str): 模式，可以是 "normal" 或 "second_exposure"。
        fg_mask (torch.Tensor, optional): 前景掩码，形状为 (b, h, w) 的 float32 型 torch 张量。默认为 None。

        返回：
        pasted_image (torch.Tensor): 更新后的图像，形状为 (b, h, w, c) 的float32 型 torch 张量。
        pasted_mask (torch.Tensor): 更新后的掩码，形状为 (b, h, w) 的float32 型 torch 张量。
        """
        # 如果 fg_image 的通道数为 4（BHWC 末维），则提取 alpha 通道为 fg_mask
        if fg_image.ndim == 4 and fg_image.shape[-1] == 4:
            fg_mask = fg_image[..., 3]
            fg_image = fg_image[..., :3]

        # 如果fg_image和bg_image之一的batch为1，另一个不为1，则将其中为1的batch扩展为另一个的batch大小
        if fg_image.shape[0] == 1 and bg_image.shape[0] != 1:
            fg_image = fg_image.repeat(bg_image.shape[0], 1, 1, 1)
        elif fg_image.shape[0] != 1 and bg_image.shape[0] == 1:
            bg_image = bg_image.repeat(fg_image.shape[0], 1, 1, 1)
        # 否则如果两者batch不相等，计算两者batch大小中的最小值，并截取fg_image和bg_image的前min_batch个元素
        elif fg_image.shape[0] != bg_image.shape[0]:
            logger.warning("fg_image and bg_image must have the same batch size. Setting batch size to the minimum of the two.")
            min_batch = min(fg_image.shape[0], bg_image.shape[0])
            fg_image = fg_image[:min_batch]
            bg_image = bg_image[:min_batch]

        batch_size, height, width, channale = bg_image.shape

        # 如果box的shape为1，或小于batch_size，则将box[0]扩展为batch_size
        logger.warning(f"box shape: {box.shape}, batch_size: {batch_size}.")
        if box.shape[0] == 1 or box.shape[0] < batch_size:
            box = box[0][None, ...].repeat(batch_size, 1)
        # 如果box的shape大于batch_size，则截取box的前batch_size个元素
        elif box.shape[0] > batch_size:
            box = box[:batch_size]

        box = box_into_shape(box, bg_image.shape[1:3]).to(torch.int32)  # 确保 box 在 bg_image 的范围内

        # 如果 fg_mask 不为空
        if fg_mask is not None:
            # 如果 fg_mask 的 batch 大小为 1，则扩展为 fg_image 的 batch 大小
            if fg_mask.shape[0] == 1 or fg_mask.shape[0] < batch_size:
                fg_mask = fg_mask.repeat(fg_image.shape[0], 1, 1)
            # 如果 fg_mask 的 batch 大于 batch_size，则截取 fg_mask 的前 fg_image 的 batch 大小个元素
            elif fg_mask.shape[0] > batch_size:
                fg_mask = fg_mask[:batch_size]

        final_image = bg_image.clone()  # 克隆一个与 bg_image 完全相同的 (b, h, w, c) 形状的图像张量
        final_mask = torch.zeros(final_image.shape[:3], dtype=torch.float32)  # 创建一个与 final_image 相同 (b,h,w) 形状的全零掩码张量
        # P3 分组批量对齐：按 (w, h) 对帧分组，组内一次整批 align_topleft + 整批阈值化，
        # 结果按原始下标回填；逐帧合成段仍按 i 升序执行，语义与逐帧对齐一致。
        # align_topleft 仅做裁剪 + F.pad（无插值），整批与逐帧结果逐位相等。
        # 小尺寸歧义回退（按侧全局预判、按组执行）：fg 高与 mask 宽是 batch
        # 张量的全局维度，同一侧所有 (w, h) 组共享同一歧义结论。判据取自
        # 上述 :1568 归一化支路之后的 fg_image / fg_mask —— 即对齐阶段真正
        # 看到的张量。整批 BHWC 的 shape[1] 是高度、整批 BHW 的 shape[-1]
        # 是宽度，落入 {1, 3, 4} 时 _prepare 的通道启发式会误判形态
        # （静默返回错形、不抛错），故该侧整体回退逐帧 align_topleft；
        # 安全侧仍按 (w, h) 分组整批。mask 缺失时只判 fg 侧。
        fg_ambiguous = fg_image.shape[1] in (1, 3, 4)
        mask_ambiguous = fg_mask is not None and fg_mask.shape[-1] in (1, 3, 4)
        groups = {}
        for i in range(batch_size):
            w, h = int(box[i, 2] - box[i, 0]), int(box[i, 3] - box[i, 1])
            groups.setdefault((w, h), []).append(i)
        aligned_fg = [None] * batch_size
        fg_threshold = [None] * batch_size
        for (w, h), indices in groups.items():
            if fg_ambiguous:
                for i in indices:
                    aligned_i = OpsResize.align_topleft(fg_image[i], w, h)
                    aligned_fg[i] = aligned_i
                    fg_threshold[i] = (torch.mean(aligned_i, dim=-1) >= threshold).to(torch.float32)
            else:
                aligned_group = OpsResize.align_topleft(fg_image[indices], w, h)
                threshold_group = (torch.mean(aligned_group, dim=-1) >= threshold).to(torch.float32)
                for pos, i in enumerate(indices):
                    aligned_fg[i] = aligned_group[pos]
                    fg_threshold[i] = threshold_group[pos]
        aligned_mask = [None] * batch_size if fg_mask is not None else None
        if fg_mask is not None:
            for (w, h), indices in groups.items():
                if mask_ambiguous:
                    for i in indices:
                        aligned_mask[i] = OpsResize.align_topleft(fg_mask[i], w, h)
                else:
                    mask_group = OpsResize.align_topleft(fg_mask[indices], w, h)
                    for pos, i in enumerate(indices):
                        aligned_mask[i] = mask_group[pos]
        for i in range(batch_size):
            # 取预计算的对齐结果与阈值化结果（按原始下标回填）
            fg_i = aligned_fg[i]
            fg_im = fg_threshold[i]
            # 如果 fg_mask 不为空
            if fg_mask is not None:
                fg_m = aligned_mask[i]
                final_mask[i][box[i, 1]:box[i, 3], box[i, 0]:box[i, 2]] = fg_m  # 使用原始 fg_mask[i] 的值填充 final_mask[i] 的对应区域
                # 取 fg_m 和 fg_im 的交集部分
                fg_m = (fg_m * fg_im)[..., None]  # 增加一个 channel 维度，生成 (h, w, 1) 形状的浮点型张量
            else:
                final_mask[i][box[i, 1]:box[i, 3], box[i, 0]:box[i, 2]] = fg_im  # 使用 fg_im 的值填充 final_mask[i] 的对应区域
                fg_m = fg_im[..., None]  # 增加一个 channel 维度，生成 (h, w, 1) 形状的浮点型张量

            # 根据 mode 参数，选择不同的更新方式
            if "2nd" in mode:
                ge = final_image[i][box[i, 1]:box[i, 3], box[i, 0]:box[i, 2]] * (1 - fg_i) + fg_i  # 这个效果类似二次曝光。
            else:
                # 将 final_image 的 box 切片区域与 (1 - fg_m) 相乘，将 fg_image 与 fg_m 相乘，然后两者相加的值为需要更新的数据
                ge = final_image[i][box[i, 1]:box[i, 3], box[i, 0]:box[i, 2]] * (1 - fg_m) + fg_i * fg_m

            # 将 final_image 的 box 切片区域更新为 ge
            final_image[i][box[i, 1]:box[i, 3], box[i, 0]:box[i, 2]] = ge

        return final_image, final_mask


class ResizeToSquare:
    def __init__(self):
        self.name = self.__class__.__name__
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "contain": ("BOOL", {"default": True,},),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = category_global

    def run(self, image, contain=True):
        """
        将图像调整为正方形。
        """
        _, h, w, _ = image.shape
        if h == w:
            return image
        else:
            max_size = max(h, w)
            image = OpsResize.align_center(image, max_size, max_size)
            return image,


# 边界框相关方法
def box_overflow(box, ref_shape):
    """
    计算当目标形状与参考形状对齐时，目标形状相对于参考形状的溢出值。
    
    参数:
    - box: torch.Tensor of shape (b, 4)，目标形状的新边界框 (x1, y1, x2, y2)
    - ref_shape: tuple(int, int)，参考形状的尺寸 (height, width)

    返回:
    - overflow: torch.Tensor of shape (b, 4)，溢出值 (overflow_x1, overflow_y1, overflow_x2, overflow_y2)
      如果没有溢出，则对应位置返回0
    """
    # 参考形状的完整边界框
    device = box.device
    ref_x1 = torch.zeros((1, 1), dtype=torch.float32, device=device)
    ref_y1 = torch.zeros((1, 1), dtype=torch.float32, device=device)
    ref_x2 = torch.tensor(ref_shape[1], dtype=torch.float32, device=device).view(1, 1)
    ref_y2 = torch.tensor(ref_shape[0], dtype=torch.float32, device=device).view(1, 1)

    # 广播ref_x1, ref_y1, ref_x2, ref_y2以匹配box的形状
    ref_x1 = ref_x1.expand_as(box[:, 0:1])
    ref_y1 = ref_y1.expand_as(box[:, 1:2])
    ref_x2 = ref_x2.expand_as(box[:, 2:3])
    ref_y2 = ref_y2.expand_as(box[:, 3:4])

    # 计算溢出值
    overflow_x1 = torch.clamp(ref_x1 - box[:, 0:1], min=0)
    overflow_y1 = torch.clamp(ref_y1 - box[:, 1:2], min=0)
    overflow_x2 = torch.clamp(box[:, 2:3] - ref_x2, min=0)
    overflow_y2 = torch.clamp(box[:, 3:4] - ref_y2, min=0)

    # 合并溢出值为一个张量
    overflow = torch.cat([overflow_x1, overflow_y1, overflow_x2, overflow_y2], dim=1)

    return overflow.to(dtype=torch.float32)

def paste_to_box(image, box, shape):
    """
    将 hwc 形状的 image 或 hw 形状的 mask 按照 box 标记区域放入形状 (H, W) 的图像空间中，并返回结果。

    参数：
    image (np.ndarray | torch.Tensor): 输入图像或掩码，形状为 (h, w, c) 或 (h, w)。
    box (np.ndarray | torch.Tensor): 边界框，形状为 (4,)，表示为 (x_min, y_min, x_max, y_max)。
    shape (tuple): 目标图像空间的形状 (H, W)。

    返回：
    stitched_image (np.ndarray | torch.Tensor): 放置后的图像或掩码，形状为 (H, W, C) 或 (H, W)。
    """
    # 判定图像合法性，并获取输入图像的形状和类型
    if not isinstance(image, (np.ndarray, torch.Tensor)):
        raise TypeError("Input image must be a NumPy array or PyTorch Tensor.")
    if not isinstance(box, (np.ndarray, torch.Tensor)):
        raise TypeError("Input box must be a NumPy array or PyTorch Tensor.")
    
    logger.debug(f"paste_to_box INPUT args of image shape: {image.shape}, box: {box}, shape: {shape}")
    
    if len(image.shape) == 2:
        H_in, W_in = image.shape
        C = 1
    elif len(image.shape) == 3:
        H_in, W_in, C = image.shape
    else:
        raise ValueError("Input image must be of shape (h, w) or (h, w, c).")

    # 创建目标图像空间
    if isinstance(image, np.ndarray):
        stitched_image = np.zeros((shape[0], shape[1], C), dtype=image.dtype)
    elif isinstance(image, torch.Tensor):
        stitched_image = torch.zeros((shape[0], shape[1], C), dtype=image.dtype, device=image.device)
    else:
        raise TypeError("paste_to_box 仅支持 np.ndarray 或 torch.Tensor 输入")

    # 提取边界框坐标
    x_min, y_min, x_max, y_max = box

    # 确保不超出目标图像空间的边界
    y_min = max(0, min(y_min, shape[0] - 1))
    y_max = max(0, min(y_max, shape[0]))
    x_min = max(0, min(x_min, shape[1] - 1))
    x_max = max(0, min(x_max, shape[1]))

    h_patch = y_max - y_min
    w_patch = x_max - x_min

    # 跳过无效的边界框
    if h_patch <= 0 or w_patch <= 0:
        return stitched_image

    # 提取 patch 并放置到目标图像空间中
    patch = image[:h_patch, :w_patch, :] if C > 1 else image[:h_patch, :w_patch][..., None]

    stitched_image[y_min:y_max, x_min:x_max, :] = patch
    stitched_image

    if C == 1:  # 如果是灰度图像，将结果转换为灰度图像
        stitched_image = stitched_image[..., 0]

    return stitched_image


class StaggerForeground:
    def __init__(self):
        self.name = self.__class__.__name__

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "target_image": ("IMAGE",),
                "target_mask": ("MASK",),
                "width_limit": ("FLOAT", {"default": 0.618, "min": 0.0, "max": 1.0, "step": 0.001}),
                "height_limit": ("FLOAT", {"default": 0.618, "min": 0.0, "max": 1.0, "step": 0.001}),
                "composition":(["fit_to_edge", "rule_of_thirds", "golden_segment", "symmetrical"],),
                "align": (["auto", "top", "right", "bottom", "left", "topright", "topleft", "bottomright", "bottomleft"],),
                "debug": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "reference_mask": ("MASK",),
                "edge": ("KEYPOINT",),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "BOX")
    RETURN_NAMES = ("dst_slice_image", "dst_sub_mask", "dst_convex_mask", "dst_stitch_box")
    FUNCTION = "run"
    CATEGORY = category_global

    def run(self, target_image, target_mask, height_limit, width_limit, composition="close", align="auto", debug=False, reference_mask=None, edge=None):
        logger.debug(f"{self.name} Started.")
        B_t, H_t, W_t = target_mask.shape
        logger.debug(f"{self.name} target_mask.shape: {target_mask.shape}.")
        if reference_mask is not None:
            B_r, H_r, W_r = reference_mask.shape
            logger.debug(f"{self.name} reference_mask.shape: {reference_mask.shape}.")
            if B_r > 1:
                logger.warning(f"{self.name} reference_mask.shape: {reference_mask.shape} is not 1, only use the first one.")
                reference_mask = reference_mask[0][None, ...]
            ref_mass_center = OpsMask.mass_center(reference_mask)
        else:  # 否则使用目标掩码的宽高作为参考宽高，目标掩码的重心与目标图像中心的对称点作为参考重心
            H_r, W_r = H_t, W_t
            dst_mass_center = OpsMask.mass_center(target_mask)
            dst_symmetric_x = W_r - dst_mass_center[:, 0]
            dst_symmetric_y = H_r - dst_mass_center[:, 1]
            ref_mass_center = torch.stack((dst_symmetric_x, dst_symmetric_y), dim=1)
            logger.warning(f"{self.name} No reference_mask. Use dst_mass_center: {dst_mass_center} and its center-symmetric coordinate: {ref_mass_center}.")

        logger.debug(f"{self.name} ref_mass_center: {ref_mass_center}.")

        # 计算目标掩码的最大非零区域、最大非零凸包掩码、凸包掩码的切片边界框
        VA = OpsMask.validate(target_mask)
        dst_max_mask = OpsMask.retain_nonzero(target_mask, validity=VA)
        dst_convex_mask = OpsMask.convex_hull_mask(dst_max_mask, validity=VA)
        dst_slice_box = OpsMask.nonzero_box(dst_convex_mask, dst_dtype=torch.int32, validity=VA)
        logger.debug(f"{self.name} dst_max_mask.shape: {dst_max_mask.shape}, dst_convex_mask.shape: {dst_convex_mask.shape}, dst_slice_box: {dst_slice_box}.")

        # 切片最大非零掩码及凸包掩码。注意：这里返回的是多个掩码的列表，因为每个目标掩码中的非零区域形状不同
        dst_sliced_masks = OpsMask.slice_box(dst_max_mask, dst_slice_box, validity=VA)
        dst_sliced_convex_masks = OpsMask.slice_nonzero(dst_convex_mask, validity=VA)
        logger.debug(f"{self.name} length of dst_sliced_masks: {len(dst_sliced_masks)}, dst_sliced_convex_masks: {len(dst_sliced_convex_masks)}.")

        # 如果 edge 不为空，则计算边线得分
        dst_edge_scores = None
        if edge is not None:
            logger.debug(f"{self.name} edge: {edge}, edge.shape: {edge.shape}, dst_slice_box: {dst_slice_box}.")
            dst_edge_scores = eval_edge_score(edge, dst_slice_box, device=dst_slice_box.device)
            logger.debug(f"{self.name} dst_edge_scores: {dst_edge_scores}.")

        dst_stitch_boxes = []
        dst_slice_images = []
        dst_sub_masks = []
        dst_convex_masks = []

        composition_keypoints = []
        dst_mass_centers = []
        
        max_slice_h, max_slice_w = 0, 0  # 初始化最大切片高度和宽度，用于后续计算目标图像、掩码切片的缩放尺寸

        for b in range(B_t):
            # 计算凸包切片掩码的重心、切片掩码形状高度宽度
            logger.debug(f"{self.name} for {b+1}/{B_t} dst_sliced_convex_masks[{b}].shape: {dst_sliced_convex_masks[b].shape}.")
            _, s_h, s_w = dst_sliced_convex_masks[b].shape  # 注意：前面凸包切片掩码计算得到的是长度为b，内部元素是形状为(1, h, w)的掩码张量。
            logger.debug(f"{self.name} for {b+1}/{B_t} dst_sliced_convex_masks[{b}] s_h: {s_h}, s_w: {s_w}.")

            # 计算高度宽度限制下的切片掩码缩放尺寸，并完成对掩码切片、凸包掩码切片的缩放
            dst_scale = min(H_r * height_limit / s_h, W_r * width_limit / s_w)
            logger.debug(f"{self.name} for {b+1}/{B_t} reference_height: {H_r}, reference_width: {W_r}, height_limit: {height_limit}, width_limit: {width_limit}, dst_scale: {dst_scale}.")
            limit_w = int(round(s_w * dst_scale))
            limit_h = int(round(s_h * dst_scale))
            logger.debug(f"{self.name} for {b+1}/{B_t} limit_w: {limit_w}, limit_h: {limit_h}.")
            resized_dst_mask = OpsResize.just_resize(dst_sliced_masks[b], limit_w, limit_h)
            resized_dst_convex = OpsResize.just_resize(dst_sliced_convex_masks[b], limit_w, limit_h)

            # 切片目标图像，并与切片掩码同步缩放
            dst_slice = crop_by_box_batch(target_image[b][None, ...], dst_slice_box[b][None, ...])
            logger.debug(f"{self.name} for {b+1}/{B_t} Shapes of dst_slice: {dst_slice.shape}, resized_dst_mask: {resized_dst_mask.shape}, resized_dst_convex: {resized_dst_convex.shape}")
            resized_dst_slice = OpsResize.just_resize(dst_slice, limit_w, limit_h)
            logger.debug(f"{self.name} for {b+1}/{B_t} Shapes of resized_dst_mask: {resized_dst_mask.shape}, resized_dst_convex: {resized_dst_convex.shape}, resized_dst_slice: {resized_dst_slice.shape}.")

            # 将切片掩码应用于切片目标图像，并计算缩放后的凸包质心
            resized_dst_slice = apply_mask(resized_dst_slice, resized_dst_mask)[0]
            dst_mass = OpsMask.mass_center(resized_dst_convex, dst_dtype=torch.float32)
            logger.debug(f"{self.name} for {b+1}/{B_t} dst_mass: {dst_mass}.")

            """ 到这里，数据准备环节已经完成，接下来进行对齐操作。"""

            # 根据图像尺寸和构图模式、参考质心，计算构图关键点
            composition_kps = CompositionOptimization.get_kps((H_r, W_r), composition, reference_coord=ref_mass_center, dtype=torch.float32)  # 得到 (n, 2) 形状的构图关键点，n 表示关键点数量，2 表示 x 和 y 坐标。
            logger.debug(f"{self.name} for {b+1}/{B_t} composition_kps: {composition_kps}.")
            if "sym" in composition:
                # 对称模式，从构图关键点中筛选出对齐点
                align_coord = filter_kps_by_alignment(composition_kps, ref_mass_center, align, farthest=True)
                logger.debug(f"{self.name} for {b+1}/{B_t} align_coord: {align_coord} with align: {align} and composition: {composition}.")
            else:
                # 根据对齐模式，从构图关键点中筛选出对齐点
                align_coord = filter_kps_by_alignment(composition_kps, ref_mass_center, align, farthest=False)
                logger.debug(f"{self.name} for {b+1}/{B_t} align_coord: {align_coord} with align: {align} and composition: {composition}.")


            # 如果 dst_edge_scores 不为 None，则提取当前 batch 目标图像的边缘分数
            if dst_edge_scores is not None:
                dst_edge_score_slice = dst_edge_scores[b]
                logger.warning(f"{self.name} for {b+1}/{B_t} dst_edge_score_slice: {dst_edge_score_slice}.")
                # 如果上边的评分 > 0.3，则将 align_coord 的 y 坐标设置为 0
                if dst_edge_score_slice[0] > 0.3:
                    align_coord[:, 1] = 0

                # 如果右边的评分 > 0.3，则将 align_coord 的 x 坐标设置为 W_r
                if dst_edge_score_slice[1] > 0.3:
                    align_coord[:, 0] = W_r

                # 如果下边的评分 > 0.3，则将 align_coord 的 y 坐标设置为 H_r
                if dst_edge_score_slice[2] > 0.3:
                    align_coord[:, 1] = H_r

                # 如果左边的评分 > 0.3，则将 align_coord 的 x 坐标设置为 0
                if dst_edge_score_slice[3] > 0.3:
                    align_coord[:, 0] = 0

            # 按对齐点对齐边界框
            aligned_box = get_box_by_coord_align((limit_h, limit_w), dst_mass, align_coord)
            logger.debug(f"{self.name} for {b+1}/{B_t} aligned_box: {aligned_box}.")

            # 调整得到最终边界框，并裁剪目标图像和掩码
            stitch_box = box_into_shape(aligned_box, (H_r, W_r))[0].to(torch.int32)  # 将边界框限制在图像范围内，并转换为形状 (4,) 的整数型张量。
            logger.debug(f"{self.name} for {b+1}/{B_t} stitch_box: {stitch_box}.")

            # 以下是图像贴入box的方法，只支持(h,w,c)形状的图像和(h,w)形状的掩码及(4,)形状的边界框。
            # slice_image = paste_to_box(resized_dst_slice, stitch_box, (H_r, W_r))
            # sub_mask = paste_to_box(resized_dst_mask[0], stitch_box, (H_r, W_r))
            # convex_mask = paste_to_box(resized_dst_convex[0], stitch_box, (H_r, W_r))
            # logger.debug(f"{self.name} for {b+1}/{B_t} Shapes of slice_image: {slice_image.shape}, sub_mask: {sub_mask.shape}, convex_mask: {convex_mask.shape}.")
            slice_image = resized_dst_slice
            sub_mask = resized_dst_mask[0]
            convex_mask = resized_dst_convex[0]

            # 如果当前切片宽高大于最大切片宽高，则更新最大切片宽高
            max_slice_h = limit_h if limit_h > max_slice_h else max_slice_h
            max_slice_w = limit_w if limit_w > max_slice_w else max_slice_w

            # 将结果加入列表
            dst_stitch_boxes.append(stitch_box)
            dst_slice_images.append(slice_image)
            dst_sub_masks.append(sub_mask)
            dst_convex_masks.append(convex_mask)
            # 以下两项用于debug
            composition_keypoints.append(composition_kps)
            dst_mass_centers.append(dst_mass)

        # 将图像、掩码调整为相同大小，并更新列表，以便堆叠张量
        for i in range(B_t):
            dst_slice_images[i] = OpsResize.align_topleft(dst_slice_images[i], max_slice_w, max_slice_h)
            dst_sub_masks[i] = OpsResize.align_topleft(dst_sub_masks[i], max_slice_w, max_slice_h)
            dst_convex_masks[i] = OpsResize.align_topleft(dst_convex_masks[i], max_slice_w, max_slice_h)

        # 将列表转换为张量
        dst_stitch_box = torch.stack(dst_stitch_boxes)
        dst_slice_image = torch.stack(dst_slice_images)
        dst_sub_mask = torch.stack(dst_sub_masks)
        dst_convex_mask = torch.stack(dst_convex_masks)
        logger.debug(f"{self.name} Final Shapes of dst_stitch_box: {dst_stitch_box.shape}, dst_slice_image: {dst_slice_image.shape}, dst_sub_mask: {dst_sub_mask.shape}, dst_convex_mask: {dst_convex_mask.shape}")

        composition_keypoint = torch.cat(composition_keypoints)
        dst_mass_center = torch.cat(dst_mass_centers)

        if debug:
            if reference_mask is not None:
                dst_slice_image = self.plot(reference_mask, ref_mass_center, dst_stitch_box, composition_keypoint, dst_mass_center)
            else:
                dst_slice_image = self.plot(target_mask, ref_mass_center, dst_stitch_box, composition_keypoint, dst_mass_center)

        return dst_slice_image, dst_sub_mask, dst_convex_mask, dst_stitch_box

    def plot(self, reference_mask, ref_mass_center, dst_stitch_box, composition_keypoint, dst_mass_center):
        """为每个batch绘制边界框、构图关键点及质心到参考掩码上并扩展为RGB图像"""
        
        # 确保所有输入的 batch size 一致
        B = dst_stitch_box.shape[0]  # 假设以 dst_stitch_box 的 batch size 为准

        # 如果 reference_mask 的 batch size 不等于 B，则复制它来匹配 B
        if reference_mask.shape[0] != B:
            reference_mask = reference_mask.expand(B, -1, -1)

        H, W = reference_mask.shape[1:]  # 获取图像尺寸
        
        logger.debug(f"Plot Shapes of reference_mask: {reference_mask.shape}, "
                    f"ref_mass_center: {ref_mass_center.shape if ref_mass_center is not None else 'None'}, dst_stitch_box: {dst_stitch_box.shape}, "
                    f"composition_kps: {composition_keypoint.shape if composition_keypoint is not None else 'None'}, "
                    f"dst_mass_center: {dst_mass_center.shape if dst_mass_center is not None else 'None'}.")

        # 动态计算标准半径
        unit_radius = int((H * W) ** 0.5 / 512)
        comp_radius = 3 * unit_radius
        mass_radius = 4 * unit_radius

        # 创建一个与 dst_stitch_box 批次数目一致的 RGB 图像张量
        plot_image = reference_mask[..., None].expand(B, H, W, 3).clone().float()

        green_color = torch.tensor([0, 1, 0], dtype=torch.float32, device=reference_mask.device)
        red_color = torch.tensor([1, 0, 0], dtype=torch.float32, device=reference_mask.device)
        blue_color = torch.tensor([0, 0, 1], dtype=torch.float32, device=reference_mask.device)

        def draw_circle(image, center, radius, color):
            """Helper function to draw a circle on the image with given center and radius."""
            x, y = center
            for i in range(max(0, y - radius), min(y + radius + 1, H)):
                for j in range(max(0, x - radius), min(x + radius + 1, W)):
                    if (i - y)**2 + (j - x)**2 <= radius**2:
                        image[i, j, :] = color

        # 绘制统一的 ref_mass_center 到所有批次的图像
        if ref_mass_center is not None and ref_mass_center.shape[0] == 1:
            x, y = int(ref_mass_center[0][0]), int(ref_mass_center[0][1])
            for b in range(B):  # 对于每个批次
                if 0 <= x < W and 0 <= y < H:
                    draw_circle(plot_image[b], (x, y), mass_radius, green_color)

        # 循环绘制每个 batch 的 dst_stitch_box, dst_mass_center, 和 composition_kps
        for b in range(B):
            # 绘制当前批次的 dst_stitch_box
            x1, y1, x2, y2 = dst_stitch_box[b].cpu().tolist()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            plot_image[b, y1:y1+2, x1:x2, :] = green_color
            plot_image[b, y2-2:y2, x1:x2, :] = green_color
            plot_image[b, y1:y2, x1:x1+2, :] = green_color
            plot_image[b, y1:y2, x2-2:x2, :] = green_color

            # 绘制当前批次的 composition_kps (假设 shape 为 (B, N, 2))
            if composition_keypoint is not None:
                for kp in composition_keypoint[b]:
                    x, y = int(kp[0]), int(kp[1])
                    if 0 <= x < W and 0 <= y < H:
                        draw_circle(plot_image[b], (x, y), comp_radius, blue_color)

            # 绘制当前批次的 dst_mass_center
            if dst_mass_center is not None:
                x, y = int(x1 + dst_mass_center[b][0]), int(y1 + dst_mass_center[b][1])
                if 0 <= x < W and 0 <= y < H:
                    draw_circle(plot_image[b], (x, y), mass_radius, red_color)

        logger.debug(f"Ploted image with shape {plot_image.shape}")
        return plot_image  # 返回形状为 (B, H, W, C) 的张量


class StaggerBackground:
    def __init__(self):
        self.name = self.__class__.__name__

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bg_image": ("IMAGE",),
                "bg_mask": ("MASK",),
                "fg_mask": ("MASK",),
                "threshold": ("FLOAT", {"default": 0.008, "min": 0.004, "max": 1.0, "step": 0.004}),
                "debug": ("BOOLEAN", {"default": False})
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("bg_final_image", "bg_final_limit_mask", "debug_image")
    FUNCTION = "run"
    CATEGORY = category_global

    def run(self, bg_image, bg_mask, fg_mask, threshold, debug=False):
        logger.debug(f"{self.name} Started.")
        B_t, H_t, W_t = bg_mask.shape  # 后续运算中的 target mask 的形状
        B_r, H_r, W_r = fg_mask.shape  # 后续运算中的 reference mask 的形状
        logger.debug(f"{self.name} fg_mask.shape: {fg_mask.shape}, bg_mask.shape: {bg_mask.shape}")

        # 计算前景、反转前景、背景掩码的重心
        fg_mass_center = OpsMask.mass_center(fg_mask, threshold)
        logger.debug(f"{self.name} fg_mass_center: {fg_mass_center}")
        fg_invert_mask = 1 - fg_mask
        fg_invert_center = OpsMask.mass_center(fg_invert_mask, threshold)
        logger.debug(f"{self.name} fg_invert_center: {fg_invert_center}")
        bg_mass_center = OpsMask.mass_center(bg_mask, threshold)
        logger.debug(f"{self.name} bg_mass_center: {bg_mass_center}")

        # 计算前景掩码重心在目标图片上相对目标图像中心点的对称点的坐标
        fg_symmetric_x = W_r - fg_mass_center[:, 0]
        fg_symmetric_y = H_r - fg_mass_center[:, 1]
        fg_symmetric = torch.stack((fg_symmetric_x, fg_symmetric_y), dim=1)  # (B, 2)
        logger.debug(f"{self.name} fg_symmetric: {fg_symmetric}")

        # 根据对齐点定义计算新的target_coord
        align_x = fg_symmetric_x
        align_y = fg_invert_center[:, 1]
        fg_align_coord = torch.stack((align_x, align_y), dim=1)  # (B, 2)
        logger.debug(f"{self.name} fg_align_coord: {fg_align_coord}")

        # 计算按 bg_mass_center 和 fg_align_coord 对齐，通过最小化缩放 fg 使其被 bg 包含，并计算基于对齐前提下 fg 在 bg 上的裁剪框
        crop_boxes = []
        sliced_bg_images = []
        sliced_bg_masks = []
        for f in range(B_r):
            # 计算裁剪框
            c_box, n_box = box_contain_align_shape(
                target_coord=bg_mass_center,  # 取第 b 个 bg_mass_center
                target_shape=(H_t, W_t),
                reference_coord=fg_align_coord[f][None, ...],  # 取第 f 个 fg_align_coord
                reference_shape=(H_r, W_r)
            )
            logger.debug(f"{self.name} for [f={f+1}/{B_r}] c_box: {c_box}, n_box: {n_box}")

            for b in range(B_t):
                # 裁剪 bg_image 和 bg_mask
                sliced_bg_image = bg_image[b, c_box[b, 1]:c_box[b, 3], c_box[b, 0]:c_box[b, 2], :]
                sliced_bg_mask = bg_mask[b, c_box[b, 1]:c_box[b, 3], c_box[b, 0]:c_box[b, 2]]
                logger.debug(f"{self.name} for [f={f+1}/{B_r}, b={b+1}/{B_t}] sliced_bg_image: {sliced_bg_image.shape}, sliced_bg_mask: {sliced_bg_mask.shape}.")

                # 调整大小并保存结果
                sliced_bg_images.append(OpsResize.just_resize(sliced_bg_image, W_r, H_r))
                sliced_bg_masks.append(OpsResize.just_resize(sliced_bg_mask, W_r, H_r))
                crop_boxes.append(c_box)

        final_bg_image = torch.stack(sliced_bg_images)
        final_bg_mask = torch.stack(sliced_bg_masks)
        crop_bg_box = torch.cat(crop_boxes, dim=0)  # (B, 4)
        crop_bg_box_w = crop_bg_box[:, 2] - crop_bg_box[:, 0]
        crop_bg_box_h = crop_bg_box[:, 3] - crop_bg_box[:, 1]
        logger.debug(f"{self.name} Concated crop_bg_box: {crop_bg_box}, crop_bg_box_w: {crop_bg_box_w}, crop_bg_box_h: {crop_bg_box_h}.")
        logger.debug(f"{self.name} final_bg_image: {final_bg_image.shape}, final_bg_mask: {final_bg_mask.shape}.")

        current_ratio = torch.max(W_r / crop_bg_box_w, H_r / crop_bg_box_h)  # 缩放比即为 min_scale
        logger.debug(f"{self.name} current_ratio: {current_ratio}")

        # 如果debug为True，调用plot方法完成调试信息可视化，并更新debug_image
        if debug:
            debug_image = self.plot(fg_mask, bg_mask, final_bg_image, final_bg_mask, 
                                    fg_mass_center, fg_invert_center, fg_symmetric, current_ratio)
        else:
            # 如果debug为False，将final_bg_image赋值给debug_image
            debug_image = final_bg_image

        return final_bg_image, final_bg_mask, debug_image

    def plot(self, fg_mask, bg_mask, final_bg_image, final_bg_mask, fg_mass_center, invert_fg_center, fg_symmetric, current_ratio):
        """
        创建带有调试信息的图像。
        """
        # 将所有输入张量转换为 NumPy 数组，但保持 float32 类型
        fg_mask_np = fg_mask.numpy()  # (B, H, W) float32 [0, 1]
        bg_mask_np = bg_mask.numpy()  # (B, H, W) float32 [0, 1]
        final_bg_image_np = final_bg_image.numpy().copy()  # (B, H, W, C) float32 [0, 1]
        final_bg_mask_np = final_bg_mask.numpy().copy()  # (B, H, W)
        logger.debug(f"Shapes fg_mask_np: {fg_mask_np.shape}, bg_mask_np: {bg_mask_np.shape}, final_bg_image_np: {final_bg_image_np.shape}, final_bg_mask_np: {final_bg_mask_np.shape}.")

        fg_mass_center_np = fg_mass_center.numpy()  # (B, 2)
        invert_fg_center_np = invert_fg_center.numpy()  # (B, 2)
        fg_symmetric_np = fg_symmetric.numpy()  # (B, 2)
        current_ratio_np = current_ratio.numpy()  # (B,)
        logger.debug(f"Shapes fg_mass_center_np: {fg_mass_center_np.shape}, invert_fg_center_np: {invert_fg_center_np.shape}, fg_symmetric_np: {fg_symmetric_np.shape}, current_ratio_np: {current_ratio_np.shape}.")
        height, width = fg_mask.shape[1:3]
        full_res = height * width

        # 初始化一个列表来存储每个批次的调试图像

        debug_images = []
        for f in range(fg_mask_np.shape[0]):
            for b in range(bg_mask_np.shape[0]):
                logger.debug(f"Processing batch bg index: {b+1}/{bg_mask_np.shape[0]}, fg index: {f+1}/{fg_mask_np.shape[0]}")

                idx = f * bg_mask_np.shape[0] + b
                img = final_bg_image_np[idx]
                img = img * ((1 - fg_mask_np[f])[..., None].repeat(3, axis=-1) / 3 + 0.5)  # 将前景掩码叠加到背景图像上
                def draw_circle(image, coord, color):
                    """Draw a circle on the image if the center is within bounds."""
                    try:
                        coord_int = tuple(map(int, coord))
                        if all(0 <= coord < dim for coord, dim in zip(coord_int, image.shape[:2][::-1])):
                            cv2.circle(image, coord_int, 5, color, -1)
                        else:
                            logger.debug(f"Circle center out of bounds: {coord}")
                    except Exception as e:
                        logger.error(f"Failed to draw circle at {coord}: {e}")

                # 绘制重心坐标（红色圆点）
                draw_circle(img, fg_mass_center_np[f], (0, 0, 1))

                # 绘制反转前景重心坐标（蓝色圆点）及水平切线（蓝色横线）
                draw_circle(img, invert_fg_center_np[f], (1, 0, 0))
                y_level = int(invert_fg_center_np[f][1])
                if 0 <= y_level < img.shape[0]:
                    cv2.line(img, (0, y_level), (img.shape[1], y_level), (1, 0, 0), thickness=2)

                # 绘制对称点坐标（绿色圆点）及垂直切线（绿色垂线）
                draw_circle(img, fg_symmetric_np[f], (0, 1, 0))
                x_level = int(fg_symmetric_np[f][0])
                if 0 <= x_level < img.shape[1]:
                    cv2.line(img, (x_level, 0), (x_level, img.shape[0]), (0, 1, 0), thickness=2)

                # 计算 inter_area 和其他比率
                inter_area = calc_inter_mask(1 - fg_mask_np[f], final_bg_mask_np[idx]).item()  # 注意：这里假设calc_inter_mask是一个定义好的函数
                logger.debug(f"inter_area: {inter_area}")
                bg_np = bg_mask_np[b] if bg_mask_np.ndim == 3 else bg_mask_np
                new_width = int(bg_np.shape[1] * current_ratio[idx])
                new_height = int(bg_np.shape[0] * current_ratio[idx])
                logger.debug(f"new_width: {new_width}, new_height: {new_height}")
                scaled_bg_mask_np = cv2.resize(bg_np, (new_width, new_height), interpolation=cv2.INTER_AREA)
                scaled_bg_nonzero_area = np.count_nonzero(scaled_bg_mask_np)
                logger.debug(f"scaled_bg_nonzero_area: {scaled_bg_nonzero_area}")
                ratio_b = inter_area / scaled_bg_nonzero_area if scaled_bg_nonzero_area > 0 else 0.0
                logger.debug(f"ratio_t: {ratio_b}")
                ratio_f = inter_area / full_res
                logger.debug(f"ratio_f: {ratio_f}")
                ratio_curr = current_ratio_np[idx].item()
                logger.debug(f"ratio_curr: {ratio_curr}")

                # 标注实际缩放分数 ratio_curr, ratio_b, ratio_f 和 inter_area
                text = f"CR: {ratio_curr:.2f}, RB: {ratio_b:.2f}, RF: {ratio_f:.2f}, IA: {inter_area}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                cv2.putText(img, text, (10, 30), font, 0.6, (1, 1, 1), 2, cv2.LINE_AA)

                # 将结果添加到列表中，保持与原始数据相同的float32类型和范围
                debug_img = torch.tensor(img)[None, :, :, :] # 将img转换为float32并保持范围
                logger.debug(f"Debug image shape: {debug_img.shape}, dtype: {debug_img.dtype}")
                debug_images.append(debug_img)

        # 合并所有批次的调试图像
        debug_image = torch.cat(debug_images, dim=0) if debug_images else None
        if debug_image is not None:
            logger.debug(f"Debug image shape: {debug_image.shape}, dtype: {debug_image.dtype}")
        else:
            logger.warning(f"Debug image is None.")
        return debug_image


from .utils.image_utils import organization_image_list


def _birefnet_rem_bg():
    """惰性访问本仓已吸收的 BiRefNet 后端（predict/birefnet），缺依赖时只降级报错，不拖垮整包导入。"""
    try:
        from .predict.birefnet.nodes import RembgByBiRefNet
    except ImportError as e:
        raise RuntimeError(
            "BiRefNet 后端不可用（缺 timm/einops/kornia/huggingface_hub 等依赖），请按 requirements.txt 安装后重试。"
        ) from e
    return RembgByBiRefNet().rem_bg


class OptiComp:
    DIRECTIONS = ["auto", "retain_main_body", "fill_frame", "empty_space", "keep_quo"]
    MODES = ["auto", "base_center", "all_center", "base_close", "fit_to_edges", "base_thirds", "rule_of_thirds", "base_golden", "golden_ratio"]

    # 封装以下方法
    @staticmethod
    def _prepare(images, masks, megapixels, aspect_ratio, orientation, max_pre_side_length=4096):
        """封装步骤1的基础数据准备"""
        # 组织图像列表
        single_images, single_masks, single_shapes, min_shape, _ = organization_image_list(*images, mean_threshold=None)
        
        # 动态替换掩码
        for i, mask in enumerate(masks):
            if mask is not None and i < len(single_masks):
                single_masks[i] = mask

        # 将目标分辨率百万像素转换为实际像素数的目标分辨率
        target_resolution = int(megapixels * 1e6)
        
        # 计算列表中所有图像的最大交集分辨率
        min_resolution = min_shape[0] * min_shape[1]
        
        # 计算预处理分辨率
        pre_resolution = min(4 * target_resolution, min_resolution, max_pre_side_length ** 2)
        
        # 计算目标形状高宽元组
        target_shape = OpsShape.by_res_ratio(
            target_resolution, aspect_ratio, min_shape, orientation, unit=32
        )
        wh_ratio = target_shape[1] / target_shape[0]
        
        return (single_images, 
                single_masks, 
                single_shapes, 
                pre_resolution, 
                wh_ratio, 
                target_shape)

    @staticmethod
    def _get_sub_mask(raw_image, raw_mask, pre_w, pre_h, seg_model, seg_function, pre_mask=None, pre_mask_prefetched=False):
        """封装获取主体掩码逻辑

        旁路参数（B5 批量分发）：预取阶段已按 ``(pre_h, pre_w)`` 分组完成
        ``seg_function`` 调用并按原索引散回时，传入 ``pre_mask_prefetched=True``
        与散回的 ``pre_mask``（batch-1 形制 ``(1, pre_h, pre_w)``），本函数
        不再调用 ``seg_function``、不再重复 ``crop_center``；未命中旁路时
        行为与 HEAD 逐字一致（raw mask 校验 → raw-mask 优先 → 逐图 seg）。
        """
        # 校验原始掩码
        if raw_mask is not None:
            img_h, img_w = raw_image.shape[1], raw_image.shape[2]
            mask_h, mask_w = raw_mask.shape[1], raw_mask.shape[2]
            if img_h != mask_h or img_w != mask_w:
                logger.warning(f"Mask shape {mask_h}x{mask_w} does not match image shape {img_h}x{img_w}")
                raw_mask = None

        # 预处理掩码
        if pre_mask_prefetched:
            # 预取阶段已判定 raw-mask 优先与分组散回结果，逐字采纳，不再调用 seg_function
            return pre_mask
        pre_mask = OpsResize.crop_center(raw_mask, pre_w, pre_h) if raw_mask is not None else None

        # 获取主体掩码
        if pre_mask is not None:
            return pre_mask
        else:
            _, sub_mask = seg_function(seg_model, OpsResize.crop_center(raw_image, pre_w, pre_h))
            return sub_mask

    @staticmethod
    def _adjust_edge_score(sub_mask, main_box, edge_function, close_score=torch.tensor([0.5])):
        """封装边缘评分计算逻辑"""
        # 计算主体非零区域的上右下左边线
        main_edges, _ = edge_function(sub_mask)

        # 计算边缘评分
        edges_score = eval_edge_score(main_edges, main_box)
        top, right, bottom, left = edges_score[:, 0], edges_score[:, 1], edges_score[:, 2], edges_score[:, 3]

        # 贴边分数截取小数点后3位，并转换为 torch 张量
        close_score = torch.tensor(round(close_score, 3), dtype=edges_score.dtype, device=edges_score.device) if isinstance(close_score, float) else close_score

        # 垂直方向调整
        if top > close_score or bottom > close_score:
            if abs(top - bottom) < 0.1:
                top, bottom = 0, 0
            else:
                max(top, bottom).mul_(0)

        # 水平方向调整
        if right > close_score or left > close_score:
            if abs(right - left) < 0.1:
                right, left = 0, 0
            else:
                max(right, left).mul_(0)

        return top, right, bottom, left

    @staticmethod
    def _get_align_coord(pre_shape, main_mass, layout_mode, edges_score, close_score):
        """封装对齐坐标计算逻辑"""
        h, w = pre_shape
        comp_kps = OptiComp.get_keypoints(pre_shape, composition=layout_mode, dtype=torch.float32)

        # 查找最近关键点
        align_coord = filter_kps_by_alignment(comp_kps, main_mass, align="auto", farthest=False)

        # 贴边分数截取小数点后3位，并转换为 torch 张量
        close_score = torch.tensor(round(close_score, 3), dtype=edges_score.dtype, device=edges_score.device) if isinstance(close_score, float) else close_score

        # 根据边缘分数调整坐标
        t, r, b, l = edges_score
        ref_align = align_coord.clone()

        # 垂直调整
        if t > close_score: ref_align[:, 1] = 0
        if b > close_score: ref_align[:, 1] = h

        # 水平调整
        if r > close_score: ref_align[:, 0] = w
        if l > close_score: ref_align[:, 0] = 0

        # 归一化坐标
        norm_coord = ref_align / torch.tensor([w, h], dtype=torch.float32)

        return comp_kps, align_coord, ref_align, norm_coord

    @staticmethod
    def _calculate_adjusted_shape(pre_shape, pre_dst_shape, target_shape, wh_ratio, is_retain=False):
        """
        计算调整后的目标形状 (h, w)
        
        Args:
            pre_shape: 原始预处理形状 (h, w)
            pre_dst_shape: 预处理阶段的目标形状 (h, w)
            wh_ratio: 宽高比（width/height）
            is_retain: 构图方向
        """
        pre_h, pre_w = pre_shape
        if is_retain:
            logger.warning(f"Enter a process that is NOT RETAIN mode.")
            # 计算调整目标形状，以确保覆盖符合构图方向的预期目标形状 pre_dst_shape。contain=False 即按目标宽高比计算能够覆盖目标形状的新形状
            adj_dst_h, adj_dst_w = OpsShape.cover_by_ratio(pre_dst_shape, wh_ratio, unit=1)
            logger.debug(f"Input pre_dst_shape: {pre_dst_shape}, Output adj_dst_h: {adj_dst_h}, adj_dst_w: {adj_dst_w}.")

            # 计算调整预处理形状，以确保包含于预处理图像范围内，以便后续裁剪。contain=True 即按目标宽高比计算能够包含于目标形状的新形状
            adj_pre_h, adj_pre_w = OpsShape.contain_by_ratio((pre_h, pre_w), wh_ratio, unit=1)
            logger.debug(f"Input pre_shape: {(pre_h, pre_w)}, Output adj_pre_h: {adj_pre_h}, adj_pre_w: {adj_pre_w}.")
            # 计算调整形状以确保小于预期目标形状。即比较调整目标形状和调整预处理形状中的较小者，因为经过调整的两个形状宽高比相同，所以比较 adj_pre_h 与 pre_dst_h 的大小，取较小的一对
            adj_h, adj_w = (adj_pre_h, adj_pre_w) if adj_pre_h < adj_dst_h else (adj_dst_h, adj_dst_w)
            return (adj_h, adj_w)

        # retain模式：直接使用预处理目标形状
        logger.warning(f"Enter a process that is RETAIN mode.")
        return target_shape

    @staticmethod
    def _get_reference_coord(layout_mode, main_box, align_coord, ref_align_coord, is_retain=False):
        """
        获取构图参考坐标
        
        Args:
            layout_mode: 构图模式
            main_box: 主体边界框 [x1,y1,x2,y2]
            align_coord: 对齐坐标
            ref_align_coord: 参考对齐坐标
            is_retain: 是否为retain模式
        """
        if layout_mode and "close" in layout_mode:
            # 近边缘模式：使用主体框顶点中最近点
            x1, y1, x2, y2, _, _ = validate_box(main_box)
            box_vertex = torch.tensor([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
            ref_coord, _ = find_nearest_and_farthest_coord(box_vertex, align_coord)
            return ref_coord
        # 默认模式：根据是否retain选择参考点
        return ref_align_coord if is_retain else align_coord

    @staticmethod
    def _calculate_crop_box(dst_coord, dst_shape, ref_coord, ref_shape, is_retain=False):
        """
        计算裁剪框坐标
        
        Args:
            dst_coord: 目标坐标系中的对齐点
            dst_shape: 目标形状 (h, w)
            ref_coord: 原始图像参考坐标
            pre_shape: 预处理图像形状 (h, w)
            is_retain: 是否为retain模式
        """
        # 计算将目标形状按目标坐标系中的对齐点对齐参考坐标系中的参考坐标的边界框
        box = get_box_by_coord_align(dst_shape, dst_coord, ref_coord)
        # 选择不同的边界约束方法
        constrain_fn = box_within_shape if is_retain else box_into_shape
        adjusted_box = constrain_fn(box, ref_shape)
        return adjusted_box.round().to(torch.int64)

    @staticmethod
    def _post_process(pre_img, crop_box, target_shape, keep_bg=True, sub_mask=None):
        """
        处理图像和掩码
        
        Args:
            pre_img: 预处理后的图像
            crop_box: 裁剪框
            target_shape: 目标形状 (h, w)
            keep_bg: 是否保留背景，默认为 True
            sub_mask: 主掩码，当 keep_bg=False 时，必须提供，用于切片图像主体
        """
        # 解包目标形状
        dst_h, dst_w = target_shape
        
        # 图像裁剪与缩放
        sliced_img = pre_img[:, crop_box[0,1]:crop_box[0,3], crop_box[0,0]:crop_box[0,2], :]
        final_img = OpsResize.just_resize(sliced_img, dst_w, dst_h)
        
        # 掩码处理
        final_mask = torch.zeros_like(final_img[..., 0])
        if not keep_bg and sub_mask is not None:
            sliced_mask = sub_mask[:, crop_box[0,1]:crop_box[0,3], crop_box[0,0]:crop_box[0,2]]
            final_mask = OpsResize.just_resize(sliced_mask, dst_w, dst_h, "nearest-exact")
            final_img = final_img * final_mask[..., None]
        
        return final_img, final_mask


class CompositionOptimization(OptiComp):
    def __init__(self):
        self.name = self.__class__.__name__

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "birefnet_model": ("BIREFNET",),
                "image_1": ("IMAGE",),
                "megapixels": ("FLOAT", {"default": 1.00, "min": 0.01, "max": 100.00, "step": 0.01}),
                "aspect_ratio": (OpsResize.RATIOS,),
                "orientation": (OpsResize.ORIENTATION,),
                "layout_shot_scale": (OptiComp.DIRECTIONS,),
                "layout_mode": (OptiComp.MODES,),
                "keep_background": ("BOOLEAN", {"default": True}),
                "debug": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "mask_1": ("MASK",),
                "image_2": ("IMAGE",),
                "mask_2": ("MASK",),
                "image_3": ("IMAGE",),
                "mask_3": ("MASK",),
                "image_4": ("IMAGE",),
                "mask_4": ("MASK",),
                "edge_fit_threshold": ("FLOAT", {"default": 0.30, "min": 0.01, "max": 1.00, "step": 0.01}),
                "max_pre_side_length": ("INT", {"default": 4096, "min": 256, "max": 8192, "step": 64})
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "INT", "INT", "INT", "IMAGE", "BOX",)
    RETURN_NAMES = ("composed_image", "composed_mask", "width", "height", "resolution", "debug_or_pre_images", "crop_boxes",)
    OUTPUT_IS_LIST=(False, False, False, False, False, True, True,)

    FUNCTION = "run"
    CATEGORY = category_global

    def run(self, birefnet_model, image_1, megapixels, aspect_ratio, orientation, layout_shot_scale, layout_mode, 
            keep_background=True, debug=False, 
            image_2=None, image_3=None, image_4=None, 
            mask_1=None,  mask_2=None, mask_3=None, mask_4=None,
            edge_fit_threshold=0.3, max_pre_side_length=4096
            ):

        """ 步骤 1：准备基础数据 """
        # 将所有图像和掩码组织为动态列表
        images = [image_1, image_2, image_3, image_4]
        masks = [mask_1, mask_2, mask_3, mask_4]

        # 贴边分数截取小数点后3位，并转换为 torch 张量
        close_score = torch.tensor(round(edge_fit_threshold, 3), dtype=torch.float32, device="cpu") if isinstance(edge_fit_threshold, float) else edge_fit_threshold

        single_images, single_masks, single_shapes, pre_resolution, wh_ratio, (target_height, target_width) = \
            self._prepare(images, masks, megapixels, aspect_ratio, orientation, max_pre_side_length)  # 替换以上被封装的代码
        logger.info(f"{self.name} Prepared finished.")
        logger.debug(f"{self.name} single_images length:{len(single_images)}, raw)_mask_list length:{len(single_masks)}, single_shapes length:{len(single_shapes)}")
        logger.debug(f"pre_resolution:{pre_resolution}, wh_ratio:{wh_ratio}, (target_height:{target_height}, target_width:{target_width})")

        # 实例化外部类，并获取其方法
        seg_func = _birefnet_rem_bg()  # 分割图像主体类（惰性访问 predict/birefnet 后端）
        edge_func = FitStraightEdge().fit  # 边缘拟合类

        # 步骤 1.5（B5）：预取全部预处理图，按 (pre_h, pre_w) 分组一次 seg_func 调用，按原索引散回。
        # 分组键为预处理图实际 (pre_h, pre_w)（OpsShape.by_res_ratio 结果），严禁混尺寸堆叠。
        # 有有效 raw mask 的图走 raw-mask 优先（校验/警告文案与旧逐图路径逐字保留），不进入分组集合。
        prefetched_pre_masks = {}
        _pre_groups = {}
        for _i, (_raw_image, _raw_mask, _raw_shape) in enumerate(zip(single_images, single_masks, single_shapes)):
            _pre_h, _pre_w = OpsShape.by_res_ratio(pre_resolution, ref_shape=_raw_shape)
            _valid_raw_mask = _raw_mask
            if _valid_raw_mask is not None:
                _img_h, _img_w = _raw_image.shape[1], _raw_image.shape[2]
                _mask_h, _mask_w = _valid_raw_mask.shape[1], _valid_raw_mask.shape[2]
                if _img_h != _mask_h or _img_w != _mask_w:
                    logger.warning(f"Mask shape {_mask_h}x{_mask_w} does not match image shape {_img_h}x{_img_w}")
                    _valid_raw_mask = None
            if _valid_raw_mask is not None:
                prefetched_pre_masks[_i] = OpsResize.crop_center(_valid_raw_mask, _pre_w, _pre_h)
            else:
                _pre_groups.setdefault((_pre_h, _pre_w), []).append(_i)
        for (_pre_h, _pre_w), _group_idx in _pre_groups.items():
            _batch = torch.cat([OpsResize.crop_center(single_images[_i], _pre_w, _pre_h) for _i in _group_idx], dim=0)
            _, _batch_masks = seg_func(birefnet_model, _batch)
            for _slot, _i in enumerate(_group_idx):
                prefetched_pre_masks[_i] = _batch_masks[_slot:_slot + 1]

        """ 步骤 2：循环处理 single_images 中的每一幅图像 """
        composed_images = []
        composed_masks = []
        crop_boxes = []
        debug_images = []

        for i, (raw_image, raw_mask, raw_shape) in enumerate(zip(single_images, single_masks, single_shapes)):
            """ 子步骤 1：预处理图像，并获取主体掩码 """
            # 预处理图像
            pre_h, pre_w = OpsShape.by_res_ratio(pre_resolution, ref_shape=raw_shape)  # 计算保持源图宽高比的预处理分辨率的形状
            pre_img = OpsResize.crop_center(raw_image, pre_w, pre_h)  # 因为宽高比不变，所以裁剪不会破坏主体
            logger.debug(f"Preprocess for image {i+1} pre_h:{pre_h}, pre_w:{pre_w}, pre_img shape:{pre_img.shape}.")

            """ 封装 验证/预测 主体掩码 部分
            # 校验 raw_mask 尺寸，如不一致，则提示警报并将其设置为 None
            if raw_mask is not None:
                # 校验原始mask尺寸是否与原始图像一致
                img_h, img_w = raw_image.shape[1], raw_image.shape[2]
                mask_h, mask_w = raw_mask.shape[1], raw_mask.shape[2]
                # 如果尺寸不一致，则提示警报并将其设置为None
                if img_h != mask_h or img_w != mask_w:
                    logger.warning(f"for image {i+1}, Mask shape {mask_h}x{mask_w} does not match image shape {img_h}x{img_w}. Setting raw_mask to None.")
                    raw_mask = None

            # 预处理 raw_mask（如果存在，且校验通过）
            pre_mask = OpsResize.crop_center(raw_mask, pre_w, pre_h) if raw_mask is not None else None

            # 使用预处理后的 pre_mask（如果存在）
            if pre_mask is not None:
                sub_mask = pre_mask
                logger.info(f"for image {i+1}, sub_mask is Preprocessed Raw Mask.")
            else:
                logger.info(f"for image {i+1}, sub_mask is Segmented by BiRefNet.")
                _, sub_mask = seg_main.rem_bg(birefnet_model, pre_img)
            logger.debug(f"sub_mask for image {i+1} Shape: {sub_mask.shape}, Dtype: {sub_mask.dtype}.")
             封装输出： sub_mask """
            sub_mask = self._get_sub_mask(raw_image, raw_mask, pre_w, pre_h, seg_model=birefnet_model, seg_function=seg_func,
                                          pre_mask=prefetched_pre_masks[i], pre_mask_prefetched=True)  # 替换以上被封装的代码
            logger.debug(f"sub_mask for image {i+1} Shape: {sub_mask.shape}, Dtype: {sub_mask.dtype}.")

            """ 子步骤 2：准备画面主体相关数据 """
            # 验证 sub_mask 并获取基本信息
            VA = OpsMask.validate(sub_mask)

            # 计算主体重心
            main_mass = OpsMask.mass_center(sub_mask, validity=VA)

            # 计算主体边界框，及其宽高
            main_box = OpsMask.nonzero_box(sub_mask, validity=VA)
            main_w, main_h = (main_box[:, 2] - main_box[:, 0]).item(), (main_box[:, 3] - main_box[:, 1]).item()
            logger.debug(f"Main body data for image {i+1} main_mass: {main_mass}, main_box: {main_box}, main_w: {main_w}, main_h: {main_h}.")

            """ 子步骤 3：计算并评价主体非零区域的上右下左边线 """
            """
            # 计算主体非零区域的上右下左边线
            main_edges, _ = edge_function(sub_mask)

            # 按主体边界框评估边线分数
            edges_score = eval_edge_score(main_edges, main_box)
            top_score, right_score, bottom_score, left_score = edges_score[:, 0], edges_score[:, 1], edges_score[:, 2], edges_score[:, 3]

            # 截取 edge_fit_threshold 的小数点后 3 位，并调整边线评分 edges_score
            edge_fit_threshold = round(edge_fit_threshold, 3)
            close_score = torch.tensor(edge_fit_threshold, dtype=edges_score.dtype, device=edges_score.device)
            logger.debug(f"edges_score: {edges_score}, close_score: {close_score}.")
            if top_score > close_score or bottom_score > close_score:
                if abs(top_score - bottom_score) < 0.1:
                    top_score, bottom_score = 0, 0
                elif top_score > bottom_score:
                    bottom_score = 0
                else:
                    top_score = 0

            if right_score > close_score or left_score > close_score:
                if abs(right_score - left_score) < 0.1:
                    right_score, left_score = 0, 0
                elif right_score > left_score:
                    left_score = 0
                else:
                    right_score = 0
            logger.debug(f"Adjusted top_score: {top_score}, right_score: {right_score}, bottom_score: {bottom_score}, left_score: {left_score}.")
             封装结束，输出： top_score, right_score, bottom_score, left_score """
            top_score, right_score, bottom_score, left_score = \
                self._adjust_edge_score(sub_mask, main_box, edge_func, close_score)
            logger.debug(f"Adjusted Edge score. top_score: {top_score}, right_score: {right_score}, bottom_score: {bottom_score}, left_score: {left_score}.")

            """ 子步骤 4：计算基础构图关键点，找到距离参考点最近的点并根据主体掩码的边缘评分调整后得到对齐点 """
            """
            # 计算基础构图关键点
            if layout_mode == "auto":
                layout_mode = None

            # 使用 OptiComp.get_keypoints 方法根据画面形状计算基础构图关键点
            comp_kps = OptiComp.get_keypoints((pre_h, pre_w), composition=layout_mode, dtype=torch.float32)  # 需要指定 dtype，否则返回的是 numpy 数组
            logger.debug(f"Using 'OptiComp.get_keypoints' method Function got comp_kps: {comp_kps}.")

            # 从 comp_kps 中查找距离 reference_coord 最近的点，作为对齐点
            reference_coord = main_mass  # 使用 main_mass 作为参考点
            align_coord = filter_kps_by_alignment(comp_kps, reference_coord, align="auto", farthest=False)

            # 计算调整后的对齐点
            # 将标量的图像顶点 0, 0, pre_w, pre_h 转换为张量
            zero_tensor = torch.tensor(0, dtype=torch.float32, device="cpu")
            pre_w_tensor = torch.tensor(pre_w, dtype=torch.float32, device="cpu")
            pre_h_tensor = torch.tensor(pre_h, dtype=torch.float32, device="cpu")
            logger.debug(f"zero_tensor: {zero_tensor}, pre_w_tensor: {pre_w_tensor}, pre_h_tensor: {pre_h_tensor}")

            # 根据调整后的 edges_score 判定，调整对齐点
            ref_align_coord = align_coord.clone()
            logger.debug(f"ref_align_coord: {ref_align_coord}")
            if top_score > close_score:
                ref_align_coord[:, 1] = zero_tensor
            if right_score > close_score:
                ref_align_coord[:, 0] = pre_w_tensor
            if bottom_score > close_score:
                ref_align_coord[:, 1] = pre_h_tensor
            if left_score > close_score:
                ref_align_coord[:, 0] = zero_tensor
            logger.debug(f"align_coord: {align_coord}, ref_align_coord: {ref_align_coord}.")

            # 归一化对齐参考点 ref_align_coord
            norm_ref_align_coord = ref_align_coord / torch.tensor([pre_w, pre_h], dtype=torch.float32)
            logger.debug(f"norm_ref_align_coord: {norm_ref_align_coord}.")
            封装结束，_get_align_coord 输出： align_coord, ref_align_coord, norm_ref_align_coord """
            comp_kps, align_coord, ref_align_coord, norm_ref_align_coord = \
                self._get_align_coord((pre_h, pre_w), main_mass, layout_mode, (top_score, right_score, bottom_score, left_score), close_score)
            logger.debug(f"Composition data for image {i+1} comp_kps length: {len(comp_kps)}, align_coord: {align_coord}, ref_align_coord: {ref_align_coord}, norm_ref_align_coord: {norm_ref_align_coord}.")

            """ 子步骤 5：根据 layout_shot_scale 计算裁剪宽高 """
            # 5.1 根据 layout_shot_scale 设置预期目标形状
            direction = layout_shot_scale.lower()
            if "keep" in direction:
                pre_dst_shape = (pre_h, pre_w)
            elif "empty" in direction:
                pre_dst_shape = (main_h / 0.382, main_w / 0.382)
            elif "fill" in direction:
                pre_dst_shape = (main_h / 0.9, main_w / 0.9)
            elif "retain" in direction:
                pre_dst_shape = (main_h / 0.9, main_w / 0.9)
            else:
                pre_dst_shape = (main_h / 0.618, main_w / 0.618)

            # 调整预期目标宽高以符合最终的目标宽高比 wh_ratio （宽高比，而非长短边比）
            is_retain = "retain" in direction

            # 5.2 调整形状到目标宽高比，并按其坐标系恢复对齐点
            adj_shape = self._calculate_adjusted_shape(
                pre_shape=(pre_h, pre_w),
                pre_dst_shape=pre_dst_shape,
                target_shape=(target_height, target_width),
                wh_ratio=wh_ratio,
                is_retain=is_retain
            )
            adj_h, adj_w = adj_shape

            adj_dst_coord = norm_ref_align_coord * torch.tensor([adj_w, adj_h], dtype=torch.float32)
            
            # 5.3 获取参考坐标
            ref_coord = self._get_reference_coord(
                layout_mode=layout_mode,
                main_box=main_box,
                align_coord=align_coord,
                ref_align_coord=ref_align_coord,
                is_retain=is_retain
            )

            # 5.4 计算裁剪框
            int_crop_box = self._calculate_crop_box(
                dst_coord=adj_dst_coord,
                dst_shape=adj_shape,
                ref_coord=ref_coord,
                pre_shape=(pre_h, pre_w),
                is_retain=is_retain
            )

            # 5.5 差异化处理
            if is_retain:
                # retain模式特殊处理
                if not keep_background: # 如果不保留背景，则先应用主体掩码，否则切片后就没有形状一致的掩码了
                    pre_img = pre_img * sub_mask[..., None]
                
                # 裁剪并创建画布
                sliced_img = pre_img[:, int_crop_box[0,1]:int_crop_box[0,3], 
                                    int_crop_box[0,0]:int_crop_box[0,2], :]

                # 计算粘贴位置
                re_adj_box = get_box_by_coord_align((pre_h, pre_w), ref_coord, adj_dst_coord)
                re_adjusted_box = box_within_shape(re_adj_box, adj_shape)
                int_paste_box = re_adjusted_box.round().to(torch.int64)

                # 合成最终图像
                final_img = torch.zeros((1, adj_h, adj_w, 3))
                final_img[:, int_paste_box[0,1]:int_paste_box[0,3], 
                        int_paste_box[0,0]:int_paste_box[0,2], :] = sliced_img

                # 掩码处理
                final_mask = torch.zeros_like(final_img[..., 0])
                if not keep_background:
                    sliced_mask = sub_mask[:, int_crop_box[0,1]:int_crop_box[0,3],
                                            int_crop_box[0,0]:int_crop_box[0,2]]
                    final_mask[:, int_paste_box[0,1]:int_paste_box[0,3],
                            int_paste_box[0,0]:int_paste_box[0,2]] = sliced_mask
                    final_img = final_img * final_mask[..., None]
            else:
                # 非retain模式标准处理
                final_img, final_mask = self._post_process(
                    pre_img=pre_img,
                    crop_box=int_crop_box,
                    target_shape=(target_height, target_width),
                    keep_bg=keep_background,
                    sub_mask=sub_mask
                )

            composed_images.append(final_img)
            composed_masks.append(final_mask)
            crop_boxes.append(int_crop_box)

            # 如果 debug 为 True，绘制调试图像
            if debug:
                # 将 pre_img 转换为 numpy 数组
                pre_img_np = pre_img[0].cpu().numpy()  # 形状为 (h, w, c)
                # 将 int_crop_box 转换为 numpy 数组
                crop_box_np = int_crop_box[0].cpu().numpy()  # 形状为 (4,)
                # 将 comp_kps 转换为 numpy 数组
                comp_kps_np = comp_kps.cpu().numpy()  # 形状为 (n, 2)
                # 将 ref_align_coord 转换为 numpy 数组
                ref_align_coord_np = ref_align_coord[0].cpu().numpy()  # 形状为 (2,)
                # 将 main_mass 转换为 numpy 数组
                main_mass_np = main_mass[0].cpu().numpy() # 形状为 (2,)
                # 绘制调试图像
                debug_img = self.plot(pre_img_np, crop_box_np, comp_kps_np, ref_align_coord_np, main_mass_np)
                debug_img = OpsType.convert(debug_img, torch.float32)[None, ...]
                logger.debug(f"Debug is Ture. Output debug_img.shape: {debug_img.shape}, debug_img.dtype: {debug_img.dtype}")
                debug_images.append(debug_img)
            else:
                debug_images.append(pre_img)

        # 将处理后的图像、边界框组合成 batch 张量
        composed_image = torch.cat(composed_images, dim=0)
        composed_masks = torch.cat(composed_masks, dim=0)

        logger.info(f"{self.name} Finished. composed_image.shape: {composed_image.shape}, dtype: {composed_image.dtype}; target_width: {target_width}, target_height: {target_height}; debug_images length: {len(debug_images)}.")
        return (composed_image, composed_masks, target_width, target_height, target_width * target_height, debug_images, crop_boxes)

    def plot(self, image, crop_box, comp_kps, align_coord, main_mass):
        """
        绘制调试图像。

        参数：
            image (np.ndarray): 原始图像，形状为 (h, w, c)，数据类型为 float。
            crop_box (np.ndarray): 裁剪框，形状为 (4,)，格式为 [x_min, y_min, x_max, y_max]。
            comp_kps (np.ndarray): 构图关键点，形状为 (n, 2)，数据类型为 float。
            align_coord (np.ndarray): 参考对齐坐标，形状为 (2,)，格式为 [x, y]。
            main_mass (np.ndarray): 主体重心，形状为 (2,)，格式为 [x, y]。

        返回：
            
        """
        # 复制图像以避免修改原始数据
        debug_image = image.copy()

        # 绘制裁剪框（绿色）
        x_min, y_min, x_max, y_max = crop_box
        cv2.rectangle(debug_image, (int(x_min), int(y_min)), (int(x_max), int(y_max)), color=(0, 1, 0), thickness=2)  # 绿色

        # 绘制构图关键点（蓝色）
        for kp in comp_kps:
            x, y = int(kp[0]), int(kp[1])
            cv2.circle(debug_image, (x, y), radius=5, color=(0, 0, 1), thickness=-1)  # 蓝色

        # 绘制参考对齐坐标（青色）
        x, y = int(align_coord[0]), int(align_coord[1])
        cv2.circle(debug_image, (x, y), radius=5, color=(0, 1, 1), thickness=-1)  # 青色

        # 绘制主体重心（红色）
        x, y = int(main_mass[0]), int(main_mass[1])
        cv2.circle(debug_image, (x, y), radius=5, color=(1, 0, 0), thickness=-1)  # 红色

        return debug_image


class MakeForeground(OptiComp):
    """
    构建前景图像。
    """
    def __init__(self):
        self.name = self.__class__.__name__
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_1": ("IMAGE",),
                "megapixels": ("FLOAT", {"default": 1.0, "min": 0.001, "max": 100.0, "step": 0.001,},),
                "aspect_ratio": (OpsResize.RATIOS,),
                "orientation": (OpsResize.ORIENTATION,),
                "fit_to_edge": (["auto", "top", "right", "bottom", "left", "topright", "topleft", "bottomright", "bottomleft"],),
                "width_limit": ("FLOAT", {"default": 0.75, "min": 0.01, "max": 1.00, "step": 0.01,},),
                "height_limit": ("FLOAT", {"default": 0.62, "min": 0.01, "max": 1.00, "step": 0.01,},),
                "debug": ("BOOLEAN", {"default": False}),
        },
            "optional": {
                "mask_1": ("MASK",),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "BOX")
    RETURN_NAMES = ("fg_slice_image", "fg_sub_mask", "fg_convex_mask", "fg_stitch_box")
    FUNCTION = "run"
    CATEGORY = category_global

    @staticmethod
    def _resolve_target_size(image, megapixels, aspect_ratio, orientation):
        """由声明面三元组折算目标宽高。

        来源：复用 ``OptiComp._prepare`` 的底层调用形态
        ``OpsShape.by_res_ratio``（``operations/shape.py``），以输入图像
        ``(H, W)`` 为 ``ref_shape``；``orientation="auto"`` 时由
        ``by_res_ratio`` 按 ``ref_shape`` 方向兜底，本方法不另写方向逻辑。

        返回 ``(target_width, target_height)``（``by_res_ratio`` 返回
        ``(h, w)``，此处拆包后按宽、高顺序返回）。
        """
        height, width = image.shape[1], image.shape[2]
        target_resolution = int(megapixels * 1e6)
        target_height, target_width = OpsShape.by_res_ratio(
            target_resolution, aspect_ratio, ref_shape=(height, width),
            orientation=orientation, unit=32,
        )
        return target_width, target_height

    def run(self, image_1, megapixels, aspect_ratio, orientation, fit_to_edge, width_limit, height_limit, debug=False, mask_1=None, edges=None):
        """
        处理输入图像并返回裁剪后的图像和掩码。

        参数（与 ``INPUT_TYPES`` 同名同序；``megapixels`` / ``aspect_ratio``
        / ``orientation`` 经 ``_resolve_target_size`` 折算为内部
        ``target_width`` / ``target_height``）:
            image_1 (torch.Tensor): 输入前景图像，形状为 (B, H, W, C)，类型为 float32。
            megapixels (float): 目标分辨率（百万像素）。
            aspect_ratio (str): 目标宽高比。
            orientation (str): 目标方向，``"auto"`` 时按输入图像方向兜底。
            fit_to_edge (str): 贴边对齐方式（八值域）；对齐只由本参数与
                边缘/重心评分决定，本节点不消费构图模式（故无 ``layout_mode`` 声明）。
            width_limit (float): 宽度限制比例，为 0 或 >=1 时归一为 1（不限制）。
            height_limit (float): 高度限制比例，为 0 或 >=1 时归一为 1（不限制）。
            debug (bool): 诊断日志开关，仅控制关键行日志等级，不改变计算结果。
            mask_1 (torch.Tensor, optional): 输入掩码，形状为 (B, H, W)，类型为 float32。
                可选参数，默认为 None；缺省时按图像通道生成掩码。
            edges (torch.Tensor, optional): 内部参数，非 UI 输入。形状为
                (B, 4, 4)，仅供内部/测试注入；默认为 None 时由
                ``FitStraightEdge().fit`` 兜底拟合。

        返回:
            tuple: (切片的前景图像, 缩放到目标宽高并定位好前景位置的掩码，将前景图像贴入目标图的边界框)。
        """
        target_width, target_height = self._resolve_target_size(
            image_1, megapixels, aspect_ratio, orientation)
        if debug:
            logger.info(f"{self.name} debug enabled; target {target_width}x{target_height}.")
        # 首部局部别名：算法体保持既有 fg_image / mask 命名，不大面积改写。
        fg_image = image_1
        mask = mask_1
        logger.debug(f"{self.name} fg_image.shape: {fg_image.shape}, dtype: {fg_image.dtype}.")
        if not isinstance(fg_image, torch.Tensor) or fg_image.dtype != torch.float32 or fg_image.ndim != 4:
            raise ValueError("Invalid input image format.")

        B, H, W, C = fg_image.shape
        # 如果提供了mask，直接使用；否则根据image的C通道生成mask
        if mask is None:
            if C == 4:
                mask = fg_image[:, :, :, 3]  # 提取第四个通道作为mask
                logger.info(f"{self.name} Using Alpha Channel as mask.")
            elif C == 3:
                mask = fg_image.mean(dim=-1)  # 合并三个通道并求平均值作为mask
                logger.info(f"{self.name} Using mean of RGB channels as mask.")
            else:
                raise ValueError(f"{self.name} Unsupported number of channels in the image.")
            filtered_image = fg_image.clone()
        else:
            logger.debug(f"{self.name} mask.shape: {mask.shape}, dtype: {mask.dtype}.")
            filtered_image = fg_image.clone() * mask[..., None] # 将掩码应用到图像上

        # 第一步：图形学数据准备
        # 计算掩码最大非零区域，及其边界框
        nonzero_threshold = 4e-3
        VA = OpsMask.validate(mask)
        retained_mask = OpsMask.retain_nonzero(mask, threshold=nonzero_threshold, validity=VA)  # 调用 OpsMask 类的 retain_nonzero 方法，提取最大非零区域的掩码
        logger.debug(f"{self.name} mask shape: {mask.shape}, dtype: {mask.dtype}; retained_mask shape: {retained_mask.shape}, dtype: {retained_mask.dtype}.")
        nonzero_box = OpsMask.nonzero_box(retained_mask, threshold=nonzero_threshold, validity=VA)  # 调用 OpsMask 类的 nonzero_box 方法，提取最大非零区域的边界框
        logger.debug(f"{self.name} nonzero_box: {nonzero_box}.")

        # 将掩码转换为凸包掩码，并计算其重心
        convex_hull_mask = OpsMask.convex_hull_mask(retained_mask, validity=VA)  # 调用 OpsMask 类的 convex_hull_mask 方法，提取最大非零区域的凸包掩码
        logger.debug(f"{self.name} convex_hull_mask shape: {convex_hull_mask.shape}, dtype: {convex_hull_mask.dtype}.")
        # 空批次兜底：OpsMask.mass_center 对无非零像素的批次以裸 list 赋值
        # center_coord[invalid_indices] = [width / 2, height / 2]，torch 高级
        # 索引赋值不接受 list 而抛 TypeError（根因在 utils 禁区，本类内兜底，
        # 不改算法语义）。仅对含非零像素的批次调 mass_center，空批次按其原意
        # 填图像中心 (W / 2, H / 2)；全有非零时走原调用路径。
        has_nonzero = (convex_hull_mask.reshape(B, -1) > nonzero_threshold).any(dim=1)
        if bool(has_nonzero.all()):
            nonzero_mass_center = OpsMask.mass_center(convex_hull_mask, validity=VA)
        else:
            nonzero_mass_center = torch.zeros((B, 2), dtype=torch.float32, device=fg_image.device)
            nonzero_mass_center[:, 0] = W / 2
            nonzero_mass_center[:, 1] = H / 2
            valid_indices = has_nonzero.nonzero(as_tuple=True)[0]
            if valid_indices.numel() > 0:
                nonzero_mass_center[valid_indices] = OpsMask.mass_center(convex_hull_mask[valid_indices])

        # 第二步：计算边缘评分
        mass_score = eval_mass_score(nonzero_mass_center, nonzero_box, device=fg_image.device)  # 上右下左四个方向的重心偏移评分
        # 上右下左四个方向的边缘线段评分，如果没有边缘线段，则评分为(4,)的零张量
        if edges is None:
            # 空批次兜底：FitStraightEdge.fit 对无凸包点的批次以 numpy 占位
            # 混入 edge_list，torch.stack 抛 TypeError（根因在 util_nodes
            # 禁区，本类内兜底）。仅对含非零像素的批次拟合，空批次填其原意
            # 的 NaN (4, 4) 占位；全有非零时走原调用路径。
            if bool(has_nonzero.all()):
                edges = FitStraightEdge().fit(convex_hull_mask)[0]
            else:
                edges = torch.full((B, 4, 4), float("nan"), dtype=torch.float32, device=fg_image.device)
                valid_indices = has_nonzero.nonzero(as_tuple=True)[0]
                if valid_indices.numel() > 0:
                    edges[valid_indices] = FitStraightEdge().fit(convex_hull_mask[valid_indices])[0]
        edge_score = eval_edge_score(edges, nonzero_box, device=fg_image.device)
        final_score = mass_score + edge_score # 最终评分

        # 第三步：根据评分决定贴边对齐方式
        aligns = []
        for b in range(B):
            # 水平对齐决策
            if fit_to_edge and "left" in fit_to_edge:
                align_h = "left"
            elif fit_to_edge and "right" in fit_to_edge:
                align_h = "right"
            else:
                align_h = "right" if final_score[b][1] > final_score[b][3] else "left"

            # 垂直对齐决策
            if fit_to_edge and "top" in fit_to_edge:
                align_v = "top"
            elif fit_to_edge and "bottom" in fit_to_edge:
                align_v = "bottom"
            else:
                align_v = "top" if final_score[b][0] > final_score[b][2] else "bottom"

            aligns.append(align_v + align_h)
        # 将 aligns 转换为张量（如果需要），或者保持为列表形式以供后续使用
        align_tensor = torch.tensor([1 if a == "bottomright" else 0 for a in aligns], device=fg_image.device)
        if edges is not None:
            logger.debug(f"{self.name} align decisions: {aligns}")
        else:
            logger.debug(f"{self.name} align decisions based on offset: {aligns}")

        # 处理 width_limit 和 height_limit 参数，将其转换为对应目标宽高的整数，并限制在有效范围内
        width_limit = 1 if width_limit <= 0 or width_limit >=1 else width_limit
        limit_w = int(target_width * width_limit)
        height_limit = 1 if height_limit <= 0 or height_limit >=1 else height_limit
        limit_h = int(target_height * height_limit)

        # 应用 box 切片 image 和 mask 的非零区域，并计算前景图像切片在目标图像中的 box
        fg_sliced_images = []
        fg_limit_masks = []
        fg_sub_masks = []
        fg_boxes = []

        for b in range(B):
            x_min, y_min, x_max, y_max = map(int, nonzero_box[b])
            box_w, box_h = x_max - x_min, y_max - y_min

            # 如果没有非零元素，则跳过该批次
            if box_w <= 1 or box_h <= 1:
                sliced_image = OpsResize.crop_center(filtered_image[b], target_width, target_height)
                final_sub_mask = torch.zeros((target_height, target_width), dtype=torch.float32)
                final_limit_mask = torch.zeros((target_height, target_width), dtype=torch.float32)
                final_box = torch.tensor([0, 0, 1, 1], dtype=torch.float32)
            else:
                slice_col = slice(y_min, y_max + 1)
                slice_row = slice(x_min, x_max + 1)

                # 切片图像和掩码
                sliced_image = filtered_image[b, slice_col, slice_row, :]
                sliced_sub_mask = retained_mask[b, slice_col, slice_row]
                sliced_convex_mask = convex_hull_mask[b, slice_col, slice_row]
                # 如果按黄金分割，则计算掩码重心
                # if "golden" in to_edges:
                #     sliced_mass = OpsMask.mass_center(sliced_sub_mask)[0]
                #     logger.debug(f"mass center: {sliced_mass}")
                # 将切片图像和掩码调整为限定大小
                if aligns[b] == "topleft":
                    limit_mask = OpsResize.fill_topleft(sliced_convex_mask, limit_w, limit_h)
                    # 如果指定黄金分割贴边，则按方向和比俪进行预填充
                    # pre_fill_width = limit_w if "close" in to_edges or "left" in align else int(box_w + target_width * (1-0.618) - sliced_mass[0].item())
                    # pre_fill_height = limit_h if "close" in to_edges or "top" in align else int(box_h + target_height * (1-0.618) - sliced_mass[1].item())
                    # logger.debug(f"pre_fill_width: {pre_fill_width}, pre_fill_height: {pre_fill_height}")
                    # pre_fill_mask = OpsResize.align_bottomright(limit_mask, pre_fill_width, pre_fill_height)
                    
                    final_limit_mask = OpsResize.align_topleft(limit_mask, target_width, target_height)
                    sub_mask = OpsResize.fill_topleft(sliced_sub_mask, limit_w, limit_h)
                    final_sub_mask = OpsResize.align_topleft(sub_mask, target_width, target_height)
                    final_box = torch.Tensor([x_min, y_min, target_width, target_height])
                elif aligns[b] == "topright":
                    limit_mask = OpsResize.fill_topright(sliced_convex_mask, limit_w, limit_h)
                    final_limit_mask = OpsResize.align_topright(limit_mask, target_width, target_height)
                    sub_mask = OpsResize.fill_topright(sliced_sub_mask, limit_w, limit_h)
                    final_sub_mask = OpsResize.align_topright(sub_mask, target_width, target_height)
                    final_box = torch.Tensor([target_width - x_max, y_min, target_width, target_height])
                elif aligns[b] == "bottomleft":
                    limit_mask = OpsResize.fill_bottomleft(sliced_convex_mask, limit_w, limit_h)
                    final_limit_mask = OpsResize.align_bottomleft(limit_mask, target_width, target_height)
                    sub_mask = OpsResize.fill_bottomleft(sliced_sub_mask, limit_w, limit_h)
                    final_sub_mask = OpsResize.align_bottomleft(sub_mask, target_width, target_height)
                    final_box = torch.Tensor([x_min, target_height - y_max, target_width, target_height])
                elif aligns[b] == "bottomright":
                    limit_mask = OpsResize.fill_bottomright(sliced_convex_mask, limit_w, limit_h)
                    final_limit_mask = OpsResize.align_bottomright(limit_mask, target_width, target_height)
                    sub_mask = OpsResize.fill_bottomright(sliced_sub_mask, limit_w, limit_h)
                    final_sub_mask = OpsResize.align_bottomright(sub_mask, target_width, target_height)
                    final_box = torch.Tensor([target_width - x_max, target_height - y_max, target_width, target_height])
                else: # 抛出异常
                    raise ValueError(f"{self.name} Invalid align value. Must be 'topleft', 'topright', 'bottomleft', or 'bottomright'.")
            fg_sliced_images.append(sliced_image)
            fg_limit_masks.append(final_limit_mask)
            fg_sub_masks.append(final_sub_mask)
            fg_boxes.append(final_box)

        if len(fg_sliced_images) > 0:
            # 找出最大宽度和高度
            max_width = max(sliced_image.shape[1] for sliced_image in fg_sliced_images)
            max_height = max(sliced_image.shape[0] for sliced_image in fg_sliced_images)

            # 如果批次数量大于1，则调整每个图像的大小
            if len(fg_sliced_images) > 1:
                resized_images = []
                for slice_image in fg_sliced_images:
                    # OpsResize.align_topleft 是一个假设存在的函数，用于调整图像大小并对齐到左上角
                    resized_image = OpsResize.align_topleft(slice_image, max_width, max_height)
                    resized_images.append(resized_image)
                fg_sliced_images = resized_images

            # 将调整后的图像堆叠成一个张量
            stacked_images = torch.stack(fg_sliced_images, dim=0)
        else:
            stacked_images = torch.empty((0, 3, max_height, max_width), dtype=torch.float32, device=fg_image.device)

        return stacked_images, torch.stack(fg_sub_masks, dim=0), torch.stack(fg_limit_masks, dim=0), torch.stack(fg_boxes, dim=0)


from .vision_algorithm.composition import VisionComposition
class ImageCompositionOptimization(VisionComposition):
    def __init__(self):
        print(f"🟣 进入 ImageCompositionOptimization 初始化")
        super().__init__()  # 必须显式调用
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "birefnet_model": ("BIREFNET",),
                "image_1": ("IMAGE",),
                "megapixels": ("FLOAT", {"default": 1.00, "min": 0.01, "max": 100.00, "step": 0.01}),
                "aspect_ratio": (OpsResize.RATIOS,),
                "orientation": (OpsResize.ORIENTATION,),
                "layout_mode": (cls.NORM_MODES,),
                "layout_shot_scale": (cls.NORM_SHOTS,),
                "ultimate_strategy": (cls.NORM_STRATEGIES,),
                "auto_edge_fit": ("BOOLEAN", {"default": True}),
                "keep_background": ("BOOLEAN", {"default": True}),
                "face_box_scale": ("FLOAT", {"default": 1.50, "min": 1.0, "max": 3.0, "step": 0.05}),
                "scale_bias": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
                "debug": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "face_detect_model": ("FACEDETECTION",),
                "mask_1": ("MASK",),
                "image_2": ("IMAGE",),
                "mask_2": ("MASK",),
                "image_3": ("IMAGE",),
                "mask_3": ("MASK",),
                "image_4": ("IMAGE",),
                "mask_4": ("MASK",),
                "edge_fit_threshold": ("FLOAT", {"default": 0.30, "min": 0.01, "max": 1.00, "step": 0.01}),
                "max_pre_side_length": ("INT", {"default": 4096, "min": 256, "max": 8192, "step": 64})
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "INT", "INT", "INT", "IMAGE", "BOX",)
    RETURN_NAMES = ("composed_image", "composed_mask", "width", "height", "resolution", "debug_or_pre_images", "crop_boxes",)
    OUTPUT_IS_LIST=(False, False, False, False, False, True, True,)

    FUNCTION = "run"
    CATEGORY = category_global

    def run(self, birefnet_model, image_1, megapixels, aspect_ratio, orientation, layout_mode, layout_shot_scale, ultimate_strategy, 
            auto_edge_fit=True, keep_background=True, face_box_scale=1.50, scale_bias=0.1, debug=False,
            face_detect_model=None,  # 只要输入模型就会进行人脸处理
            image_2=None, image_3=None, image_4=None, 
            mask_1=None,  mask_2=None, mask_3=None, mask_4=None,
            edge_fit_threshold=0.3, max_pre_side_length=4096
            ):
        """ 步骤 1：准备基础数据 """
        # 将所有图像和掩码组织为动态列表
        images = [image_1, image_2, image_3, image_4]
        masks = [mask_1, mask_2, mask_3, mask_4]

        # 准备基础数据
        single_images, single_masks, single_shapes, target_shape, wh_ratio, pre_resolution, min_shape, max_shape, norm_mode_kps = \
            self._prepare(images, masks, megapixels, aspect_ratio, layout_mode, orientation, max_pre_side_length)
        target_h, target_w = target_shape

        # 实例化外部类，并获取其方法
        seg_model = birefnet_model
        seg_func = _birefnet_rem_bg()  # 分割图像主体类（惰性访问 predict/birefnet 后端）
        edge_func = FitStraightEdge().fit  # 边缘拟合类（当前类输出顺序为上右下左），可以直接在上级类中调用，无需在这里实例化。
        face_det_func = None if face_detect_model is None else face_detect_model.predict  # 人脸检测类加载完模型的推理实例。
        logger.info(f"{self.name} Step 1 finished: Prepared finished.")
        logger.debug(f"{self.name} single_images length:{len(single_images)}, single_masks length:{len(single_masks)}, single_shapes length:{len(single_shapes)}, \n \
                    pre_resolution:{pre_resolution}, wh_ratio:{wh_ratio}, (target_height:{target_h}, target_width:{target_w})")

        # 步骤 1.5（B5）：首次轮次预取全部预处理图，按 pre_process 返回的 (pre_h, pre_w) 分组
        # 一次 seg_func 调用，按原索引散回。保真 HEAD 行为（审计 B1）：_get_sub_data 的
        # raw-mask 优先分支为死代码、seg_func 在 HEAD 对本入口恒被调用，故首次轮次
        # 预取集合 = 全部图像，不按 raw mask 排除；尺寸不符警告仍在预取阶段触发。
        # 二次 process_subject（match_ratio > 1，见下）保持逐图，不纳入预取。
        _prefetched_pre_masks = {}
        _pre_groups = {}
        for _i, (_img, _mask, _shape) in enumerate(zip(single_images, single_masks, single_shapes)):
            _img = _img if isinstance(_img, torch.Tensor) else OpsType.convert(_img, torch.float32, "cpu")
            _pre_img, _pre_h, _pre_w = self.pre_process(_img, _shape, pre_resolution=pre_resolution, pre_shape=None)
            if _mask is not None:
                _mask_h, _mask_w = _mask.shape[1], _mask.shape[2]
                _img_h, _img_w = _shape[0], _shape[1]
                if _mask_h != _img_h or _mask_w != _img_w:
                    logger.warning(f"Mask shape {_mask_h}x{_mask_w} does not match image shape {_img_h}x{_img_w}")
            _pre_groups.setdefault((_pre_h, _pre_w), []).append(_i)
        for (_pre_h, _pre_w), _group_idx in _pre_groups.items():
            _batch = torch.cat([self.pre_process(
                single_images[_i] if isinstance(single_images[_i], torch.Tensor) else OpsType.convert(single_images[_i], torch.float32, "cpu"),
                single_shapes[_i], pre_resolution=pre_resolution, pre_shape=None)[0] for _i in _group_idx], dim=0)
            _, _batch_masks = seg_func(seg_model, _batch)
            for _slot, _i in enumerate(_group_idx):
                _prefetched_pre_masks[_i] = _batch_masks[_slot:_slot + 1]

        """ 循环处理 single_images 中的每一幅图像 """
        crop_boxes = []
        debug_images = []
        optimized_image = torch.zeros((len(single_images), target_h, target_w, 3), dtype=torch.float32, device="cpu")
        optimized_mask = torch.zeros((len(single_images), target_h, target_w), dtype=torch.float32, device="cpu")

        for i, (img, mask, shape) in enumerate(zip(single_images, single_masks, single_shapes)):
            """ 步骤 2：预处理图像 """
            img = img if isinstance(img, torch.Tensor) else OpsType.convert(img, torch.float32, "cpu")
            pre_img, pre_h, pre_w = self.pre_process(img, shape, pre_resolution=pre_resolution, pre_shape=None)
            logger.info(f"{self.name} Step 2 finished: Preprocessed image shape: {pre_img.shape}, pre_h:{pre_h}, pre_w:{pre_w}.")

            """ 步骤 3：主体预测分析 """
            sub_mask, sub_box, sub_w, sub_h, sub_area, sub_mass, norm_align_coord, norm_sub_mass, norm_face_box = self.process_subject(
                    pre_img=pre_img,
                    norm_mode_kps=norm_mode_kps,
                    seg_model=seg_model,
                    seg_func=seg_func,
                    mask=mask,
                    img_shape=shape,
                    face_det_func=face_det_func,
                    face_box_scale=face_box_scale,
                    pre_mask=_prefetched_pre_masks[i],
                    pre_mask_prefetched=True,
                )
            logger.info(f"{self.name} Step 3 finished: Subject mask shape: {sub_mask.shape}, sub_box: {sub_box}, sub_w:{sub_w}, sub_h:{sub_h}, \
                        sub_area:{sub_area}, sub_mass:{sub_mass}, norm_align_coord:{norm_align_coord}, norm_sub_mass:{norm_sub_mass}, norm_face_box:{norm_face_box}.")

            """ 步骤 4：镜头/景别匹配及策略约束 """
            edges = None
            if auto_edge_fit: 
                edges = edge_func(sub_mask)[0]
            logger.debug(f"{self.name} Step 4 finished: Has edges: {edges is not None}.")
            match_shot_scale, match_ratio, (match_h, match_w), match_crop_box, norm_crop_box, match_paste_box = self.calc_match_data(
                layout_shot_scale, scale_bias, ultimate_strategy, sub_mask, sub_box, (sub_h, sub_w), sub_mass, sub_area, norm_face_box, 
                target_shape, shape, norm_align_coord, wh_ratio, 
                bias=scale_bias, edges=edges, edge_fit_threshold=edge_fit_threshold, dtype=torch.float32)
            logger.info(f"Step 4: Blend strategy and Shot Scale. match_scale: {match_shot_scale}, match_ratio: {match_ratio}, match_shape: {match_h, match_w}, match_crop_box: {match_crop_box}, norm_crop_box: {norm_crop_box}, match_paste_box: {match_paste_box}")
            # 如果匹配景别缩放比大于 1，则放大重新执行 步骤 2、3
            if match_ratio > 1:
                # 重新执行 步骤 2：预处理图像
                pre_img, pre_h, pre_w = self.pre_process(img, shape, pre_resolution=None, pre_shape=(match_h, match_w))  # 这里必须要输入 pre_shape 参数，用于与原图进行比较
                # 重新执行 步骤 3：主体预测分析
                sub_mask, sub_box, sub_w, sub_h, sub_area, sub_mass, norm_align_coord, norm_sub_mass, norm_face_box = self.process_subject(
                        pre_img=pre_img,
                        norm_mode_kps=norm_mode_kps,
                        seg_model=seg_model,
                        seg_func=seg_func,
                        mask=mask,
                        img_shape=shape,
                        face_det_func=face_det_func,
                        face_box_scale=face_box_scale,
                    )
                if sub_mass is None:
                    sub_mass = torch.tensor([pre_w / 2,pre_h / 2], dtype=torch.float32)
            logger.info(f"Step 4 finished: pre_img.shape: {pre_img.shape}, sub_box: {sub_box}, sub_w: {sub_w}, sub_h: {sub_h}, sub_area: {sub_area}, sub_mass: {sub_mass}, match_ratio: {match_ratio}")
            # 按实际的预处理尺寸逆归一化裁剪框
            crop_box = OpsBox.denorm(norm_crop_box, (pre_h, pre_w))
            logger.info(f"Step 4 finished: crop_box: {crop_box}, match_crop_box: {match_crop_box}, norm_crop_box: {norm_crop_box}, norm_face_box: {norm_face_box}.")

            """ 步骤 5：应用裁剪粘贴 """
            crop_h, crop_w = crop_box[:,3] - crop_box[:,1], crop_box[:,2] - crop_box[:,0]
            paste_h, paste_w = match_paste_box[:,3] - match_paste_box[:,1], match_paste_box[:,2] - match_paste_box[:,0]
            logger.info(f"Step 5: crop_box: {crop_box}, pre_h: {pre_h}, pre_w: {pre_w}, crop_h: {crop_h}, crop_w: {crop_w}, paste_h: {paste_h}, paste_w: {paste_w}")

            if crop_h > pre_h or crop_w > pre_w:
                scale_ratio = max(pre_h / crop_h, pre_w / crop_w)
                crop_box *= scale_ratio
            # crop_box 和 paste_box 的坐标取整
            # crop_box = crop_box.to(torch.int)
            c_y1 = int(crop_box[:,1].item())
            c_y2 = int(crop_box[:,3].item())
            c_x1 = int(crop_box[:,0].item())
            c_x2 = int(crop_box[:,2].item())
            crop_h, crop_w = c_y2 - c_y1, c_x2 - c_x1
            p_y1 = int(match_paste_box[:,1].item())
            p_y2 = int(match_paste_box[:,3].item())
            p_x1 = int(match_paste_box[:,0].item())
            p_x2 = int(match_paste_box[:,2].item())
            paste_h, paste_w = p_y2 - p_y1, p_x2 - p_x1
            logger.debug(f"Step 5: crop_box: {crop_box}, c_y1: {c_y1}, c_y2: {c_y2}, c_x1: {c_x1}, c_x2: {c_x2}, crop_h: {crop_h}, crop_w: {crop_w}, pre_h: {pre_h}, pre_w: {pre_w}")
            logger.debug(f"Step 5: match_paste_box: {match_paste_box}, p_y1: {p_y1}, p_y2: {p_y2}, p_x1: {p_x1}, p_x2: {p_x2}, paste_h: {paste_h}, paste_w: {paste_w}")
            # 按 crop_box 裁剪 pre_img，并调整尺寸到 (paste_h, paste_w)，得到 paste_img
            logger.debug(f"Step 5: pre_img.shape: {pre_img.shape}, sub_mask.shape: {sub_mask.shape}")
            crop_img = pre_img[:, c_y1:c_y2, c_x1:c_x2, :]
            crop_mask = sub_mask[:, c_y1:c_y2, c_x1:c_x2]
            if not keep_background:
                apply_mask = crop_mask[..., None]
                crop_img = crop_img * apply_mask
            # 应当在第6步之后，裁剪形状和粘贴形状一致
            logger.debug(f"crop_img.shape: {crop_img.shape}, crop_mask.shape: {crop_mask.shape}, pre_img.shape: {pre_img.shape}, sub_mask.shape: {sub_mask.shape}")
            paste_img = OpsResize.just_resize(crop_img, paste_w, paste_h)
            paste_mask = OpsResize.just_resize(crop_mask, paste_w, paste_h, is_mask=True)
            # 按 paste_box 将 crop_img 更新到 (b,h,w,c) 的 optimized_image 和 (b,h,w) 的 optimized_mask 对应的 batch 中

            # 使用提取的整数索引进行切片
            optimized_image[i, p_y1:p_y2, p_x1:p_x2, :] = paste_img
            optimized_mask[i, p_y1:p_y2, p_x1:p_x2] = paste_mask
            #optimized_image[i, match_paste_box[0][1]:match_paste_box[0][3], match_paste_box[0][0]:match_paste_box[0][2],:] = paste_img  # 如果出现形状不一致的话，再用 paste_img
            #optimized_mask[i, match_paste_box[0][1]:match_paste_box[0][3], match_paste_box[0][0]:match_paste_box[0][2]] = paste_mask  # paste_mask
            crop_boxes.append(crop_box)
            """ 步骤 6：数据可视化 """
            if debug:
                debug_img = FormatImage.to_np(pre_img.clone(), "hwc", np.float32)  # cv2 需要 hwc 形状的 numpy 图像
                debug_mask = FormatMask.to_np(sub_mask.clone(), "hwc", np.float32)
                logger.debug(f"debug_img.shape: {debug_img.shape}, debug_mask.shape: {debug_mask.shape}.")
                debug_img *= (debug_mask + 1) / 2
                # 绘制 crop_box 为绿色
                debug_img = cv2.rectangle(debug_img, (c_x1, c_y1), (c_x2, c_y2), (0, 1.0, 0), 2)  # 绿色
                # 绘制所有构图关键点为蓝色
                debug_kps = super().get_kps((1,1), mode="all", dtype=np.float32)
                debug_kps = OpsCoord.denorm_from_box(debug_kps, crop_box, np.float32)
                logger.debug(f"debug_kps: {debug_kps}")
                for i, kps in enumerate(debug_kps):
                    debug_img = cv2.circle(debug_img, (int(kps[0].item()), int(kps[1].item())), 5, (0, 0, 1.0), -1)  # 蓝色
                # 绘制调整后的对齐点为红色
                debug_align_coord = OpsCoord.denorm_from_box(norm_align_coord, crop_box, np.float32)[0]  # 因为始终目标图的 align_coord 和 sub_mass 是对齐的，所以在预处理图绘制使用 sub_mass
                logger.debug(f"debug_align_coord: {debug_align_coord}")
                debug_img = cv2.circle(debug_img, (int(debug_align_coord[0]), int(debug_align_coord[1])), 4, (0, 1.0, 1.0), -1)  # 青色
                # 绘制主体重心点为黄色
                debug_mass =  OpsCoord.denorm(norm_sub_mass, (pre_h, pre_w), np.float32)[0]
                logger.debug(f"debug_mass: {debug_mass}")
                debug_img = cv2.circle(debug_img, (int(debug_mass[0]), int(debug_mass[1])), 3, (1.0, 1.0, 0), -1)  # 黄色
                debug_img = OpsType.convert(debug_img, torch.float32)[None, ...]  # 转换为 (b,h,w,c)
            else:
                debug_img = pre_img
            debug_images.append(debug_img)
        return (optimized_image, optimized_mask, target_w, target_h, target_h*target_w, debug_images, crop_boxes)


class GetInContextResource:
    def __init__(self):
        self.name = self.__class__.__name__

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                     "image": ("IMAGE", ),
                     "gen_direction": (["auto", "top", "right", "bottom", "left"], ),
        }}

    RETURN_TYPES = ("IMAGE","MASK", "BOX")
    RETURN_NAMES = ("ic_image", "ic_mask", "crop_box")
    FUNCTION = "get"

    CATEGORY = category_global

    def get(self, image, gen_direction):
        logger.debug(f"{self.name} Input image shape: {image.shape}, dtype: {image.dtype}.")
        h, w = image.shape[1], image.shape[2]
        if gen_direction == "auto":
            gen_direction = "right" if h >= w else "bottom"
        ic_image = get_ic_image(image, direction=gen_direction)

        # 通过 ic_image 的非零区域创建 torch 的 ic_mask
        ic_mask = get_ic_mask((h, w), direction=gen_direction, dst_dtype=torch.float32)[None, ...]

        # 计算 ic_mask 的非零区域边界框
        crop_box = OpsMask.nonzero_box(ic_mask)

        return (ic_image, ic_mask, crop_box)
    
from .utils.augment import ImageAnomalySimulator

# 假设 ImageAnomalySimulator 已定义（或从其他模块导入）
# from your_module import ImageAnomalySimulator

class ImageAnomaly:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF}),
                "num_effects": ("INT", {"default": 3, "min": 1, "max": 5}),
                "intensity_min": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.1}),
                "intensity_max": ("FLOAT", {"default": 1.0, "min": -1.0, "max": 1.0, "step": 0.1}),
                "preserve_order": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "effect_name": (ImageAnomalySimulator._EFFECTS_ORDER+["none"], {}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    FUNCTION = "apply_anomaly"
    CATEGORY = "image/postprocessing"

    def apply_anomaly(
        self,
        image: torch.Tensor,
        seed: int,
        num_effects: int = 3,
        intensity_min: float = -1.0,
        intensity_max: float = 1.0,
        preserve_order: bool = False,
        effect_name: Union[str, List[str]] = ""
    ) -> Tuple[torch.Tensor, str]:
        logger.info(f"Applying anomaly: {num_effects=}, {intensity_min=}, {intensity_max=}, {preserve_order=}, {effect_name=}, {seed=}.")
        
        simulator = ImageAnomalySimulator(seed=seed)
        
        # 转换输入图像到 BGR uint8
        if isinstance(effect_name, str) and effect_name == "none":
            effect_list = None
        else:
            effect_list = effect_name if isinstance(effect_name, list) else [effect_name]

        # 转换图像格式
        logger.info(f"Converting STARTUP {image.shape=}.")
        image_np = OpsFormat.image(image, dst_format="bhwc", dst_dtype=np.uint8, copy=True)  # (B, H, W, 3), RGB
        # image_bgr = image_np[..., ::-1].copy()  # RGB -> BGR

        # 为所有 batch 预先生成效果和强度（只做一次！）
        effect_names, intensities = simulator.select_effects_and_intensities(
            effect_names=effect_list,
            num_effects=num_effects,
            intensity_min=intensity_min,
            intensity_max=intensity_max,
            preserve_order=preserve_order
        )
        
        # 格式化效果字符串: "glare(0.72)+noise(-0.31)+..."
        effects_str = "+".join([f"{name}({intensity:.2f})" for name, intensity in zip(effect_names, intensities)])
        logger.info(f"Selected effects: {effects_str}")

        # 应用到所有 batch
        for i in range(image_np.shape[0]):
            img = image_np[i]  # (H, W, 3)
            result = simulator.apply_effect(img, effect_names, intensities)
            image_np[i] = result  # 原地修改

        # 合并并转回 RGB float32
        output = OpsFormat.image(image_np, dst_format="bhwc", dst_dtype=torch.float32)

        string_arg = f"Anomaly_effect=[{effects_str}]_num={num_effects}_min={intensity_min}_max={intensity_max}_order={preserve_order}_seed={seed}"
        return (output, string_arg)
