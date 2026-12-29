import torch
from torchvision import ops
from torchvision import transforms as TT

import cv2
import numpy as np

import comfy.utils
from nodes import MAX_RESOLUTION
from .utils.mask_utils import OpsMask, convert_mass_factor_to_iterations, get_ic_mask, get_mask_max_inter, get_mask_inter, merge_masks, calc_mask_gravity, box_with_sym_gravity, get_mask_max_iou, gaussian_blur_mask
from .utils.image_utils import Plot, crop_by_box
from .utils.common_utils import OpsResize, box_to_xywh, box_from_xywh, box_from_mask, box_scale, validate_box, get_box_xywh, box_to_mask, box_to_square

import logging

# 设置日志记录器
# logger = logging.getLogger("MaskNodes")
# logger.propagate = False
# logger.setLevel(logging.DEBUG)
'''
NOTSET（0）：这是默认的日志级别，如果未显式设置日志级别，将使用此级别。通常，这意味着继承自父日志器的级别。
DEBUG（10）：详细的信息，通常仅在诊断问题时使用。
INFO（20）：确认一切按预期运行的消息。
WARNING（30）：表明有潜在问题的情况，但软件仍可正常运行。
ERROR（40）：发生错误，软件无法执行某些功能。
CRITICAL（50）：严重的错误，表明软件可能无法继续运行。
'''
# handler = logging.StreamHandler()
# formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# handler.setFormatter(formatter)
# logger.addHandler(handler)
from .utils.logger import logger

category_global = "HJH-Tools 🎨/Mask"

class GrowMaskAdv:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK",),
                "tapered_corners": ("BOOLEAN", {"default": True}),
                "expand_by": (["iteration_range", "factor"], {"default": "iteration_range"}),
            },
            "optional": {
                "iteration_range": ("INT", {"default": 0, "min": -MAX_RESOLUTION, "max": MAX_RESOLUTION, "step": 1}),
                "factor": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 5.0, "step": 0.01}),
            },
        }
    
    RETURN_TYPES = ("MASK",)
    FUNCTION = "expand_mask"
    
    CATEGORY = category_global

    def expand_mask(self, mask, expand_by, tapered_corners, iteration_range=None, factor=None):
        c = 0 if tapered_corners else 1
        kernel = np.array([[c, 1, c],
                           [1, 1, 1],
                           [c, 1, c]], dtype=np.uint8)  # 确保kernel为uint8类型
        mask = mask.cpu().numpy()  # 确保从torch.Tensor转换为numpy数组，并移到CPU上处理
        mask = mask.reshape((-1, mask.shape[-2], mask.shape[-1]))
        out = []
        
        for m in mask:
            output = (m * 255).astype(np.uint8)  # 转换为uint8，便于OpenCV处理
            foreground = np.sum(output > 0)
            if expand_by == "factor":
                # 使用用户提供的factor值，如果未提供则使用默认值 1
                actual_factor = factor if factor is not None else 1
                if actual_factor != 0:
                    iterations = convert_mass_factor_to_iterations(output, actual_factor, kernel)
                else:
                    # 如果 factor 为 0，直接返回没有前景的掩码
                    output = np.zeros_like(output)
                    
            elif expand_by == "iteration_range":
                # 使用用户提供的range值，如果未提供则使用默认值 0
                iterations = iteration_range if iteration_range is not None else 0
            
            if expand_by != "factor" or (expand_by == "factor" and factor != 0):
                # 确保迭代次数在合理范围内
                iterations = min(max(iterations, -MAX_RESOLUTION), MAX_RESOLUTION)
                if iterations < 0:
                    output = cv2.erode(output, kernel, iterations=iterations)
                else:
                    output = cv2.dilate(output, kernel, iterations=iterations)
                    
            output = output.astype(np.float32) / 255  # 转换回float并归一化
            output = torch.from_numpy(output)                
            out.append(output)
        return (torch.stack(out, dim=0),)


class ResizeMask:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                "mask": ("MASK", ),
                "width": ("INT", {"default": 512, "min": 1, "max": MAX_RESOLUTION}),
                "height": ("INT", {"default": 512, "min": 1, "max": MAX_RESOLUTION}),
                }
                }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "resize_mask"
    CATEGORY = category_global
    
    def resize_mask(self, mask, width, height):
        width = min(width, MAX_RESOLUTION)
        height = min(height, MAX_RESOLUTION)
        
        _,h,w = mask.shape[:3]
        size = [height,width]
        if h != height or w != width:
            logger.debug(f"Resizing mask from {mask.shape} to {size}")
            _resize = TT.Resize(size)
            mask = _resize(mask)
        logger.warning(f"Resized mask shape: {mask.shape}, dtype: {mask.dtype}")

        return mask


class MaskToBox:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mask": ("MASK", ),
                }}

    RETURN_TYPES = ("BOX",)
    RETURN_NAMES = ("box",)
    FUNCTION = "make_box"
    
    CATEGORY = category_global

    def make_box(self, mask):
        """
        优化后的掩码转边界框方法，考虑了Alpha通道反转和稀疏掩码的处理。
        logger.debug("Input mask shape:", mask.shape)
        mask = mask.squeeze(0)  # 移除不必要的批次维度，确保掩码为二维
        logger.debug("Squeezed mask shape:", mask.shape)
        
        # 确保优化考虑Alpha通道反转的情况
        if mask.min().item() >= 0.5:  # 假设如果大部分值接近1，可能为反转的Alpha通道
            mask = 1 - mask  # 还原，确保非零值代表有效区域
            logger.debug("1 - mask shape:", mask.shape)
        
        # 寻找非零元素的索引，增加对稀疏掩码的容忍，通过设置最小点数阈值
        min_points = 5  
        indices = torch.nonzero(mask, as_tuple=False)  # 直接返回张量
        
        if indices.numel() < min_points * 2:  # 每个坐标有两个值(x,y)，所以乘以2
            logger.debug("Too few non-zero points found, returning default box.")
            # 根据实际需求返回全图的边界或特定处理
            return [(0, 0, mask.shape[1], mask.shape[0])]
        
        # 提取边界框坐标
        xmin, ymin = indices[:, 1].min().item(), indices[:, 0].min().item()
        xmax, ymax = indices[:, 1].max().item() + 1, indices[:, 0].max().item() + 1
        
        logger.debug(f"Calculated bounding box: xmin={xmin}, ymin={ymin}, xmax={xmax}, ymax={ymax}")
        """
        return (box_from_mask(mask),)


from skimage.measure import label, regionprops
class RetainMaxMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK",),
            },
        }
    
    RETURN_TYPES = ("MASK",)
    FUNCTION = "retain_max_mask"

    CATEGORY = category_global

    def retain_max_mask(self, mask):
        mask_np = mask.cpu().numpy()  # 将mask转换为numpy数组，并确保形状为(B, H, W)
        
        # 对每个批次的掩码应用过滤
        filtered_masks = []
        for b in range(mask_np.shape[0]):
            labeled_mask = label(mask_np[b])  # 标记每个掩码中的连通区域
            regions = regionprops(labeled_mask)  # 查找每个掩码中的所有区域
            
            # 查找每个掩码中的最大区域
            if regions:
                largest_region = max(regions, key=lambda x: x.area)
                # 创建只包含最大区域的新掩码
                largest_mask = np.zeros_like(mask_np[b], dtype=bool)
                largest_mask[labeled_mask == largest_region.label] = True
            else:
                largest_mask = np.zeros_like(mask_np[b], dtype=bool)
            
            largest_mask_tensor = torch.from_numpy(largest_mask.astype(np.float32))  # 将新的掩码转换回 PyTorch 张量
            filtered_masks.append(largest_mask_tensor)  # 将所有新的掩码堆叠成一个批次
            
        retained_mask = torch.stack(filtered_masks, dim=0)  # 将所有新的掩码堆叠成一个批次        
        return (retained_mask,)


# 获取掩码的交集生成新掩码
class GetMaskInter:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask_1": ("MASK",),
                "mask_2": ("MASK",),
            },
        }
    
    RETURN_TYPES = ("MASK",)
    FUNCTION = "apply"

    CATEGORY = category_global

    def apply(self, mask_1, mask_2):
        logger.debug(f"GetMaskInter mask_1.shape: {mask_1.shape}, dtype: {mask_1.dtype}")
        logger.debug(f"GetMaskInter mask_2.shape: {mask_2.shape}, dtype: {mask_2.dtype}")
        mask_1 = FormatMask.to_torch(mask_1, shape="bhw").to(torch.float32)
        mask_2 = FormatMask.to_torch(mask_2, shape="bhw").to(torch.float32)
        logger.debug(f"GetMaskInter Formatted mask_1.shape: {mask_1.shape}, dtype: {mask_1.dtype}")
        logger.debug(f"GetMaskInter Formatted mask_2.shape: {mask_2.shape}, dtype: {mask_2.dtype}")
        return get_mask_inter(mask_1, mask_2)


# 找到和参考掩码交集最大的掩码
class FindMaxInterMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "target_mask": ("MASK",),  # 目标掩码
            },
            "optional": {
                "reference_mask": ("MASK",),  # 参考掩码
                "reference_box": ("BOX",),  # 参考框
            }
        }

    RETURN_TYPES = ("MASK",)

    FUNCTION = "apply"

    CATEGORY = category_global

    def apply(self, target_mask, reference_mask=None, reference_box=None):
        # 获取掩码的高度和宽度
        height, width = target_mask.shape[1], target_mask.shape[2]

        if reference_mask is not None:
            logger.debug(f"FindMaxInterMask target_mask.shape: {target_mask.shape}, reference_mask.shape: {reference_mask.shape}")
        elif reference_box is not None:
            logger.debug(f"FindMaxInterMask target_mask.shape: {target_mask.shape}, reference_box.shape: {reference_box.shape}")
            reference_mask = box_to_mask(reference_box, (height, width))
        else:
            raise ValueError("Either reference_mask or reference_box must be provided.")


        # 调用外部函数获取最大交集的掩码及其面积
        matched_mask, inter_area = get_mask_max_inter(target_mask, reference_mask)

        # 如果交集面积为0，则返回一个全零的掩码
        if inter_area == 0:
            empty_mask = torch.zeros((1, height, width), dtype=target_mask.dtype, device=target_mask.device)
            return (empty_mask,)
        else:
            # 否则返回找到的最大交集掩码
            return (matched_mask,)


class FindMaxIouMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "target_mask": ("MASK",),  # 目标掩码
            },
            "optional": {
                "reference_mask": ("MASK",),  # 参考掩码
                "reference_box": ("BOX",),  # 参考框
            }
        }

    RETURN_TYPES = ("MASK",)

    CATEGORY = category_global
    FUNCTION = "get"

    def get(self, target_mask, reference_mask=None, reference_box=None):
        # 获取掩码的高度和宽度
        height, width = target_mask.shape[1], target_mask.shape[2]

        if reference_mask is not None:
            logger.debug(f"FindMaxIouMask target_mask.shape: {target_mask.shape}, reference_mask.shape: {reference_mask.shape}")
        elif reference_box is not None:
            logger.debug(f"FindMaxIouMask target_mask.shape: {target_mask.shape}, reference_box.shape: {reference_box.shape}")
            reference_mask = box_to_mask(reference_box, (height, width))
        else:
            raise ValueError("Either reference_mask or reference_box must be provided.")


        # 调用外部函数获取最高匹配度的掩码及其IoU值
        if reference_mask.shape[0] == 1:
            matched_mask, _, iou_value = get_mask_max_iou(target_mask, reference_mask)  # 不需要 iou_index
            # 如果IoU值为0，则返回一个全零的掩码
            if iou_value <= 0.05:
                empty_mask = torch.zeros((1, height, width), dtype=target_mask.dtype, device=target_mask.device)
                return (empty_mask,)
            else:
                # 否则返回找到的最高匹配度掩码
                return (matched_mask,)
        else:
            matched_masks = []
            empty_mask = torch.zeros((1, height, width), dtype=target_mask.dtype, device=target_mask.device)
            for i in range(reference_mask.shape[0]):
                matched_mask, _, iou_value = get_mask_max_iou(target_mask, reference_mask[i:i+1])
                if iou_value > 0.05:
                    matched_masks.append(matched_mask)
                else:
                    matched_masks.append(None)
            matched_mask = torch.cat(matched_masks, dim=0)
            return (matched_mask,)


from custom_nodes.ComfyUI_Hjh_nodes.utils.common_utils import FormatMask
class MergeMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("MASK",)
    FUNCTION = "apply"

    CATEGORY = category_global

    def apply(self, mask):
        """
        合并一个批量掩码张量为单个掩码张量。
        
        参数:
            mask (torch.Tensor): 输入的掩码张量，形状为 (B, H, W)，其中 B 为批量大小，H 和 W 分别为高度和宽度。
        
        返回:
            torch.Tensor: 合并后的掩码张量，形状为 (1, H, W)。
        """

        # 使用 FormatMask 类来格式化掩码张量
        mask = FormatMask.to_torch(mask, shape="bhw")

        # 将所有的 batch 维度的 mask 进行合并
        merged_mask = OpsMask.merge_batch(mask)

        return (merged_mask,)


class MergeMasks:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks_1": ("MASK",),
                "masks_2": ("MASK",),
            },
        }
    
    RETURN_TYPES = ("MASK",)
    INPUT_IS_LIST = True  # 所有输入参数强制转为列表
    OUTPUT_IS_LIST = (True,)
    
    FUNCTION = "apply"

    CATEGORY = category_global  # 假设 category_global 已经定义好

    def apply(self, masks_1, masks_2):
        """
        合并两个掩码列表中的掩码。
        
        参数:
            masks_1 (list of torch.Tensor): 第一个掩码列表，每个元素是一个形状为 (B, H, W) 的掩码张量。
            masks_2 (list of torch.Tensor): 第二个掩码列表，每个元素是一个形状为 (B, H, W) 的掩码张量。
        
        返回:
            list of torch.Tensor: 合并后的掩码列表，每个元素是一个形状为 (B, H, W) 的掩码张量。
        """
        merged_masks = []
        for mask1, mask2 in zip(masks_1, masks_2):
            # 使用 FormatMask 类来格式化掩码张量
            mask1 = FormatMask.to_torch(mask1, shape="bhw")
            mask2 = FormatMask.to_torch(mask2, shape="bhw")
            # 使用 merge_masks 函数完成掩码合并
            merged_mask = merge_masks(mask1, mask2)
            merged_masks.append(merged_mask)
            logger.debug(f"MergeMasks merged_mask Shape: {merged_mask.shape}, dtype: {merged_mask.dtype}")

        return (merged_masks,)



from skimage import measure
class GetMaskGravity:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "mask": ("MASK",),  # 必需的输入，类型为MASK
            }
        }

    RETURN_TYPES = ("COORD",)
    RETURN_NAMES = ("gravity_coord",)
    FUNCTION = "calculate"

    CATEGORY = category_global

    def calculate(self, mask):
        gravity_coord = calc_mask_gravity(mask)
        return (gravity_coord,)  # 返回重心坐标

class GetBoxSymmetryPoint:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "target_mask": ("MASK",),  # 必需的输入，类型为MASK
                "reference_mask": ("MASK",),  # 必需的输入，类型为MASK
            }
        }
    
    RETURN_TYPES = ("BOX",)  # 返回类型，这里是一个包含四个浮点数的元组
    RETURN_NAMES = ("sym_box",)
    FUNCTION = "calculate"

    CATEGORY = category_global

    def calculate(self, target_mask, reference_mask):
        box = box_with_sym_gravity(target_mask, reference_mask)
        return (box,)  # 返回边界框坐标

from .utils.common_utils import batch_dimension_to_list, list_to_batch_dimension, box_into_image, box_within_image, box_to_mask
from .utils.image_utils import Plot

class FindMaxBox:
    def __init__(self):
        self.name = self.__class__.__name__
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "box": ("BOX",),
                "must_valid": ("BOOLEAN", {"default": False}),
                "debug": ("BOOLEAN", {"default": False}),
                "amount": ("INT", {"default": 1, "min": 1, "max": 5}),
            },
            "optional": {},
        }

    RETURN_TYPES = ("BOX", "MASK", "IMAGE", )
    RETURN_NAMES = ("selected_box", "selected_mask", "debug_image", )
    FUNCTION = "apply"
    CATEGORY = category_global

    def apply(self, image, box, must_valid, debug, amount):
        """
        从给定的张量边框列表中，找到指定数量的面积最大的框。
        如果没有符合条件的边界框，则返回默认框。
        """
        logger.debug(f"{self.name} processing STARTED!")
        logger.debug(f"{self.name} Input Parameter image.shape: {image.shape}")
        logger.debug(f"{self.name} Input Parameter box.shape: {box.shape}, box: {box}")
        logger.debug(f"{self.name} Input Parameter must_valid: {must_valid}")
        logger.debug(f"{self.name} Input Parameter debug: {debug}")
        logger.debug(f"{self.name} Input Parameter amount: {amount}")

        # 如果image是批量图像，则只取第一个图像
        if image.dim() == 4 and image.shape[0] > 1:
            image = image[0].unsqueeze(0)


        # 如果没有边界框，则返回默认边界框
        if box.numel() == 0:
            logger.info(f"{self.name} No box found, returning Default box and Empty mask!")
            # 默认边界框和空掩码
            default_box = torch.tensor([[0, 0, 1, 1]], dtype=torch.float32)
            empty_mask = torch.zeros((1, image.shape[1], image.shape[2]), dtype=torch.float32)

            selected_box = default_box.repeat(amount, 1)
            selected_mask = [empty_mask.clone() for _ in range(amount)]
            selected_mask = torch.cat(selected_mask)
            debug_image = image.clone() if debug else image
        else:
            logger.info(f"{self.name} box.shape: {box.shape}, selecting {amount} boxes.")

            if must_valid:
                box = box_within_image(image, box)
                
            # 计算所有边界框的面积并选择最大的
            area = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
            sorted_indices = torch.argsort(area, descending=True)[:amount]
            selected_box = box[sorted_indices]

            # 为每个选中的框创建掩码
            selected_mask = box_to_mask(selected_box, (image.shape[1], image.shape[2]))

            # 如果 debug 为 True 创建调试图像
            plot = Plot()
            debug_image = plot.box(image.clone(), selected_box) if debug else image

        logger.debug(f"FindMaxBox selected_box.shape: {selected_box.shape}, selected_mask.shape: {selected_mask.shape}.")
        return (selected_box, selected_mask, debug_image, )


class ScaleMaskNonzero:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK",),
                "target_height": ("INT", {"default": 864, "min": 32, "max": 6400, "step": 32}),
                "target_width": ("INT", {"default": 1152, "min": 32, "max": 6400, "step": 32}),
                "scale_limit": ("FLOAT", {"default": 0.8, "min": 0.1, "max": 1.0, "step": 0.01}),
                "region": (["bottomleft","bottomright"],),
            },
        }

    RETURN_TYPES = ("MASK", "FLOAT", "BOX", )
    RETURN_NAMES = ("saceled_mask", "scale", "nonzero_box")
    FUNCTION = "scale"
    CATEGORY = category_global

    def scale(self, mask, target_height, target_width, scale_limit, region):
        # 找到非零像素的边界框，并将其裁剪出来
        nonzero_mask = mask > 0
        nonzero_mask_box = cv2.boundingRect(nonzero_mask.astype(np.uint8))
        mask_crop = mask[nonzero_mask_box[1]:nonzero_mask_box[1] + nonzero_mask_box[3], nonzero_mask_box[0]:nonzero_mask_box[0] + nonzero_mask_box[2]]

        # 缩放裁剪后的掩码
        scaled_mask = OpsResize.fill_bottomleft(mask_crop, target_height * scale_limit, target_width * scale_limit, "INTER_NEAREST")

        # 计算缩放比例
        scale = min(scaled_mask.shape[0] / mask_crop.shape[0], scaled_mask.shape[1] / mask_crop.shape[1])
        return (scaled_mask, scale, nonzero_mask_box)


class CropBoxList:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "boxes": ("BOX",),
                "crop_ratio": ("FLOAT", {"default": 2, "min": 0, "max": 10, "step": 0.01}),
            },
            "optional": {},
        }

    RETURN_TYPES = ("IMAGE", "MASK", "BOX")
    RETURN_NAMES = ("cropped_images", "cropped_masks", "crop_boxes")
    INPUT_IS_LIST = True  # 所有输入参数强制转为列表
    OUTPUT_IS_LIST = (True, True, True)
    FUNCTION = "apply"
    CATEGORY = category_global

    def apply(self, images, boxes, crop_ratio):
        """
        根据给定的裁剪区域和裁剪比例裁剪图像。
        返回裁剪后的图像、裁剪后的掩码、裁剪后的边框。
        images (list): (1, h, w, c)形状float32型的张量图像列表，列表长度为b。
        boxes (list): (1,4)形状边界框张量列表，代表一张图像中要用来裁剪的边界框，列表长度为b。
        """
        logger.info("CropBox processing started")
        logger.debug(f"输入的 len(images): {len(images)}, images[0].shape: {images[0].shape}")
        logger.debug(f"输入的 len(boxes): {len(boxes)}, boxes: {boxes}")
        logger.debug(f"crop_ratio: {crop_ratio}")

        # 如果参数在输入前没有正确的转为list，则沿着batch维度转成list
        if isinstance(images[0], torch.Tensor) and images[0].dim() == 4 and images[0].shape[0] > 1:
            logger.debug(f"输入的 images 开始转换为列表")
            images = batch_dimension_to_list(images[0])
            logger.debug(f"转换后 len(images): {len(images)}, images[0].shape: {images[0].shape}")
        if isinstance(boxes[0], torch.Tensor) and boxes[0].dim() == 3 and boxes[0].shape[0] > 1:
            logger.debug(f"输入的 boxes 开始转换为列表")
            boxes = batch_dimension_to_list(boxes[0], keep_shape=False)
            logger.debug(f"转换后 len(boxes): {len(boxes)}, boxes: {boxes}")

        cropped_images = []
        cropped_masks = []
        crop_boxes = []
        crop_ratio = crop_ratio[0]

        size_threshold = min(images[0].shape[1], images[0].shape[2])
        empty_mask = torch.zeros((1, images[0].shape[1], images[0].shape[2]), dtype=torch.float32)

        for idx, (image, box) in enumerate(zip(images, boxes)):
            logger.debug(f"裁剪索引 {idx} 的 image.shape: {image.shape}，box: {box}")

            # 如果 box 的形状为 (N, 4)，将第一个box作为box
            if len(box.shape) == 2 and box.shape[1] == 4:
                box = box[0]

            x1 = int(round(box[0].item()))
            y1 = int(round(box[1].item()))
            x2 = int(round(box[2].item()))
            y2 = int(round(box[3].item()))

            size = max(x2 - x1, y2 - y1)
            crop_size = min(size * crop_ratio, size_threshold)

            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            crop_box = [int(center[0] - crop_size // 2), int(center[1] - crop_size // 2), int(center[0] + crop_size // 2), int(center[1] + crop_size // 2)]

            cropped_box = box_into_image(torch.tensor([crop_box], dtype=torch.int32), image)

            crop_x1, crop_y1, crop_x2, crop_y2 = cropped_box[0].tolist()
            cropped_image = image[:, crop_y1:crop_y2, crop_x1:crop_x2, :]

            # 克隆empty_mask，并在边界框位置填充为白色（即值1.0）
            face_mask = empty_mask.clone()
            face_mask[0, y1:y2, x1:x2] = 1.0

            # 创建裁剪后的掩码
            cropped_mask = face_mask[:, crop_y1:crop_y2, crop_x1:crop_x2]

            logger.debug(f"裁剪索引 {idx} 的裁剪后图像形状: {cropped_image.shape}")
            logger.debug(f"裁剪索引 {idx} 的裁剪后掩码形状: {cropped_mask.shape}")
            logger.debug(f"裁剪索引 {idx} 的裁剪后边框: {cropped_box}")

            # 将结果添加到列表中
            cropped_images.append(cropped_image)
            cropped_masks.append(cropped_mask)
            crop_boxes.append(cropped_box)

        return (cropped_images, cropped_masks, crop_boxes)


class CropBox:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "box": ("BOX", ),
            "ratio": ("FLOAT", {"default": 1.80, "min": 0, "max": 10, "step": 0.05}),
            "index": ("INT", {"default": -1, "min": -1, "max": 10, "step": 1}),
        }}

    RETURN_TYPES = ("IMAGE", "BOX")
    RETURN_NAMES = ("cropped_image", "crop_box")

    FUNCTION = "get"
    CATEGORY = category_global

    def get(self, image, box, ratio=1.8, index=-1):
        """
        在给定的图像中裁剪出边界框区域，并返回裁剪后的图像和应用于裁剪的边界框。
        :param image: 输入的图像，只取 batch 中的第一张。
        :param box: 边界框，形状为 (N, 4)，其中 N 是边界框的数量，4 表示 [x1, y1, x2, y2]。
        """
        self.image = image[0].unsqueeze(0)
        self.ratio = ratio
        cropped_images = []
        crop_boxes = []

        if index > box.shape[0]:
            index = box.shape[0]

        if index == -1:  # 如果index为-1，则处理所有边界框
            max_long = 0
            for b in box:
                adjusted_box, scaled_long = box_to_square(b, self.image.shape[1:3], ratio)
                cropped_image = crop_by_box(self.image, adjusted_box)
                cropped_images.append(cropped_image)
                crop_boxes.append(adjusted_box)
                max_long = max(max_long, scaled_long)
        else:
            b = box[index]
            adjusted_box, scaled_long = box_to_square(b, self.image.shape[1:3], ratio)
            cropped_image = crop_by_box(self.image, adjusted_box)
            cropped_images.append(cropped_image)
            crop_boxes.append(adjusted_box)
            max_long = scaled_long

        # 使用向量化操作来调整图像大小
        resized_images = []
        for img in cropped_images:  # 将裁剪后的图像调整为相同的大小
            if img.shape[1] != max_long:
                resized_img = OpsResize.just_resize(img, max_long, max_long)
            else:
                resized_img = img
            resized_images.append(resized_img)

        # 使用 torch.cat 来拼接图像和边界框
        cropped_image = torch.cat(resized_images)
        crop_box = torch.cat(crop_boxes)
        return (cropped_image, crop_box)
    '''
    def adjust_box_crop(self, b, max_long=None):
        box_xywh = box_to_xywh(b)  # 将box转换为xywh格式
        x, y, w, h, _, _ = validate_box(box_xywh)  # 验证box的有效性
        long = torch.max(w, h).item()  # 计算宽度和高度的最大值，并取第一个元素
        # 获取图像的尺寸，并计算允许的最大缩放比例
        image_height, image_width = self.image.shape[1:3]
        max_ratio = min(image_width / w, image_height / h)
        ratio = min(self.ratio, max_ratio)

        scaled_long = int(long * ratio)  # 计算填充后的长度
        if max_long is not None:
            max_long = max(max_long, scaled_long)
        else:
            max_long = scaled_long
        adjusted_box_xywh = get_box_xywh((x, y), scaled_long, scaled_long)
        adjusted_box = box_from_xywh(adjusted_box_xywh)
        adjusted_box = box_into_image(adjusted_box, self.image).int()
        cropped_image = crop_by_box(self.image, adjusted_box)
        return cropped_image, adjusted_box, max_long

    def get(self, image, box, ratio=1.8, index=-1):
        """
        在给定的图像中裁剪出边界框区域，并返回裁剪后的图像和应用于裁剪的边界框。
        :param image: 输入的图像，只取 batch 中的第一张。
        :param box: 边界框，形状为 (N, 4)，其中 N 是边界框的数量，4 表示 [x1, y1, x2, y2]。
        """
        self.image = image[0].unsqueeze(0)
        self.ratio = ratio
        cropped_images = []
        crop_boxes = []

        if index > box.shape[0]:
            index = box.shape[0]

        if index == -1:  # 如果index为-1，则处理所有边界框
            max_long = 0
            for b in box:
                cropped_image, adjusted_box, scaled_long = self.adjust_box_crop(b, max_long)
                cropped_images.append(cropped_image)
                crop_boxes.append(adjusted_box)
                max_long = max(max_long, scaled_long)
        else:
            b = box[index]
            cropped_image, adjusted_box, max_long = self.adjust_box_crop(b)
            cropped_images.append(cropped_image)
            crop_boxes.append(adjusted_box)

        # 使用向量化操作来调整图像大小
        resized_images = []
        for img in cropped_images:  # 将裁剪后的图像调整为相同的大小
            if img.shape[1] != max_long:
                resized_img = OpsResize.just_resize(img, max_long, max_long)
            else:
                resized_img = img
            resized_images.append(resized_img)

        # 使用 torch.cat 来拼接图像和边界框
        cropped_image = torch.cat(resized_images)
        crop_box = torch.cat(crop_boxes)
        return (cropped_image, crop_box)
        '''


from .utils.image_utils import apply_mask
class FindMaxFacePersonMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "face_box": ("BOX",),
                "person_mask": ("MASK",),
                "must_valid": ("BOOLEAN", {"default": False}),
                "debug": ("BOOLEAN", {"default": False}),
            },
            "optional": {},
        }

    RETURN_TYPES = ("BOX", "MASK", "MASK", "IMAGE")
    RETURN_NAMES = ("max_face_box", "max_face_mask", "matched_person_mask", "debug_image")
    FUNCTION = "apply"
    CATEGORY = category_global

    def apply(self, image, face_box, person_mask, must_valid, debug):
        """
        从给定的人脸边界框中找到面积最大的人脸框，并找到与此人脸框交集最大的人体掩码。
        如果没有符合条件的边界框，则返回默认框。
        image (torch.Tensor): (b, h, w, c)形状float32型的张量图像。b=1
        face_box (torch.Tensor): (n,4)形状边界框张量，代表一张图像中的所有人脸边界框。
        person_mask (torch.Tensor): (m, h, w)形状掩码张量，代表一张图像中的所有人体掩码。
        must_valid (bool): 如果为True，则将溢出的坐标移动到图像宽高范围内。
        debug (bool): 如果为True，则创建并返回带有匹配人体掩码的抠图图像；否则返回原始图像。
        """
        logger.info("FindMaxFacePersonMask processing started")
        logger.debug(f"输入的 image.shape: {image.shape}")
        logger.debug(f"输入的 face_box.shape: {face_box.shape}")
        logger.debug(f"输入的 person_mask.shape: {person_mask.shape}")
        logger.debug(f"must_valid: {must_valid}")
        logger.debug(f"debug: {debug}")

        # 如果image是batch>1的图像，则只取第一个图像
        if image.dim() == 4 and image.shape[0] > 1:
            image = image[0].unsqueeze(0)

        # 默认边界框和掩码
        default_box = torch.tensor([[0, 0, 1, 1]], dtype=torch.int32)
        empty_mask = torch.zeros((1, image.shape[1], image.shape[2]), dtype=torch.float32)

        # 如果没有边界框，则返回默认边界框
        if face_box.numel() == 0:
            logger.info("没有边界框。")
            max_face_box = default_box
            matched_person_mask = empty_mask
            plot = Plot()
            debug_image = image if not debug else plot.box(image, max_face_box)
        else:
            logger.info(f"Locate the {face_box.shape[0]} faces bounding box.")

            if must_valid:
                face_box = box_within_image(image, face_box)

            # 计算所有边界框的面积并选择最大的
            area = (face_box[:, 2] - face_box[:, 0]) * (face_box[:, 3] - face_box[:, 1])
            max_face_box = face_box[torch.argmax(area)]

            # 生成人脸掩码
            x1, y1, x2, y2 = max_face_box.tolist()
            max_face_mask = empty_mask.clone()
            if max_face_box.dim() == 1:
                max_face_box = max_face_box.unsqueeze(0)
            max_face_mask[0, int(y1):int(y2), int(x1):int(x2)] = 1.0

            # 寻找与人脸掩码交集最大的人体掩码
            matched_person_mask, _ = get_mask_max_inter(person_mask, max_face_mask)

            # 创建调试图像
            debug_image = apply_mask(image, matched_person_mask) if debug else image

        return (max_face_box, max_face_mask, matched_person_mask, debug_image)


# 合并脸部和头发掩码
class MergeFaceHairMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "face_mask": ("MASK",),
                "hair_mask": ("MASK",),
            },
            "optional": {},
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("merged_head_mask",)
    FUNCTION = "apply"
    CATEGORY = category_global

    def apply(self, face_mask, hair_mask):
        """
        合并人脸掩码和头发掩码。
        face_mask (torch.Tensor): (b, h, w)形状float32型的张量，代表人脸掩码。
        hair_mask (torch.Tensor): (b, h, w)形状float32型的张量，代表头发掩码。
        返回值:
            merged_head_mask (torch.Tensor): (b, h, w)形状float32型的张量，代表合并后的人脸和头发掩码。
        """
        logger.info("MergeFaceHairMask processing started")
        logger.debug(f"输入的 face_mask.shape: {face_mask.shape}")
        logger.debug(f"输入的 hair_mask.shape: {hair_mask.shape}")

        # 分别合并全部批次的 face_mask 和 hair_mask
        merged_face_mask = OpsMask.merge_batch(face_mask)
        merged_hair_mask = OpsMask.merge_batch(hair_mask)

        # 将 face_mask 和 hair_mask 进行合并
        merged_head_mask = merge_masks(merged_face_mask, merged_hair_mask)

        return (merged_head_mask,)

# base on: https://github.com/ltdrdata/ComfyUI-Impact-Pack/, \modules\impact\segs_nodes.py
class GaussianBlurMask:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                     "mask": ("MASK", ),
                     "kernel_size": ("INT", {"default": 10, "min": 0, "max": 100, "step": 1}),
                     "sigma": ("FLOAT", {"default": 10.0, "min": 0.1, "max": 100.0, "step": 0.1}),
                }}

    RETURN_TYPES = ("MASK", )

    FUNCTION = "get"

    CATEGORY = category_global

    def get(self, mask, kernel_size=16, sigma=10.0):
        # Some custom nodes use abnormal 4-dimensional masks in the format of b, c, h, w. In the impact pack, internal 4-dimensional masks are required in the format of b, h, w, c. Therefore, normalization is performed using the normal mask format, which is 3-dimensional, before proceeding with the operation.
        # mask = make_3d_mask(mask)
        # mask = torch.unsqueeze(mask, dim=-1)
        # mask = utils.tensor_gaussian_blur_mask(mask, kernel_size, sigma)
        mask = gaussian_blur_mask(mask, kernel_size, sigma)
        mask = torch.squeeze(mask, dim=-1)
        return (mask, )
    
class MaskCenter:
    def __init__(self):
        self.name = self.__class__.__name__

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                     "mask": ("MASK", ),
                     "mode": (["mass_center", "form_center", "region_center"], ),
                     "threshold": ("FLOAT", {"default": 0.004, "min": 0.004, "max": 1.000, "step": 0.004}),
                     "debug": ("BOOLEAN", {"default": False, },)
                }}

    RETURN_TYPES = ("COORD", "IMAGE")
    RETURN_NAMES = ("center_coord", "debug_image")
    FUNCTION = "get"

    CATEGORY = category_global

    def get(self, mask, mode, threshold, debug):
        logger.debug(f"{self.name} convex_hull_mask shape: {mask.shape}, dtype: {mask.dtype}.")
        VA = OpsMask.validate(mask)
        if mode == "mass_center":
            center = OpsMask.mass_center(mask, threshold, validity=VA)
        elif mode == "form_center":
            center = OpsMask.form_center(mask, threshold, validity=VA)
        elif mode == "region_center":
            center = OpsMask.region_center(mask, threshold, validity=VA)
        else:
            raise Exception("Invalid mode")
        
        debug_image = None
        if debug: 
            batch_size = mask.shape[0]

            # 如果mask是torch.Tensor类型，先转换为NumPy数组
            mask_np =  mask.clone().cpu().numpy()


            # 将mask转换为三通道图像
            plot_image_np = mask_np[..., None].repeat(3, axis=-1)

            visualized_images = []
            for i in range(batch_size):
                output_image = plot_image_np[i].copy()

                # 在图像上绘制计算出的中心点
                center_point = tuple(map(int, center[i]))
                cv2.circle(output_image, center_point, 5, (0, 1, 0), -1)  # 绿色绘制中心点

                visualized_images.append(output_image)

            # 沿新维度堆叠图像并转换为张量或保持NumPy数组，取决于输入类型
            debug_image = torch.from_numpy(np.stack(visualized_images, axis=0))
        else:
            # 如果不调试，则创建一个具有三个通道的相同张量或数组
            debug_image = mask[..., None]
            debug_image = debug_image.repeat(1,1,1,3) if isinstance(mask, torch.Tensor) else debug_image.repeat(3, axis=-1)

        return (center, debug_image,)