import imagehash
import os
from urllib.parse import urlparse
import random
from typing import Callable, List, Optional, Tuple, Union
# import logging

# logger = logging.getLogger("Logger_ImageUtils")
# logger.propagate = False
# logger.setLevel(logging.INFO)
# handler = logging.StreamHandler()
# formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# handler.setFormatter(formatter)
# logger.addHandler(handler)
# print(logger.getEffectiveLevel())
from ..utils.logger import logger

import torch
from torchvision.transforms import Resize
import numpy as np
from PIL import ImageOps, Image
# 列出Image模块的所有属性
print(dir(Image))

import cv2

from .common_utils import box_into_image, box_within_image, format_box, contain_box_by_pan_box, crop_box_with_gravity, OpsVisionFormat as OpsFormat, OpsResize
from .mask_utils import OpsMask
from ..operations.box import OpsBox
from ..operations.coord import OpsCoord
from .ops_type import OpsType  # P2-E：OpsResize 切本地 common_utils 元类版；OpsType 切本地 utils.ops_type（与 P2-C 对齐）

# import pydevd_pycharm
# pydevd_pycharm.settrace('49.7.62.197', port=10090, stdoutToServer=True, stderrToServer=True)
# 按ComfyUI的数据规范，规范化不同格式图像及mask的输出形状，并在不同格式和图像mask之间转换
# image_tensor  An IMAGE is a torch.Tensor with shape [B,H,W,C], C=3.
# mask          A MASK is a torch.Tensor with shape [B,H,W].
# latent        A LATENT is a dict; the latent sample is referenced by the key samples and has shape [B,C,H,W], with C=4

# 其他
# image_pil     (h, w, c), 只是图像加载环节的原始态或处理过程中的中间态，非必要时不使用。不支持张量，所以没有 batch 维度。
# image_np      (h, w, c), 只是图像处理过程中的中间态，在 Comfy 框架中非必要时不使用。通常没有 batch 维度。
# image_bchw    (b, c, h, w), 只是在调用 Pytorch 库使用的形状，应用完对应的处理后务必要转回 image_tensor。
# box           (b, 4), 为了配合一次回调实现批量图片处理，统一规范 boxes 为 tensor 张量。
# boxes         box 的列表。
# images        image 的列表。
# masks         mask 的列表。
# latents       latent 的列表。

# 规范化工具函数归类
# 1、以输出为准，输出的是image的函数就归属 image_utils，输出 mask 的就归属 mask 类，box 的暂不独立分类并入 mask
# 2、包含多个输出的按以下优先级分类，analysis 或 segment 等模型检测结果的格式化数据 > image > mask
# 3、不属于模型专用的或格式化模型返回数据的函数，一律不归类在analysis或segment等
# 4、模型类函数未声明格式要求的，一律以模型本身的格式要求为准，模型适配多种格式的，以我们的应用场景确定一种格式作为规范。
# 5、所有不属于模型类函数的其他工具/类函数一律严格遵照ComfyUI的数据类型规范。

def pil_to_np(image_pil):
    i = ImageOps.exif_transpose(image_pil)
    image = i.convert("RGB")
    image_np = np.array(image).astype(np.float32)
    return image_np

def pil_to_tensor(image_pil):
    i = ImageOps.exif_transpose(image_pil)
    image = i.convert("RGB")
    image = np.array(image).astype(np.float32) / 255.0
    image_tensor = torch.from_numpy(image)[None,]
    return image_tensor

# by HJH petercham
def np_to_pil(image_np):
    image = np.clip(image_np, 0, 255).astype(np.uint8)
    image_pil = Image.fromarray(image).convert("RGB")
    return image_pil

def np_to_tensor(image_np):
    image = image_np.astype(np.float32) / 255.0
    image_tensor = torch.from_numpy(image)[None,]
    return image_tensor

def tensor_to_pil(image_tensor):
    image = image_tensor[0]
    i = 255. * image.cpu().numpy()
    image_pil = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8)).convert("RGB")
    return image_pil

def tensor_to_pil_list(image_tensor):
    pil_image_list = []
    for b in range(image_tensor.shape[0]):  # 遍历批量维度
        image = image_tensor[b]  # 提取单个图像张量
        i = 255. * image.cpu().numpy()  # 转换为numpy数组并缩放至0-255
        pil_image = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8)).convert("RGB")  # 转换为PIL图像
        pil_image_list.append(pil_image)  # 添加到列表中
    return pil_image_list

def tensor_to_np(image_tensor):
    image = image_tensor[0]
    i = 255. * image.cpu().numpy()
    image_np = np.clip(i, 0, 255).astype(np.uint8)
    return image_np

def tensor_to_np_list(image_tensor):
    image = image_tensor.cpu()
    image = image.mul(255).clamp(0, 255)
    image_np = image.numpy().astype(np.uint8)
    image_np_list = [image for image in image_np]
    return image_np_list

def image_batch_to_list(image):
    """
    将不同形状的 PyTorch 张量图像转换为形状为 (1, H, W, C) 或 (1, C, H, W) 的列表。

    参数:
    - image: 输入图像张量，可以是以下形状之一：
              - (B, H, W, C)
              - (B, C, H, W)
              - (C, H, W)
              - (H, W, C)
              数据类型为 float32。

    返回:
    - images: 列表，其中每个元素的形状和输入图像张量完全相同。
                  对于 (B, H, W, C) 或 (B, C, H, W) 形状的张量，列表中的每个元素都是 (1, H, W, C) 或 (1, C, H, W)。
                  对于 (C, H, W) 或 (H, W, C) 形状的张量，列表只包含一个元素，其形状与输入张量相同。
    """
    images = []
    # 检查输入张量的形状
    if image.ndim == 4:
        if image.shape[1] in [1, 3, 4]:  # (B, C, H, W)
            pass
        elif image.shape[-1] not in [1, 3, 4]:  # (B, H, W, C)
            raise ValueError("The input image shape should be (B, H, W, C) or (B, C, H, W).")

        # 分割张量并将每个元素添加到列表中
        images = [img.unsqueeze(0) for img in image]  # 每个元素形状为 (1, H, W, C)

    elif image.ndim == 3:
        if image.shape[0] in [1, 3, 4]:  # (C, H, W)
            pass
        elif image.shape[-1] not in [1, 3, 4]:  # (H, W, C)
            raise ValueError("The input image shape should be (C, H, W) or (H, W, C).")

        # 保持单个张量的形状不变，并将其添加到列表中
        images = [image]  # 列表包含一个元素

    else:
        raise ValueError("输入张量的维度必须是 3 或 4")

    return images

def pil_to_mask(image_pil):
    i = ImageOps.exif_transpose(image_pil)
    image = i.convert("RGB")
    new_np = np.array(image).astype(np.float32) / 255.0
    mask = torch.from_numpy(new_np).permute(2, 0, 1)[0:1, :, :]
    return mask

def np_to_mask(image_np):
    image = image_np.astype(np.float32) / 255.0
    mask = torch.from_numpy(image).permute(2, 0, 1)[0:1, :, :]
    return mask

# by HJH petercham
def tensor_to_mask(image_tensor):
    # 将 tensor 转换为 mask
    image = image_tensor[0].permute(1, 2, 0)  # 调整维度顺序
    image_np = 255. * image.cpu().numpy()  # 转换为 numpy 数组并缩放到 [0, 255]
    new_np = np.clip(image_np, 0, 255).astype(np.uint8)  # 确保像素值在 [0, 255] 范围内
    mask = torch.from_numpy(new_np).permute(2, 0, 1)[0:1, :, :]  # 转换回 tensor 并调整维度
    return mask

# by HJH petercham
def format_image(image, dtype=torch.float32, device=None):
    """
    将不同格式的图像转换为统一的 BHWC 格式的 torch.Tensor。
    
    参数:
    - image: 输入图像。可以是 PIL Image、numpy 数组或 torch.Tensor。
    - dtype (torch.dtype): 目标数据类型，默认为 torch.float32。
    - device (torch.device, optional): 目标设备，默认为 None。
    
    返回:
    - BHWC 格式的 torch.Tensor。
    """

    # 根据输入类型进行转换
    if isinstance(image, Image.Image):
        # 对 PIL 图像应用 EXIF 方向旋转并转换为 RGB 模式
        image = ImageOps.exif_transpose(image).convert("RGB")
        # 转换为张量
        image_tensor = torch.from_numpy(np.array(image))
    elif isinstance(image, np.ndarray):
        # 对 numpy 数组图像进行预处理
        image_tensor = torch.from_numpy(image)
    elif isinstance(image, torch.Tensor):
        image_tensor = image
    else:
        raise TypeError(f"image must be either a numpy.ndarray, a torch.Tensor, or a PIL.Image.Image. Got {type(image)} instead.")

    # 调整维度顺序
    if image_tensor.ndim == 2:  # (H, W)
        image_tensor = image_tensor[None, ..., None]  # (1, H, W, 1)
    elif image_tensor.ndim == 3:  # (H, W, C) 或 (B, H, W)
        image_tensor = image_tensor[None, ...]  # (1, H, W, C) 或 (1, C, H, W)
        if image_tensor.shape[-1] not in [1, 3, 4]:  # 如果最后一个维度不是通道数，则可能是 (C, H, W)
            image_tensor = image_tensor.permute(0, 2, 3, 1)  # 转换为 (B, H, W, C)
    elif image_tensor.ndim == 4:  # (B, C, H, W) 或 (B, H, W, C)
        if image_tensor.shape[1] in [1, 3, 4]:  # BCHW 格式
            image_tensor = image_tensor.permute(0, 2, 3, 1)  # 转换为 (B, H, W, C)
    else:
        raise ValueError("The dimensions of the input image must be 2D (H, W), 3D (H, W, C) or 4D (B, C, H, W), (B, H, W, C).。")

    # 将图像移动到指定设备
    if device is not None:
        image_tensor = image_tensor.to(device)

    # 将图像转换为指定数据类型
    image_tensor = image_tensor.to(dtype)

    return image_tensor

def box_from_image(image_tensor, min_points=5):
    """
    从图像中生成边界框。

    参数:
    image_tensor (torch.Tensor): 输入图像张量，形状为 (B, H, W, C)，其中 B 是批次大小，H 是高度，W 是宽度，C 是通道数。
    min_points (int): 生成边界框所需的最小非零点数，默认为5。

    返回:
    list: 生成的边界框，格式为 [x1, y1, x2, y2]。
    """
    # 确保优化考虑Alpha通道反转的情况
    if image_tensor.min().item() >= 0.5:  # 假设如果大部分值接近1，可能为反转的Alpha通道
        image_tensor = 1 - image_tensor  # 还原，确保非零值代表有效区域

    # 找到非零元素的位置
    nonzero = torch.nonzero(image_tensor.sum(dim=-1))

    if len(nonzero) < min_points * 2:  # 每个坐标有两个值(x,y)，所以乘以2
        # 如果非零点数过少，返回默认边界框
        _, h, w, _ = image_tensor.shape
        return [0, 0, w - 1, h - 1]

    # 找到最小和最大的非零像素的x和y坐标
    heights = nonzero[:, 1]  # 提取height坐标
    widths = nonzero[:, 2]   # 提取width坐标

    y1, y2 = heights.min().item(), heights.max().item() + 1
    x1, x2 = widths.min().item(), widths.max().item() + 1

    return [x1, y1, x2, y2]

import math
def get_rotated_corners(box, angle):
    # 角度转弧度
    angle_rad = math.radians(-angle)
    # 旋转矩阵
    cos_theta = math.cos(angle_rad)
    sin_theta = math.sin(angle_rad)

    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    
    corners = [
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2]
    ]
    
    rotated_corners = []
    for point in corners:
        x, y = point
        x -= center_x
        y -= center_y
        new_x = x * cos_theta - y * sin_theta
        new_y = x * sin_theta + y * cos_theta
        new_x += center_x
        new_y += center_y
        # 对结果进行四舍五入
        rotated_corners.append([round(new_x), round(new_y)])
    
    return rotated_corners

def get_rotated_box(box, angle):
    # 获取旋转后的顶点
    rotated_corners = get_rotated_corners(box, angle)
    
    # 找到旋转后的最小和最大x, y值
    min_x = min(p[0] for p in rotated_corners)
    max_x = max(p[0] for p in rotated_corners)
    min_y = min(p[1] for p in rotated_corners)
    max_y = max(p[1] for p in rotated_corners)
    
    return [min_x, min_y, max_x, max_y]


from PIL.Image import Resampling
import torchvision.transforms.functional as TF
def rotate_and_resize(image_tensor, angle, size=None):
    """
    使用Lanczos插值旋转和缩放一批图像。
    """
    rotated_resized_images = []
    for img in image_tensor:
        # print(f"Before permute: {img.shape}")  # 打印转换前的形状
        pil_img = TF.to_pil_image(img.permute(2, 0, 1))  # 确保图像形状为 [C, H, W]
        # print(f"After permute: {pil_img.size}")  # 打印转换后的形状
        pil_img = pil_img.rotate(angle, resample=Resampling.BICUBIC, expand=True)
        if size is not None:
            pil_img = pil_img.resize(size, resample=Image.Resampling.LANCZOS, expand=True)
        rotated_resized_images.append(TF.to_tensor(pil_img))
    rotated_resized_image = torch.stack(rotated_resized_images)
    print("Before permute rotated_resized_image.shape:", rotated_resized_image.shape)
    return rotated_resized_image.permute(0, 2, 3, 1)  # 转换回 [B, H, W, C]

def apply_mask(image, mask):
    """
    使用掩码对图像进行抠图。

    参数：
    image：输入图像，形状为 (batch_size, height, width, channels)，torch.Tensor 类型，float32。
    mask：掩码图像，形状为 (batch_size, height, width)，torch.Tensor 类型，float32。

    返回：
    抠图后的图像，torch.Tensor 类型。
    """
    # 检查输入数据类型
    logger.debug(f"Inputed image.shape: {image.shape}, mask.shape: {mask.shape}")
    # P2-D：原两处 isinstance 守卫内的 OpsFormat 调用返回值被丢弃（死调用），已删除；
    # 后续代码直接以 Tensor 语义使用 image/mask，无副作用依赖。
    if image.dtype != torch.float32:
        image = image.to(torch.float32)
    if mask.dtype != torch.float32:
        mask = mask.to(torch.float32)

    # 获取图像的形状
    device = image.device
    mask = mask.to(device)

    # 使用广播机制进行抠图
    logger.debug(f"Applying mask(shape: {mask.shape}) to image(shape: {image.shape})...")
    masked_image = image * mask[..., None]

    return masked_image

# 使用mask对图像进行抠图，旧方法，与 apply_mask 功能相同
def get_masked_image(image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Apply a mask to an image.
    
    Args:
        image (torch.Tensor): Image of shape (B, H, W, C).
        mask (torch.Tensor): Mask of shape (B, H, W) and of type float.
    
    Returns:
        torch.Tensor: Masked image of shape (B, H, W, C).
    """
    # Ensure both tensors are on the same device
    if image.device != mask.device:
        if image.is_cuda:
            mask = mask.to(image.device)
        else:
            image = image.to(mask.device)
    
    # Check if image batch size is 1 and mask batch size is greater than 1
    if image.shape[0] == 1 and mask.shape[0] > 1:
        # Expand the image to match the mask's batch size
        image = image.expand(mask.shape[0], -1, -1, -1)
    
    # Ensure the image and mask have compatible shapes
    if mask.shape != image.shape[:3]:
        raise ValueError(f"Mask {mask.shape} and image {image.shape[:3]} dimensions do not match.")
    
    logger.debug(f"get_masked_image image.shape: {image.shape}, mask.shape: {mask.shape}.")
    
    # Apply the mask to the image
    masked_image = image * mask.unsqueeze(-1)
    
    return masked_image

def find_nonzero_box(image_tensor):
    # 从batch中选择第一个图像
    single_image = image_tensor[0]
    # 将图像转换为灰度，以便更容易找到非零像素
    gray_image = torch.mean(single_image, dim=-1)  # 假设图像通道在最后一个维度
    # 找到非零像素的行和列索引
    nonzero_rows, nonzero_cols = torch.where(gray_image > 0)
    # 确定非零像素的最小和最大行/列索引
    min_row, max_row = nonzero_rows.min(), nonzero_rows.max()
    min_col, max_col = nonzero_cols.min(), nonzero_cols.max()
    return [int(min_col), int(min_row), int(max_col + 1), int(max_row + 1)]

def predict_scale(image_bchw, imgsz=None):  # 模型预测的image遵循torch库标准的bchw形状
    # 确保张量位于正确的设备上
    device = image_bchw.device

    # 1. 找到宽高的长边
    b, c, h, w = image_bchw.shape
    long_side = max(h, w)
    
    # 2. 把图像的长边缩放到 640
    scale_factor = imgsz / long_side
    new_h = int(h * scale_factor)
    new_w = int(w * scale_factor)
    
    # 创建 Resize 变换
    transform = Resize((new_h, new_w), antialias=True)
    
    # 应用变换
    resized_image = transform(image_bchw)
    
    # 3. 把缩放后的图像填充到 b, c, 640, 640 的张量中
    pad_top = (640 - new_h) // 2
    pad_bottom = 640 - new_h - pad_top
    pad_left = (640 - new_w) // 2
    pad_right = 640 - new_w - pad_left
    
    # 使用 zero padding 将图像填充到 640x640
    resized_image = torch.nn.functional.pad(resized_image, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=0)
    
    # 4. 输出相同维度排序的缩放后的 resized_image 及缩放比例 scale_factor
    return resized_image, scale_factor

def crop_by_box_batch(image: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    """
    用给定的 box 裁剪对应批次的 image。

    参数：
    image (torch.Tensor): 形状为 (b, h, w, c) 的张量图片。
    box (torch.Tensor): 形状为 (b, 4) 的张量，格式为 (x1, y1, x2, y2)。

    返回：
    torch.Tensor: 裁剪后的图像张量，形状为 (b, h', w', c)，其中 h' 和 w' 取决于裁剪区域。

    注意事项：
    - 该函数适用于批量裁剪，并且假设所有裁剪框的大小是一致的，这允许使用向量化操作来提高性能。
    - 如果裁剪框的坐标是浮点数，它们会被转换为整数。
    - 输入的 `box` 应该已经经过验证，确保每个裁剪框的坐标都在图像范围内，否则可能会导致索引错误。
    - 如果裁剪框的宽度和高度不一致，请使用其他方法。
    - 对于不规则尺寸的裁剪框，建议使用逐个裁剪的方法。
    """

    batch_size = image.shape[0]
    # 获取每个 box 的坐标
    x1s = box[:, 0].long()
    y1s = box[:, 1].long()
    x2s = box[:, 2].long()
    y2s = box[:, 3].long()

    # 确保坐标为整数
    # （保证box的坐标在图像范围内应该是其他步骤完成的，本方法只负责进行按box批量处理）
    # x1s = torch.clamp(x1s, min=0, max=image.shape[2] - 1)
    # y1s = torch.clamp(y1s, min=0, max=image.shape[1] - 1)
    # x2s = torch.clamp(x2s, min=0, max=image.shape[2] - 1)
    # y2s = torch.clamp(y2s, min=0, max=image.shape[1] - 1)

    # 裁剪图像
    cropped_image = image[
        torch.arange(batch_size),        # 第一维：批次索引
        y1s:y2s,                         # 第二维：高度方向裁剪
        x1s:x2s,                         # 第三维：宽度方向裁剪
        :                                # 第四维：保持通道维度不变
    ]
    
    # 移除额外的维度，出现意外添加多余维度的情况时可能需要
    # cropped_image = cropped_image.squeeze(-3).squeeze(-3)
    
    return cropped_image

def crop_by_box(image, box, mode='into'):
    """
    用给定的 box 裁剪对应的图像。

    参数:
        image (torch.Tensor): 形状为 (h, w, c) 或 (b, h, w, c) 的张量图片。
        box (torch.Tensor): 形状为 (4,) 或 (b, 4) 的张量，格式为 (x1, y1, x2, y2)。
        mode (str): 裁剪模式，支持 'into'、'within' 和 'pad'，默认为 'into'。

    返回:
        torch.Tensor 或 list(torch.Tensor): 裁剪后的图像张量，形状取决于输入图像的形状。
    """

    # 检查输入参数
    if not isinstance(image, torch.Tensor):
        raise ValueError("image 必须是 torch 张量")
    
    if not isinstance(box, torch.Tensor):
        raise ValueError("box 必须是 torch 张量")

    # 检查输入维度
    if len(image.shape) == 3:
        # 单个图像
        image = image[None, ...]
        single_image = True
    elif len(image.shape) == 4:
        single_image = False
    else:
        raise ValueError("image 必须是形状为 (h, w, c) 或 (b, h, w, c) 的张量")

    if len(box.shape) == 1:
        # 单个裁剪框
        box = box[None, ...]
    
    if len(box.shape) != 2 or box.shape[1] != 4:
        raise ValueError("box 必须是形状为 (4,) 或 (b, 4) 的张量")

    batch_size_image, height, width, channels = image.shape
    batch_size_box = box.shape[0]

    if batch_size_image != batch_size_box:
        raise ValueError(f"Number of images ({batch_size_image}) and box ({batch_size_box}) must match.")

    # 当 batch > 1 时，只取第一个 batch
    if batch_size_image > 1:
        image = image[0][None, ...]
    if batch_size_box > 1:
        box = box[0][None, ...]

    # 只处理第一个 batch 维度的数据
    if mode == 'into':
        adjusted_box = box_into_image(box, image).squeeze(0)
    elif mode == 'within':
        adjusted_box = box_within_image(box, image).squeeze(0)
    elif mode == 'pad':
        adjusted_box = box.squeeze(0)
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Supported modes are 'into', 'within', and 'pad'.")

    # 将调整后的坐标转换为整数
    adjusted_box = adjusted_box.int()

    # 裁剪图像
    cropped_image = image[0, adjusted_box[1]:adjusted_box[3], adjusted_box[0]:adjusted_box[2], :]

    # 处理填充模式
    if mode == 'pad':
        # 计算实际裁剪区域
        actual_x1, actual_y1, actual_x2, actual_y2 = adjusted_box
        actual_cropped_image = cropped_image

        # 创建全零张量
        padded_cropped_image = torch.zeros((actual_y2 - actual_y1, actual_x2 - actual_x1, channels), dtype=image.dtype)

        # 填充实际裁剪区域
        padded_cropped_image[:actual_cropped_image.shape[0], :actual_cropped_image.shape[1], :] = actual_cropped_image

        cropped_image = padded_cropped_image

    if single_image:
        return cropped_image
    else:
        return cropped_image.unsqueeze(0)
    
def paste_into_box(target, source, box):
    """
    将源图像按边界框贴入目标图像中。

    参数:
    target: 目标图像，形状为 (1, h, w) 或 (1, h, w, c)
    source: 源图像，形状为 (n, h, w) 或 (n, h, w, c)
    box: 边界框，形状为 (n, 4)，内部为 (x1, y1, x2, y2)
    当 source 的 n 与 box 的 n 不一致时，取较短的长度。

    边界语义:
    - box 先整数化再钳制到目标范围；钳制后无交集（x2 <= x1 或 y2 <= y1，
      含 box 反转、零宽高、完全位于目标外）时跳过该条目不报错；仅在有交集
      时按交集宽高缩放贴入，不以原 box 尺寸缩放后塞进更小切片。
    - 单通道（C==1）四维源不再静默跳过：目标为 3 维（掩码）时按加法语义
      贴入；目标为 4 维时沿通道维广播到目标全部通道后走对应分支（C==3
      目标以单通道值填满三通道，C==4 目标按广播后的 alpha 通道混合）。
      源通道数非 1/3/4 时抛 ValueError。
    - box 坐标允许整数值浮点（如 10.0）转 int 接受；非整数浮点抛
      ValueError（含实际值），不做四舍五入或截断。

    返回:
    贴入后的图像，形状与 target 相同
    """
    # 输入验证
    if not isinstance(source, torch.Tensor) or not isinstance(target, torch.Tensor) or not isinstance(box, torch.Tensor):
        raise TypeError("source, target, and box must be torch.Tensor.")

    if len(source.shape) not in [3, 4] or len(target.shape) not in [3, 4] or len(box.shape) != 2 or box.shape[1] != 4:
        raise ValueError("Invalid shapes for input tensors. target must be (1, h, w) or (1, h, w, c), source must be (n, h, w) or (n, h, w, c), and box must be (n, 4).")

    # 确定目标图像和源图像的形状
    n = source.shape[0]
    pasted = target[0].clone().unsqueeze(0)
    

    # 取较短的长度
    min_n = min(n, box.shape[0])
    source = source[:min_n]
    box = box[:min_n]

    # 将 resized_sources 贴入 target
    for i in range(min_n):
        raw_coords = box[i].tolist()
        # 逐坐标整数化：整数值浮点转 int 接受，非整数浮点抛 ValueError（含实际值）
        coords = []
        for value in raw_coords:
            if isinstance(value, float) and not value.is_integer():
                raise ValueError(
                    f"paste_into_box: box coordinate must be an integer value, got {value!r} in box {raw_coords!r}."
                )
            coords.append(int(value))
        x1, y1, x2, y2 = coords

        # 先钳制到目标范围，再按交集宽高缩放（无交集则跳过该条目，不报错）
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(pasted.shape[2], x2)
        y2 = min(pasted.shape[1], y2)
        if x2 <= x1 or y2 <= y1:
            continue
        h, w = y2 - y1, x2 - x1

        # 调整源图像的大小（w/h 恒为正整数）
        resized_source = OpsResize.just_resize(source[i].unsqueeze(0), w, h, resampler="bilinear")

        # 处理带有透明通道的图像和掩码图像
        if len(resized_source.shape) == 4:
            # 单通道源：3 维目标按加法语义贴入；4 维目标先广播到全部通道再走对应分支
            if resized_source.shape[3] == 1:
                if len(pasted.shape) == 3:
                    pasted[0, y1:y2, x1:x2] = pasted[0, y1:y2, x1:x2] + resized_source[0, ..., 0]
                elif pasted.shape[3] in (3, 4):
                    broadcast = resized_source.expand(-1, -1, -1, pasted.shape[3])
                    if pasted.shape[3] == 4:
                        alpha = broadcast[..., 3:4]  # 广播后的第 4 通道充当 alpha
                        pasted[0, y1:y2, x1:x2, :3] = pasted[0, y1:y2, x1:x2, :3] * (1 - alpha) + broadcast[..., :3] * alpha
                    else:
                        pasted[0, y1:y2, x1:x2, :] = broadcast
                else:
                    raise ValueError(
                        f"paste_into_box: cannot paste C=1 source into target with {pasted.shape[3]} channels (expected 3 or 4)."
                    )
            # 带有透明通道的图像
            elif resized_source.shape[3] == 4:
                alpha = resized_source[..., 3:4]  # 提取透明通道
                resized_source = resized_source[..., :3]  # 去除透明通道
                pasted[0, y1:y2, x1:x2, :3] = pasted[0, y1:y2, x1:x2, :3] * (1 - alpha) + resized_source * alpha
            # 不带透明通道的图像
            elif resized_source.shape[3] == 3:
                pasted[0, y1:y2, x1:x2, :3] = resized_source
            else:
                raise ValueError(
                    f"paste_into_box: unsupported source channel count {resized_source.shape[3]} (expected 1, 3 or 4)."
                )
        elif len(resized_source.shape) == 3:
            # 掩码图像
            pasted[0, y1:y2, x1:x2] = pasted[0, y1:y2, x1:x2] + resized_source

    return pasted


def max_nonzero_batch(image):
    """
    在给定的图像中找到非零面积最大的 batch，并返回该 batch 的图像和索引。

    参数:
        image (torch.Tensor): 图像张量，形状为 BxHxW 或 BxHxWxC 或 BxCxHxW。
    
    返回:
        Tuple[torch.Tensor, int]: 非零面积最大的图像及其索引。
    """
    # 根据维度确定图像的形状
    if image.dim() == 3:  # BxHxW
        # 无需额外处理
        pass
    elif image.dim() == 4:
        if image.shape[1] == 1 or image.shape[1] == 3 or image.shape[1] == 4:
            # 如果是 BxCxHxW，则转置为 BxHxWxC
            image = image.permute(0, 2, 3, 1)
        elif image.shape[-1] == 1 or image.shape[-1] == 3 or image.shape[-1] == 4:
            # 如果已经是 BxHxWxC，则无需额外处理
            pass
        else:
            raise ValueError("Image must have either 1 (Grayscale), 3 (RGB) or 4 (RGBA) channels.")
    else:
        raise ValueError("Image must be either BxHxW or BxHxWxC or BxCxHxW.")

    # 计算每个 batch 中非零像素的数量
    if image.dim() == 3:  # BxHxW
        nonzero_counts = image.sum(dim=(1, 2))
    elif image.dim() == 4:  # BxHxWxC
        if image.shape[-1] == 1:  # 单通道图像
            nonzero_counts = image.sum(dim=(1, 2, 3))
        elif image.shape[-1] == 3:  # 3 通道 RGB 图像
            nonzero_counts = image.sum(dim=(1, 2, 3))
        elif image.shape[-1] == 4:  # 4 通道 RGBA 图像
            alpha_channel = image[:, :, :, 3]
            nonzero_counts = alpha_channel.sum(dim=(1, 2))
        else:
            raise ValueError("Image must have either 1 (Grayscale), 3 (RGB) or 4 (RGBA) channels.")

    # 找到非零像素数量最多的 batch 的索引
    largest_nonzero_index = torch.argmax(nonzero_counts).item()

    # 返回非零面积最大的图像及其索引
    # 确保返回的图像具有正确的维度
    if image.dim() == 3:
        return image[largest_nonzero_index].unsqueeze(0), largest_nonzero_index
    else:
        # 如果是 BxHxWxC，返回时保持相同的维度顺序
        return image[largest_nonzero_index].unsqueeze(0), largest_nonzero_index



''' 这个方法应该需要淘汰了 '''
def crop_image(image, target_width, target_height, hook=None):
    batch_size, height, width, channels = image.shape

    # 从画面中心计算默认裁剪框坐标
    center_x = width // 2
    center_y = height // 2
    half_width = target_width // 2
    half_height = target_height // 2
    new_x1 = max(0, center_x - half_width)
    new_y1 = max(0, center_y - half_height)
    new_x2 = min(target_width, center_x + half_width)
    new_y2 = min(target_height, center_y + half_height)
    crop_box = torch.stack([torch.tensor([new_x1, new_y1, new_x2, new_y2])] * batch_size)

    if hook is not None and isinstance(hook, torch.Tensor):
        if hook.shape == (2,) or hook.shape == (4,):
            hook = hook.unsqueeze(0)
        elif hook.shape[1] not in [2, 4]:
            raise ValueError("当 hook 是 torch 张量时，形状必须是 (n, 2) 或 (n, 4) 或 (2,) 或 (4,)")
    elif hook is not None and  isinstance(hook, np.ndarray):
        if hook.shape == (2,) or hook.shape == (4,):
            hook = torch.from_numpy(hook).unsqueeze(0)
        elif len(hook.shape) == 2 and hook.shape[1] in [2, 4]:
            hook = torch.from_numpy(hook)
        else:
            raise ValueError("当 hook 是 numpy 数组时，形状必须是 (n, 2) 或 (n, 4) 或 (2,) 或 (4,)")
    elif hook is not None and  isinstance(hook, (list, tuple)):
        if len(hook) == 2 or len(hook) == 4:
            hook = torch.tensor(hook).unsqueeze(0)
        else:
            raise ValueError("当 hook 是列表或元组时，长度必须是 2 或 4")
    elif  hook is not None:
        raise ValueError("hook 必须是 None、torch 张量、numpy 数组、列表或元组")

    if hook is not None and hook.shape[1] == 2:
        # 调用外部的 crop_box_with_gravity 钩子方法获取 crop_box
        crop_box = crop_box_with_gravity(image, target_width, target_height, hook)
    elif hook is not None and hook.shape[1] == 4:
        box = torch.Tensor([])
        # 调用外部的 contain_box_by_pan_box 钩子方法获取 crop_box
        crop_box = contain_box_by_pan_box(hook, hook)

    # 一次性裁剪所有图像
    start_indices = crop_box[:, :2].unsqueeze(-1).unsqueeze(-1)
    end_indices = crop_box[:, 2:].unsqueeze(-1).unsqueeze(-1)
    cropped_image = image[:, start_indices[:, 1]:end_indices[:, 1], start_indices[:, 0]:end_indices[:, 0], :]
    return cropped_image


def remove_alpha(image, threshold=1e-5):
    """
    将形状为 (B, H, W, C) 的 float32 类型的图像从 RGBA 转换为 RGB。
    透明区域将被转换为 (0, 0, 0) 的 RGB 像素。

    参数:
    image (torch.Tensor): 形状为 (B, H, W, C) 的 float32 类型的图像，其中 C 为 4（带透明通道）。
    threshold (float): 透明度阈值，默认 1e-5。阈值以下的透明度将被视为完全透明。

    返回:
    torch.Tensor: 形状为 (B, H, W, 3) 的 float32 类型的图像，其中 C 为 3（不带透明通道）。
    """
    # 确保输入张量的数据类型是 float 类型
    if not torch.is_floating_point(image):
        raise ValueError("输入图像的类型必须是 float 类型")

    # 如果输入图像的通道数小于 4，直接返回原图
    if image.shape[-1] < 4:
        return image

    # 分离 RGB 和 Alpha 通道
    rgb = image[..., :3]
    alpha = image[..., 3]

    # 将透明度小于阈值的区域视为完全透明
    alpha_mask = alpha < threshold

    # 应用 Alpha 通道到 RGB 通道
    image_rgb = rgb * alpha[..., None]

    # 将透明区域转换为 (0, 0, 0)
    image_rgb[alpha_mask] = 0

    return image_rgb


class Plot:
    def __init__(self, scale_ratio: Optional[int] = None):
        """
        初始化绘图工具
        
        参数:
        - scale_ratio: 自适应绘制粗细的比例，默认为256，最大不超过1024
        """
        self.scale_ratio = 256 if not isinstance(scale_ratio,int) or scale_ratio > 1024 else scale_ratio

    def _normalize_image(self, 
            image: Union[np.ndarray, torch.Tensor, Image.Image]
            ) -> Tuple[np.ndarray, type, str, str, Tuple[int, int], Tuple[int, ...]]:
        """
        规范化图像输入
        
        参数:
        - image: 输入图像，支持多种格式
        
        返回:
        - image_np: BHWC numpy 数组
        - orig_type: 原始类型
        - orig_dtype: 原始数据类型
        - orig_format: 原始格式
        - orig_size: 原始尺寸 (h, w)
        - orig_shape: 原始形状
        """
        orig_format, orig_size, orig_shape, orig_type, orig_dtype = OpsFormat.check(image, extra=True)

        # 统一转换为数组格式 (BHWC numpy) 而不改变 dtype
        image_np = OpsFormat.image(image, 'bhwc', np.ndarray)

        return image_np, orig_type, orig_dtype, orig_format, orig_size, orig_shape

    def _prepare_color(self, color: Union[Tuple[float, float, float], str], 
                      orig_dtype: type) -> Tuple[float, float, float]:
        """
        准备绘制颜色
        
        参数:
        - color: 颜色值，可以是 RGB 元组或 16 进制字符串
        - orig_dtype: 图像原始数据类型
        
        返回:
        - 适合绘制的颜色值
        """
        # 处理颜色输入为元组
        if isinstance(color, str) and color.startswith('#'):
            # 16进制颜色字符串
            r = int(color[1:3], 16) / 255.0
            g = int(color[3:5], 16) / 255.0
            b = int(color[5:7], 16) / 255.0
            color = (r, g, b)
        
        # 确保颜色是三元组
        if len(color) < 3:
            raise ValueError(f"颜色必须为3个值 (RGB), 但当前有 {len(color)} 个值， color={color}")

        # 如果图像是uint8类型，将颜色转换为0-255范围
        if orig_dtype == np.uint8:
            # 确保颜色值在0-255范围
            if all(0 <= c <= 1.0 for c in color):
                prepped_color = (int(color[2] * 255), int(color[1] * 255), int(color[0] * 255))
            else:
                prepped_color = (int(color[2]), int(color[1]), int(color[0]))
        else:
            # 对于浮点图像，保持0-1范围，和 RGB 模式，因为 cv2 在浮点图像上自动按 rgb 模式绘制
            prepped_color = color

        return prepped_color

    def _prepare_data(self, data_list: Union[List, Tuple, np.ndarray, torch.Tensor], 
                     validator: Callable, 
                     min_values: int, 
                     extract_cols: int) -> Tuple[List[np.ndarray], List[bool]]:
        """
        准备绘制数据
        
        参数:
        - data_list: 输入数据列表
        - validator: 数据验证函数
        - min_values: 数据项所需的最小值数量
        - extract_cols: 需要提取的列数
        
        返回:
        - draw_data: 清理后的数组列表
        - valid_flags: 每个数据项是否包含有效数据的布尔列表
        """
        # 确保数据是列表格式
        if not isinstance(data_list, list):
            data_list = [data_list]
        num = len(data_list)
        if num < min_values:
            return [], []

        draw_data: np.ndarray = [np.array([0])] * len(data_list)  # 绘制数据列表
        valid_flags: bool = [0] * len(data_list)  # 有效数据标志列表

        for i in range(num):
            # 使用验证函数验证数据, 确保数据是数组或张量
            data_clean, _, _ = validator(data_list[i])
            # 转换为 NumPy 数组
            if isinstance(data_clean, torch.Tensor):
                data_clean = data_clean.cpu().numpy()  # PyTorch 张量转 NumPy
            # 确保是NumPy数组（处理其他可能的类型）
            elif not isinstance(data_clean, np.ndarray):
                try:
                    data_clean = np.array(data_clean)
                except Exception as e:
                    raise ValueError(f"Error in _prepare_data: {e}, data_clean type: {type(data_clean)}")

            # 展平为二维数组
            if data_clean.ndim == 1:
                data_clean = data_clean.reshape(1, -1)
            
            # 确保至少包含所需的最小值数量
            if data_clean.shape[1] < min_values:
                raise ValueError(f"数据必须包含至少{min_values}个值, 但当前只有 {data_clean.shape[1]} 个值")
            
            # 提取所需列数
            if data_clean.shape[1] > extract_cols:
                data_clean = data_clean[:, :extract_cols].copy()

            # 检查数据是否全零（无效）
            is_valid = len(data_clean) > 0 and np.any(data_clean != 0)

            draw_data[i] = data_clean
            valid_flags[i] = is_valid
        
        return draw_data, valid_flags

    def _match_batch_size(self, data_list: List, batch_size: int) -> List:
        """
        匹配数据列表与批量大小
        
        参数:
        - data_list: 输入数据列表
        - batch_size: 图像批量大小
        
        返回:
        - 匹配后的数据列表
        """
        if len(data_list) == 1 and batch_size > 1:
            # 单个数据集用于所有图像
            return data_list * batch_size
        elif len(data_list) != batch_size:
            raise ValueError(
                f"数据数量({len(data_list)})与图像批量大小({batch_size})不匹配"
            )
        return data_list

    def _adaptive_thickness(self, 
        thickness: Optional[int], 
        orig_size: Tuple[int, int]
    ) -> int:
        """
        自动计算绘制参数
        
        参数:
        - thickness: 原始参数值
        - orig_size: 原始图像尺寸 (h, w)
        
        返回:
        - 计算后的参数值
        """
        if thickness is None:
            h, w = orig_size
            return max(1, min(h, w) // self.scale_ratio)
        return thickness

    def _adaptive_font_scale(self, orig_size: Tuple[int, int]) -> float:
        """
        自动计算字体大小
        
        参数:
        - orig_size: 原始图像尺寸 (h, w)
        
        返回:
        - 计算后的字体大小
        """
        h, w = orig_size
        base_font_scale = min(h, w) / 2000.0  # 基础缩放比例
        return max(0.5, base_font_scale)  # 最小字体大小为0.5

    def _draw_batch(self, 
                  image_np: np.ndarray, 
                  data_list: List[np.ndarray], 
                  draw_func: Callable, 
                  draw_color: Tuple[float, float, float], 
                  thickness: int, 
                  labels_list: Optional[List[List[str]]] = None) -> List[np.ndarray]:
        """
        批量绘制
        
        参数:
        - image_np: 输入图像数组 (BHWC)
        - data_list: 数据列表
        - draw_func: 绘制函数
        - draw_color: 绘制颜色
        - thickness: 绘制参数
        - labels_list: 标签列表（可选）
        
        返回:
        - 绘制后的图像列表
        """
        batch_size = image_np.shape[0]
        output_images = []
        
        for i in range(batch_size):
            img = image_np[i]
            img_data = data_list[i]
            
            # 检查当前批次数据是否有效
            if len(img_data) == 0 or np.all(img_data == 0):
                # 无效数据，直接返回原图
                output_images.append(img)
                continue
                
            # 获取当前图像的标签（如果有）
            img_labels = labels_list[i] if labels_list and len(labels_list) > i else None
            
            # 绘制图像
            drawn_img = draw_func(img, img_data, draw_color, thickness, img_labels)
            output_images.append(drawn_img)
            
        return output_images

    def _generic_plot(self, 
                    image: Union[np.ndarray, torch.Tensor, Image.Image], 
                    data: Union[List, Tuple, np.ndarray, torch.Tensor], 
                    color: Union[Tuple[float, float, float], str], 
                    thickness: Optional[int], 
                    validator: Callable, 
                    min_values: int, 
                    extract_cols: int, 
                    draw_func: Callable,
                    norm: Optional[Tuple] = None, 
                    labels: Optional[Union[List, Tuple, np.ndarray, torch.Tensor]] = None
                    ) -> Union[np.ndarray, torch.Tensor]:
        """
        通用绘图方法
        
        参数:
        - image: 输入图像
        - data: 绘制数据
        - color: 颜色
        - thickness: 绘制的粗细
        - validator: 数据验证函数
        - min_values: 数据项最小值数量
        - extract_cols: 提取的列数
        - draw_func: 单图绘制函数
        - norm: 归一化结果（可选）
        - labels: 标签数据（可选）
        
        返回:
        - 绘制后的图像
        """

        # 1. 准备数据（返回数据和有效标志）
        draw_data, valid_flags = self._prepare_data(
            data, 
            validator=validator,
            min_values=min_values,
            extract_cols=extract_cols
        )
        
        # 2. 检查所有数据是否无效（全零）
        if all(not flag for flag in valid_flags):
            return image  # 所有数据无效，直接返回原图

        # 3. 规范化图像输入到 hwc 形状 np.ndarray
        image_np, orig_type, orig_dtype, orig_format, orig_size, _ = self._normalize_image(image) if norm is None else norm
        batch_size = image_np.shape[0]
        
        # 4. 准备绘制颜色
        draw_color = self._prepare_color(color, orig_dtype)

        # 4. 匹配批量大小
        draw_data = self._match_batch_size(draw_data, batch_size)

        # 5. 自动计算绘制粗细
        draw_thickness = self._adaptive_thickness(thickness, orig_size)

        # 6. 准备标签数据（如果有）
        labels_list = None
        if labels is not None:
            # 确保标签是列表格式
            if not isinstance(labels, list):
                labels = [labels]

            # 验证标签数据
            for i in range(len(labels)):
                # 如果是numpy数组或张量，转换为列表
                if isinstance(labels[i], (np.ndarray, torch.Tensor)):
                    labels[i] = labels[i].tolist()
                # 确保每个标签是字符串列表
                if labels[i] is not None:
                    labels[i] = [str(item) for item in labels[i]]

            # 检查标签数量与边界框数量匹配
            labels_list = []
            for i in range(batch_size):
                img_boxes = draw_data[i]
                img_labels = labels[i] if i < len(labels) else None
                
                if img_labels is not None and len(img_labels) != len(img_boxes):
                    raise ValueError(
                        f"图像{i}的标签数量({len(img_labels)})与边界框数量({len(img_boxes)})不匹配"
                    )
                
                labels_list.append(img_labels)
        
        # 7. 批量绘制
        output_images = self._draw_batch(
            image_np, 
            draw_data, 
            draw_func, 
            draw_color, 
            draw_thickness,
            labels_list=labels_list
        )
        
        # 8. 重建输出图像
        if batch_size > 1:
            output_np = np.stack(output_images)
        else:
            output_np = output_images[0] if isinstance(output_images[0], np.ndarray) else np.array(output_images[0])
        
        # 9. 恢复原始格式
        return OpsFormat.image(output_np, orig_format, orig_type)
    
    def _point_for_1batch(self, image_np, point, color, radius, labels=None):
        """在单张图像上绘制点标记（掩码方法）"""
        # 复制图像
        # image = image_np.copy()
        h, w, _ = image_np.shape

        if point.size == 0:
            return image_np

        try:
            # 一次性向量化处理所有坐标
            point = point.astype(float)
            point[:, 0] = np.clip(point[:, 0], 0, w - 1)
            point[:, 1] = np.clip(point[:, 1], 0, h - 1)
            point = np.round(point).astype(int)

            # 创建坐标列表
            point_list = [(int(pt[0]), int(pt[1])) for pt in point]

            # 创建掩码图像
            mask = np.zeros((h, w), dtype=np.uint8)

            # 在掩码上绘制所有点
            for pt in point_list:
                cv2.circle(mask, pt, radius, 255, -1)

            # 应用颜色到原始图像
            mask_bool = mask > 0
            image_np[mask_bool] = color

            return image_np

        except Exception as e:
            raise Exception(f"Error in _point_for_1batch: {e}"
                    f"image_np: {image_np.shape if hasattr(image_np, 'shape') else str(image_np[:100])}"
                    f"point: {point.shape if hasattr(point, 'shape') else point}"
                    f"color: {color}"
                    f"radius: {radius}")

    def _draw_label_on_box(self, image, box, label, bg_color, text_color=(255, 255, 255)):
        """在边界框上绘制标签，使用边界框颜色作为背景色"""
        if not label or not label.strip():
            return image
        
        h, w, _ = image.shape
        x1, y1, x2, y2 = box
        
        # 检查边界框是否有效
        if x1 >= w or x2 <= 0 or y1 >= h or y2 <= 0:
            return image
            
        # 自适应字体大小
        font_scale = self._adaptive_font_scale((h, w))
        thickness = max(1, int(font_scale * 1.5))
        
        # 计算文本大小
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        text_width, text_height = text_size[0], text_size[1]
        
        # 计算标签位置（默认在框左上角外部）
        label_x = int(x1)
        label_y = int(y1) - 5
        
        # 如果外部位置超出图像顶部，则放在内部左上角
        if label_y < text_height:
            label_y = int(y1) + text_height + 5
            
        # 创建文本背景
        background_y1 = max(0, label_y - text_height - 5)
        background_y2 = min(h, label_y + 5)
        background_x1 = max(0, label_x)
        background_x2 = min(w, label_x + text_width + 10)
        
        # 填充背景 - 使用边界框颜色
        cv2.rectangle(
            image, 
            (background_x1, background_y1),
            (background_x2, background_y2),
            color=bg_color,  # 使用边界框颜色作为背景
            thickness=-1  # 填充
        )
        
        # 绘制文本
        cv2.putText(
            image, 
            label, 
            (label_x + 5, label_y - 5), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            font_scale, 
            text_color, 
            thickness
        )
        
        return image

    def _box_for_1batch(self, image_np, box_xyxy, color, width, labels=None):
        """在单张图像上绘制边界框（掩码方法）支持标签"""
        # 复制图像
        # image = image_np.copy()
        h, w, _ = image_np.shape
        
        # 没有边界框直接返回
        if box_xyxy.size == 0:
            return image_np

        try:
            # 一次性向量化处理所有坐标
            boxes = box_xyxy.astype(float)

            # 修剪坐标到有效范围
            boxes[:, 0] = np.clip(boxes[:, 0], 0, w - 1)  # x1
            boxes[:, 1] = np.clip(boxes[:, 1], 0, h - 1)  # y1
            boxes[:, 2] = np.clip(boxes[:, 2], 0, w - 1)  # x2
            boxes[:, 3] = np.clip(boxes[:, 3], 0, h - 1)  # y2

            # 转换为整数坐标
            boxes = np.round(boxes).astype(int)

            # 创建边界框元组列表
            boxes_list = [((x1, y1), (x2, y2)) for x1, y1, x2, y2 in boxes]

            # 创建掩码图像
            mask = np.zeros((h, w), dtype=np.uint8)

            # 在掩码上绘制所有边界框
            for pt1, pt2 in boxes_list:
                cv2.rectangle(mask, pt1, pt2, 255, width)

            # 应用颜色到原始图像
            mask_bool = mask > 0
            image_np[mask_bool] = color

            # 绘制标签（如果有）
            if labels:
                for i, box in enumerate(boxes):
                    if i < len(labels) and labels[i]:
                        # 使用边界框颜色作为标签背景色
                        self._draw_label_on_box(image_np, box, labels[i], bg_color=color)

            return image_np

        except Exception as e:
            raise Exception(f"Error in _box_for_1batch: {e}"
                    f"image_np: {image_np.shape if hasattr(image_np, 'shape') else str(image_np[:100])}"
                    f"box_xyxy: {box_xyxy.shape if hasattr(box_xyxy, 'shape') else box_xyxy}"
                    f"color: {color}"
                    f"width: {width}")

    def _line_for_1batch(self, image_np, lines, color, width, labels=None):
        """在单张图像上绘制线段（掩码方法）"""
        # 复制图像
        # image = image_np.copy()
        h, w, _ = image_np.shape
        
        # 没有线段直接返回
        if lines.size == 0:
            return image_np

        try:
            # 一次性向量化处理所有坐标
            lines_arr = lines.astype(float)

            # 修剪坐标到有效范围
            lines_arr[:, 0] = np.clip(lines_arr[:, 0], 0, w - 1)  # x1
            lines_arr[:, 1] = np.clip(lines_arr[:, 1], 0, h - 1)  # y1
            lines_arr[:, 2] = np.clip(lines_arr[:, 2], 0, w - 1)  # x2
            lines_arr[:, 3] = np.clip(lines_arr[:, 3], 0, h - 1)  # y2

            # 转换为整数坐标
            lines_arr = np.round(lines_arr).astype(int)

            # 创建线段元组列表
            lines_list = [((x1, y1), (x2, y2)) for x1, y1, x2, y2 in lines_arr]

            # 创建掩码图像
            mask = np.zeros((h, w), dtype=np.uint8)

            # 在掩码上绘制所有线段
            for pt1, pt2 in lines_list:
                cv2.line(mask, pt1, pt2, 255, width)

            # 应用颜色到原始图像
            mask_bool = mask > 0
            image_np[mask_bool] = color

            return image_np

        except Exception as e:
            raise Exception(f"Error in _box_for_1batch: {e}"
                    f"image_np: {image_np.shape if hasattr(image_np, 'shape') else str(image_np[:100])}"
                    f"lines: {lines.shape if hasattr(lines, 'shape') else str(lines[:100])}"
                    f"color: {color}"
                    f"width: {width}")                            

    def _mask_for_1batch(self, image_np, masks, color, alpha):
        """在单张图像上绘制掩码（混合方法）"""
        # 复制图像
        output = image_np.copy()
        h, w, c = output.shape
        
        # 如果图像是uint8类型，将颜色转换为0-255范围
        if image_np.dtype == np.uint8:
            # 确保颜色值在0-255范围
            if all(0 <= c <= 1.0 for c in color):
                draw_color = (int(color[0] * 255), int(color[1] * 255), int(color[2] * 255))
            else:
                draw_color = (int(color[0]), int(color[1]), int(color[2]))
        else:
            # 对于浮点图像，保持0-1范围
            draw_color = color
        
        # 创建颜色层
        if image_np.dtype == np.uint8:
            color_layer = np.zeros((h, w, c), dtype=np.uint8)
            color_layer[..., 0] = draw_color[0]  # B
            color_layer[..., 1] = draw_color[1]  # G
            color_layer[..., 2] = draw_color[2]  # R
        else:
            color_layer = np.zeros((h, w, c), dtype=np.float32)
            color_layer[..., 0] = draw_color[0]  # R
            color_layer[..., 1] = draw_color[1]  # G
            color_layer[..., 2] = draw_color[2]  # B
        
        # 遍历每个掩码
        for mask in masks:
            # 确保掩码是二维的
            if mask.ndim == 3:
                mask = mask[0]  # 取第一个通道
                
            # 调整掩码大小以匹配图像
            if mask.shape != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            
            # 归一化掩码到0-1范围
            if mask.max() > 1:
                mask = mask.astype(np.float32) / 255.0
            else:
                mask = mask.astype(np.float32)
            
            # 扩展掩码为三通道
            mask_3d = np.repeat(mask[..., np.newaxis], 3, axis=2)
            
            # 混合图像
            output = (1 - alpha * mask_3d) * output + alpha * mask_3d * color_layer
        
        # 确保输出数据类型匹配
        if image_np.dtype == np.uint8:
            output = np.clip(output, 0, 255).astype(np.uint8)
        else:
            output = np.clip(output, 0.0, 1.0)
            
        return output

    def box(self, 
            image: Union[np.ndarray, torch.Tensor], 
            boxes: Union[List[Union[np.ndarray, torch.Tensor]], Tuple[Union[np.ndarray, torch.Tensor]]],
            color: Union[Tuple[float, float, float], str] = (0.0, 1.0, 0.0), 
            width: int = None,
            norm: Tuple[np.ndarray, type, type, str, Tuple[int, int]] = None,
            labels: Optional[Union[List, Tuple, np.ndarray, torch.Tensor]] = None
            ) -> Union[np.ndarray, torch.Tensor]:
        """
        在图像上绘制边界框（支持标签）
        返回:
        - 绘制后的图像 (保持原始格式和数据类型)
        参数:
        - labels: 边界框标签，可以是字符串列表/元组或张量。每个边界框对应一个标签，
                  标签数量必须与边界框数量匹配。对批量图像，labels可以是包含多个标签列表的列表。
        """
        if boxes is None:
            return image
        return self._generic_plot(
            image=image,
            data=boxes,
            color=color,
            thickness=width,
            validator=OpsBox.validate,
            min_values=4,
            extract_cols=4,
            draw_func=self._box_for_1batch,
            norm=norm,
            labels=labels
        )
    
    def point(self, 
               image: Union[np.ndarray, torch.Tensor], 
               points: Union[List[Union[np.ndarray, torch.Tensor]], Tuple[Union[np.ndarray, torch.Tensor]]],
               color: Union[Tuple[float, float, float], str] = (1.0, 0.0, 0.0), 
               radius: int = None,
               norm: Tuple[np.ndarray, type, type, str, Tuple[int, int]] = None,
               ) -> Union[np.ndarray, torch.Tensor]:
        """
        在图像上绘制点标记
        返回:
        - 绘制后的图像 (保持原始格式和数据类型)
        """
        if points is None:
            return image
        return self._generic_plot(
            image=image,
            data=points,
            color=color,
            thickness=radius,
            validator=OpsCoord.validate,
            min_values=2,
            extract_cols=2,
            draw_func=self._point_for_1batch,
            norm=norm,
        )

    def landmark(self, 
                image: Union[np.ndarray, torch.Tensor], 
                landmarks: Union[List[Union[np.ndarray, torch.Tensor]], Tuple[Union[np.ndarray, torch.Tensor]]],
                color: Union[Tuple[float, float, float], str] = (1.0, 0.0, 0.0), 
                radius: int = None,
                norm: Tuple[np.ndarray, type, type, str, Tuple[int, int]] = None,
                ) -> Union[np.ndarray, torch.Tensor]:
        """
        在图像上绘制关键点标记（landmark）
        
        参数:
        - image: 输入图像 (单张或批量)
        - landmarks: 关键点数据，形状为 (n, m, s) 
                     - n: 目标数量
                     - m: 关键点数量
                     - s: 坐标维度 (≥2)
        - color: 点颜色 (RGB格式)
        - radius: 点半径
        
        返回:
        - 绘制后的图像 (保持原始格式和数据类型)
        """
        if landmarks is None:
            return image
        # 1. 规范化图像输入
        image_np, orig_type, orig_dtype, orig_format, orig_size, orig_shape = norm = self._normalize_image(image) if norm is None else norm
        batch_size = image_np.shape[0]
        
        # 2. 准备绘制颜色
        draw_color = self._prepare_color(color, orig_dtype)
        
        # 3. 确保landmarks是列表格式
        if not isinstance(landmarks, list):
            landmarks = [landmarks]
        
        # 4. 处理批量大小匹配
        if len(landmarks) == 1 and batch_size > 1:
            # 单个landmark集用于所有图像
            landmarks = landmarks * batch_size
        elif len(landmarks) != batch_size:
            raise ValueError(
                f"landmark集数量({len(landmarks)})与图像批量大小({batch_size})不匹配"
            )
        
        # 5. 转换数据结构
        # 将 landmarks 转换为适合 point 方法的结构
        points_per_image = []
        for img_landmarks in landmarks:
            # 验证并清洗数据
            lm_clean, _, _ = OpsCoord.validate(img_landmarks)
            
            # 展开为二维点列表 (n*m, s)
            if lm_clean.ndim == 3:
                n, m, s = lm_clean.shape
                # 仅保留二维坐标 (x,y)
                if s > 2:
                    lm_clean = lm_clean[:, :, :2]
                # 展平目标维度 (n*m, 2)
                flat_points = lm_clean.reshape(n * m, 2)
                points_per_image.append(flat_points)
            else:
                # 已经是二维点集
                points_per_image.append(lm_clean)
        
        # 6. 使用 point 方法绘制关键点
        return self.point(
            image=image_np,
            points=points_per_image,
            color=draw_color,
            radius=radius,
            norm=norm,
        )

    def line(self, 
            image: Union[np.ndarray, torch.Tensor], 
            lines: Union[List[Union[np.ndarray, torch.Tensor]], Tuple[Union[np.ndarray, torch.Tensor]]],
            color: Union[Tuple[float, float, float], str] = (1.0, 0.0, 0.0), 
            width: int = None,
            norm: Tuple[np.ndarray, type, type, str, Tuple[int, int]] = None,
            ) -> Union[np.ndarray, torch.Tensor]:
        """
        在图像上绘制线段
        返回:
        - 绘制后的图像 (保持原始格式和数据类型)
        """
        if lines is None:
            return image
        return self._generic_plot(
            image=image,
            data=lines,
            color=color,
            thickness=width,
            validator=OpsCoord.validate,
            min_values=4,
            extract_cols=4,
            draw_func=self._line_for_1batch,
            norm=norm,
        )
    
    def mask(self, 
            image: Union[np.ndarray, torch.Tensor], 
            masks: Union[List[Union[np.ndarray, torch.Tensor]], Tuple[Union[np.ndarray, torch.Tensor]]],
            color: Union[Tuple[float, float, float], str] = (1.0, 0.0, 0.0), 
            alpha: float = 0.3,
            norm: Tuple[np.ndarray, type, type, str, Tuple[int, int]] = None,
            ) -> Union[np.ndarray, torch.Tensor]:
        """
        在图像上绘制掩码
        
        参数:
        - image: 输入图像 (单张或批量)
        - masks: 掩码数据，形状为 (n, h, w) 或 (h, w)
                 - n: 当前图像上的掩码数量
                 - h: 高度
                 - w: 宽度
        - color: 掩码颜色 (RGB格式)，默认红色
        - alpha: 透明度，默认0.5

        返回:
        - 绘制后的图像 (保持原始格式和数据类型)
        """
        if masks is None:
            return image
        # 1. 规范化图像输入
        image_np, orig_type, orig_dtype, orig_format, orig_size, _ = self._normalize_image(image) if norm is None else norm
        batch_size = image_np.shape[0]

        # 2. 准备绘制颜色
        draw_color = self._prepare_color(color, orig_dtype)

        # 3. 确保masks是列表格式
        if not isinstance(masks, list):
            # 如果掩码是四维 (b, n, h, w)，则将其转换为 (n, h, w) 的列表
            if isinstance(mask, OpsMask.VALID_TYPE) and mask_clean.ndim == 4 and mask_clean.shape[0] == batch_size:
                mask_clean = [mask_clean[i] for i in range(mask_clean.shape[0])]
            else:
                masks = [masks]

        # 4. 准备掩码数据
        masks_clean = []
        for mask in masks:
            # 转换为 NumPy 数组
            mask_clean = OpsFormat.mask(mask, dst_format="bhw", dst_dtype=np.float32, copy=True)
            masks_clean.append(mask_clean)

        # 5. 匹配批量大小
        if len(masks_clean) == 1 and batch_size > 1:
            masks_clean = masks_clean * batch_size
        elif len(masks_clean) != batch_size:
            raise ValueError(
                f"掩码数量({len(masks_clean)})与图像批量大小({batch_size})不匹配"
            )

        # 6. 批量绘制
        output_images = []
        for i in range(batch_size):
            img = image_np[i]
            img_masks = masks_clean[i]
            drawn_img = self._mask_for_1batch(img, img_masks, draw_color, alpha)
            output_images.append(drawn_img)
        
        # 极特殊情况：输出图像的列表中的元素不是数组（可能性极小）
        if not output_images or not isinstance(output_images[0], np.ndarray):
            output_images = [np.array(img) for img in output_images]

        # 7. 重建输出图像
        if batch_size > 1:
            output_np = np.stack(output_images)
        else:
            output_np = output_images[0]  # 已经是数组

        # 8. 恢复原始格式
        return OpsFormat.image(output_np, orig_format, orig_type)


def batch_to_list(data):
    """
    将带 batch 维度的数据（可以是 numpy 数组或 torch 张量）沿 batch 维度拆解成列表，
    每个元素的维度数量顺序不变，仅把原来的 batch 维度变为 1。

    参数：
    - data: 输入的数据，可以是 numpy 数组或 torch 张量。

    返回：
    - 包含拆解后数据的列表。
    """
    if isinstance(data, torch.Tensor):
        batch_size = data.shape[0]
        result_list = []
        for i in range(batch_size):
            single_tensor = data[i].unsqueeze(0)
            result_list.append(single_tensor)
        return result_list
    elif isinstance(data, np.ndarray):
        batch_size = data.shape[0]
        result_list = []
        for i in range(batch_size):
            single_array = np.expand_dims(data[i], axis=0)
            result_list.append(single_array)
        return result_list
    else:
        raise ValueError("输入数据应为 numpy 数组或 torch 张量。")

import comfy.utils
def image_list_to_batch(image_list, target_size=None, resize_method=None):
    """
    将图像列表转换为批次张量。
    
    参数:
        image_list (list): 包含 PIL 图像、numpy 数组或 torch 张量的列表。
        target_size (tuple, 可选): 目标尺寸 (width, height)，默认为空。
        resize_method (str, 可选): 缩放方法，默认为 "lanczos"。
    
    返回:
        torch.Tensor: 形状为 (B, H, W, C) 的批次张量。
    """
    # 格式化图像列表中的每个图像
    formatted_images = [format_image(img) for img in image_list]
    
    # 如果 target_size 为空，则自动获取第一个图像的宽高作为目标尺寸
    if target_size is None:
        first_image = formatted_images[0]
        target_size = (first_image.shape[2], first_image.shape[1])
    
    target_width, target_height = target_size
    
    # 使用 ComfyUI 的 common_upscale 函数将所有图像缩放到目标尺寸
    if resize_method is None:
        resize_method = "bicubic"

    resized_images = []
    for img in formatted_images:
        if img.shape[1:3] != (target_height, target_width):
            resized_img = comfy.utils.common_upscale(img.movedim(-1, 1), target_width, target_height, resize_method, "center").movedim(1, -1)
        else:
            resized_img = img
        resized_images.append(resized_img)

    # 将处理后的图像列表转换为单个张量
    image_batch = torch.cat(resized_images, dim=0)
    
    return image_batch

IMAGE_HASH_AHASH = "ahash"
IMAGE_HASH_PHASH = "phash"
IMAGE_HASH_DHASH = "dhash"

def get_hash_list():
    hashes = [
        IMAGE_HASH_AHASH,
        IMAGE_HASH_PHASH,
        IMAGE_HASH_DHASH,
    ]
    return hashes

def get_random_by_hash(image_urls, num = 4):
    hashes = list()
    dicts = {}
    while(True):
        image_url = random.choice(image_urls)
        if image_url in dicts:
            continue
        url = urlparse(image_url)
        file_name = os.path.basename(url.path)
        file_hash_str, file_suffix = os.path.splitext(file_name)
        if(len(hashes) == 0):
            hashes.append(file_hash_str)
            dicts[image_url] = 1
        else:
            for (batch_number, hash_str) in enumerate(hashes):
                # imagehash.ImageHash
                file_hash = imagehash.hex_to_hash(file_hash_str)
                hash = imagehash.hex_to_hash(hash_str)
                distance = file_hash - hash
                logger.info("file_hash_str:" + file_hash_str + ",hash_str:" + hash_str + ",distance:" + str(distance))
                if(distance > 3):
                    hashes.append(file_hash_str)
                    dicts[image_url] = 1
        if(len(dicts) >= num):
            break
    return list(dicts.keys())

def organization_image_list(*images, mean_threshold=None):
    """
    组织输入的 1 个或多个 (b, h, w, c) 形状的 float32 型 np 数组、torch 张量或 tf 张量图像，
    返回整理后的图像列表、掩码列表、原始形状列表以及最小形状。
    
    参数：
        *images: 输入图像，形状为 (b, h, w, c) 或 (h, w, c)。
        mean_threshold (None | float | int): 均值阈值。默认为 None，表示不使用均值阈值生成掩码。
        
    返回：
        image_list (list): 整理后的图像列表，每个元素形状为 (1, h, w, c)。
        mask_list (list): 整理后的掩码列表，每个元素形状为 (1, h, w)。
        shape_list (list): 原始形状列表，每个元素为 (h, w)。
        min_shape (tuple): 最小形状 (min_h, min_w)。
        max_shape (tuple): 最大形状 (max_h, max_w)。
    """
    image_list = []
    mask_list = []
    shape_list = []

    for img in images:
        if img is None:
            continue  # 如果图像为 None，则跳过
        if not isinstance(img, (np.ndarray, torch.Tensor)):
            raise ValueError(f"Unsupported image type: {type(img)}. Expected np.ndarray or torch.Tensor.")
        
        # 确保图像为 (b, h, w, c) 形状
        img = OpsFormat.image(img, dst_format='bhwc')
        batch_size, h, w, c = img.shape

        # 提取掩码
        mask = None
        if c == 4:  # 提取 alpha 通道作为掩码
            mask = img[..., 3]
        elif mean_threshold is not None:  # 如果允许使用均值生成掩码
            if isinstance(img, np.ndarray):
                mean_value = np.mean(img, axis=-1)
            elif isinstance(img, torch.Tensor):
                mean_value = torch.mean(img, dim=-1)
            mask_bool = (mean_value >= mean_threshold)
            mask = OpsType.convert(mask_bool, img.dtype)

        # 拆解 batch > 1 的图像和掩码
        if batch_size > 1:
            for i in range(batch_size):
                single_image = img[i][None, ...]
                single_mask = mask[i][None, ...] if mask is not None else None
        else:
            single_image = img
            single_mask = mask

        # 将图像和掩码添加到列表中
        image_list.append(single_image)
        mask_list.append(single_mask)
        shape_list.append((h, w))

    # 计算最小和最大形状
    if shape_list:
        min_shape = (min(h for h, w in shape_list), min(w for h, w in shape_list))
        max_shape = (max(h for h, w in shape_list), max(w for h, w in shape_list))
    else:
        min_shape = max_shape = (0, 0)

    return image_list, mask_list, shape_list, min_shape, max_shape

def organization_mask_list(mask_1, mask_2=None, mask_3=None, mask_4=None):
    """
    组织输入的 1 个或多个 (b, h, w) 形状的 float32 型 np 数组、torch 张量或 tf 张量掩码，
    返回整理后的掩码列表、原始形状列表以及最小形状。

    参数：
        mask_1 (np.ndarray | torch.Tensor): 输入掩码 1，形状为 (b, h, w)。
        mask_2 (np.ndarray | torch.Tensor, optional): 输入掩码 2，形状为 (b, h, w)。
        mask_3 (np.ndarray | torch.Tensor, optional): 输入掩码 3，形状为 (b, h, w)。
        mask_4 (np.ndarray | torch.Tensor, optional): 输入掩码 4，形状为 (b, h, w)。

    返回：
        mask_list (list): 整理后的掩码列表，每个元素形状为 (1, h, w)。
        shape_list (list): 原始形状列表，每个元素为 (h, w)。
        min_shape (tuple): 最小形状 (min_h, min_w)。
        max_shape (tuple): 最大形状 (max_h, max_w)。
    """
    mask_list = []
    shape_list = []
    min_h, min_w = float('inf'), float('inf')
    max_h, max_w = 0, 0

    for mask in [mask_1, mask_2, mask_3, mask_4]:
        if mask is not None and isinstance(mask, (np.ndarray, torch.Tensor)):
            batch_size, h, w = mask.shape

            for i in range(batch_size):
                # 拆解掩码
                single_mask = mask[i][None, ...]  # 拆解成 (1, h, w) 形状
                mask_list.append(single_mask)

                shape_list.append((h, w))

                # 更新最小和最大形状
                min_h = min(min_h, h)
                min_w = min(min_w, w)
                max_h = max(max_h, h)
                max_w = max(max_w, w)
        # elif mask is not None:
            # 如果掩码不为空，但不是 numpy 数组、torch 张量或 tf 张量，则发出 warning 并继续
            # logger.warning(f"Unsupported mask type: {type(mask)}")

    min_shape = (min_h, min_w)
    max_shape = (max_h, max_w)

    return mask_list, shape_list, min_shape, max_shape

def get_ic_image(image, direction="auto"):
    """
    根据输入的图像生成一个用于 InContextLora 的新图像。
    
    参数:
        image (torch.Tensor): 形状为 (b, h, w, c) 的 float32 型 torch 张量。
        direction (str): 指定全1区域的方向，可选值为 "auto", "right", "left", "top", "bottom"。
    
    返回:
        extended_image: 形状为 (b, h, w*2, c) 或 (b, h*2, w, c)。
    """
    # 获取图像的宽高
    b, h, w, c = image.shape

    # 如果指定的方向是 "auto"，根据图像本身宽高判断在右或者下的较长的一边进行扩展
    if direction == "auto":
        if w <= h:
            direction = "right"
        else:
            direction = "bottom"

    # 定义方向到扩展的图像大小和需要调用的 OpsResize 类的内部方法
    direction_map = {
        "top": ((h * 2, w), OpsResize.align_bottomright),
        "right": ((h, w * 2), OpsResize.align_topleft),
        "bottom": ((h * 2, w), OpsResize.align_topleft),
        "left": ((h, w * 2), OpsResize.align_bottomright),
    }

    if direction not in direction_map:
        raise ValueError("Invalid direction. Expected 'auto', 'right', 'left', 'top', or 'bottom'.")

    # 获取新的图像大小和相应的 OpsResize 方法
    new_shape, resize_method = direction_map[direction]

    # 调用 OpsResize 类的方法完成扩展
    extended_image = resize_method(image, new_shape[1], new_shape[0])

    # 确保返回的图像形状符合预期
    if direction in ["right", "left"]:
        expected_shape = (b, h, w * 2, c)
    else:
        expected_shape = (b, h * 2, w, c)

    assert extended_image.shape == expected_shape, f"Expected shape {expected_shape}, but got {extended_image.shape}"

    return extended_image