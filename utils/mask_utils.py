from types import SimpleNamespace
from typing import List, Tuple, Union

import torch
import torchvision
import torchvision.transforms as TT

import numpy as np
import cv2
from scipy import ndimage, spatial


from PIL import Image, ImageOps

import comfy
from .common_utils import FormatMask, OpsResize, OpsType, keypoints_from_edge, get_box_xyxy

from ..utils.logger import logger


class OpsMask:
    """
    处理掩码的静态工具类，支持 numpy 和 torch 数据类型。
    """
    VALID_TYPE = (np.ndarray, torch.Tensor)

    @classmethod
    def validate(cls, mask):
        """
        校验掩码是否有效，并返回详细的验证结果对象。

        参数:
            mask (np.ndarray, torch.Tensor): 输入掩码。

        返回:
            object: 包含验证结果的对象。
        """
        result = SimpleNamespace(valid=None, otype=None, dtype=None, stype=None, size=None)

        try:
            # 检查数据类型
            if not isinstance(mask, cls.VALID_TYPE):
                raise(f"OpsMask.validate Input data type [{type(mask)}] is not supported. Supported types are: {cls.VALID_TYPE}.")

            result.otype = type(mask)

            # 检查数据 dtype
            result.dtype = mask.dtype

            # 检查形状并确定形状类型
            shape = mask.shape
            ndim = len(shape)
            if ndim not in [2, 3, 4]:
                raise(f"OpsMask.validate Unsupported number of dimensions: {ndim}. Supported dimensions are: 2, 3, 4.")

            channels = shape[-1] if ndim > 2 else None

            if ndim == 3:
                if channels in [1, 3, 4]:
                    result.stype, result.size = 'hwc', (shape[0], shape[1])
                else:
                    result.stype, result.size = 'bhw', (shape[1], shape[2])
            elif ndim == 4:
                if channels in [1, 3, 4]:
                    result.stype, result.size = 'bhwc', (shape[1], shape[2])
                else:
                    result.stype, result.size = 'bchw', (shape[2], shape[3])
            else:  # ndim == 2
                result.stype, result.size = 'hw', shape

            valid = True
 
            return result

        except Exception as e:
            print(f"OpsMask.validate An error occurred during validation: {e}")
            return result

    @staticmethod
    def norm(masks, width, height):
        """
        对掩码进行归一化处理。

        参数:
        - masks: ndarray/tensor, 形状为 (b, h, w) 或 (h, w) 的掩码数组/张量
        - width: int, 原始坐标系的宽度
        - height: int, 原始坐标系的高度

        返回:
        - 张量, 归一化后的掩码数组/张量，形状与输入相同
        """
        ndim = len(masks.shape)
        norm_masks = masks[None, ...] if ndim == 2 else masks

        norm_masks = masks.copy() if isinstance(masks, np.ndarray) else \
                    masks.clone() if isinstance(masks, torch.Tensor) else \
                    masks * 1.0  # 确保张量为浮点数

        # 创建网格索引
        y_indices, x_indices = np.meshgrid(np.arange(masks.shape[-2]), np.arange(masks.shape[-1]), indexing='ij')
        if isinstance(masks, torch.Tensor):
            y_indices = torch.tensor(y_indices).to(masks.device)
            x_indices = torch.tensor(x_indices).to(masks.device)

        norm_masks = norm_masks * (x_indices / width + y_indices / height)

        return norm_masks[0] if ndim == 2 else norm_masks

    @staticmethod
    def denorm(norm_masks, src_width, src_height, tgt_width=None, tgt_height=None):
        """
        将归一化的掩码反归一化回原始坐标。

        参数:
        - norm_masks: ndarray/tensor, 形状为 (b, h, w) 或 (h, w) 的归一化掩码数组/张量
        - src_width: int, 原始坐标系的宽度
        - src_height: int, 原始坐标系的高度
        - tgt_width: int, 目标坐标系的宽度，默认为 None，表示与 src_width 相同
        - tgt_height: int, 目标坐标系的宽度，默认为 None，表示与 src_height 相同

        返回:
        - 张量, 反归一化后的掩码数组/张量，形状与输入相同
        """
        ndim = len(norm_masks.shape)
        denorm_masks = norm_masks[None, ...] if ndim == 2 else norm_masks

        denorm_masks = norm_masks.copy() if isinstance(norm_masks, np.ndarray) else \
                    norm_masks.clone() if isinstance(norm_masks, torch.Tensor) else \
                    norm_masks * 1.0  # 确保张量为浮点数

        # 创建网格索引
        y_indices, x_indices = np.meshgrid(np.arange(norm_masks.shape[-2]), np.arange(norm_masks.shape[-1]), indexing='ij') 
        if isinstance(norm_masks, torch.Tensor):
            y_indices = torch.tensor(y_indices).to(norm_masks.device)
            x_indices = torch.tensor(x_indices).to(norm_masks.device)

        # 反归一化
        if tgt_width is None and tgt_height is None:
            denorm_masks = denorm_masks / (x_indices / src_width + y_indices / src_height)


        return denorm_masks[0] if ndim == 2 else denorm_masks

    @classmethod
    def merge_batch(cls, mask, validity=None):
        """
        将 bhw 形状的掩码张量合并为一个 1hw 形状的掩码。
        
        参数:
            mask (torch.Tensor): 掩码张量，形状为 (B, H, W)。
        
        返回:
            torch.Tensor: 合并后的掩码，形状为 (1, H, W)。
        """
        VA = cls.validate(mask) if validity is None else validity

        if "b" not in VA.stype:
            return mask
        
        # 根据掩码的数据类型选择合适的合并方法
        if VA.dtype == torch.bool:
            # 合并布尔掩码
            merged_mask = torch.any(mask, dim=0, keepdim=True)
        else:
            # 合并浮点掩码
            merged_mask = torch.amax(mask, dim=0, keepdim=True)
        
        print(f"merged_mask.shape: {merged_mask.shape}")
        return merged_mask

    @staticmethod
    def _extract_connected_area(mask_bool, num=1):
        """
        按面积大小提取单个图像中的连通非零区域。

        参数:
            mask_bool (np.ndarray): 布尔类型的掩码，形状为 (H, W)。
            num (int): 按从大到小顺序提取连通区域的数量，默认值为 1。

        返回:
            np.ndarray: 与输入形状一致的布尔掩码，仅按面积大小保留指定数量的连通非零区域。
        """
        if not isinstance(mask_bool, np.ndarray) or mask_bool.dtype != bool:
            raise ValueError("Input mask must be a boolean NumPy array.")

        if mask_bool.ndim != 2:
            raise ValueError("Input mask must have shape (H, W).")

        # 标记连通区域
        labeled_mask, num_features = ndimage.label(mask_bool)

        if num_features > 0:
            # 计算每个连通区域的面积（忽略背景标签0）
            sizes = ndimage.sum(mask_bool, labeled_mask, index=np.arange(1, num_features + 1))

            # 获取按面积从大到小的 num 个连通区域的标签
            sorted_labels = np.argsort(sizes)[-num:] + 1
            extracted_mask = np.isin(labeled_mask, sorted_labels)
        else:
            extracted_mask = np.zeros_like(mask_bool, dtype=bool)

        return extracted_mask

    @staticmethod
    def _adjust_threshold(mask, threshold):
        """
        根据掩码的 dtype 调整阈值。

        参数:
            mask (np.ndarray, torch.Tensor): 输入掩码。
            threshold (float or int): 初始阈值。

        返回:
            float or int: 调整后的阈值。
        """
        # 支持的 uint8 类型
        uint8_types = (np.uint8, torch.uint8)

        # 支持的浮点类型
        float_types = (np.float16, np.float32, np.float64,
                       torch.float16, torch.float32, torch.float64)

        dtype = mask.dtype if isinstance(mask, (np.ndarray, torch.Tensor)) else None

        logger.warning(f"OpsMask._adjust_threshold dtype: {dtype}")
        if dtype is None:
            raise TypeError("Unsupported tensor type.")

        if dtype in (np.bool_, torch.bool):
            return threshold  # 如果是布尔类型，不需要调整阈值
        elif dtype in uint8_types:
            if 0 <= threshold <= 1:
                threshold = int(threshold * 255)
        elif dtype in float_types:
            if isinstance(threshold, int) and 1 <= threshold <= 255:
                threshold = threshold / 255
        else:
            raise TypeError(f"Unsupported mask dtype: {dtype}. Expected one of {uint8_types + float_types}.")

        return threshold

    def _zero_coord(batch_size, dtype, device=None):
        """
        创建一个零坐标。
        """
        if dtype == torch.Tensor:
            return torch.zeros((batch_size, 2), dtype=torch.float32, device=device)
        else:  # 默认为 NumPy 数组
            return np.zeros((batch_size, 2), dtype=np.float32)
        
    def _defult_box(batch_size, dtype=torch.Tensor, device=None):
        """
        创建一个默认的边界框。
        """
        if dtype == torch.Tensor:
            return torch.tensor([[0, 0, 1, 1]], dtype=torch.float32, device=device).expand(batch_size, -1)
        else:  # 默认为 NumPy 数组
            return np.array([[0, 0, 1, 1]], dtype=np.float32).repeat(batch_size, axis=0)

    @classmethod
    def empty(cls, shape: Tuple[int], ndim:int=3, dtype:type=torch.float32) -> Union[np.ndarray, torch.Tensor]:
        """
        创建一个全零的掩码，支持输出为 numpy 或 torch 格式，并支持指定数据类型。

        参数:
            shape (tuple): 掩码的形状，例如 (H, W) 或 (B, H, W)。
            ndim (int or str): 指定形状的维度类型，可以是以下之一：
                - 2 或 'hw'：表示高度和宽度，不包含批量维度。
                - 3 或 'bhw'：表示批量、高度和宽度，包含批量维度。这是默认值。
            dtype (str or type or dtype): 指定输出格式和数据类型，可以是以下类型之一：
                - 字符串: 'numpy', 'torch'
                - 类型对象: np.ndarray, torch.Tensor
                - 数据类型: np.float32, torch.int64, np.uint8 等
                默认值为 torch.Tensor。

        返回:
            np.ndarray 或 torch.Tensor: 全零掩码，形状为 `shape`，数据类型为 `dtype`。

        异常:
            ValueError: 如果 dtype 不是支持的类型或字符串。
        """
        if len(shape) == 3:
            shape = shape[1:]
        elif len(shape) != 2:
            raise ValueError("shape must be 2D or 3D")

        if ndim == 2 or ndim == "hw":
            empty_mask = np.zeros(shape)
        elif ndim == 3 or ndim == "bhw" or ndim is None:
            empty_mask = np.zeros((1,) + shape) # 创建一个形状为 (1, H, W) 的全零 numpy 数组
        elif ndim < 2:
            logger.warning(f"ndim must be 2 or 3, but got {ndim}, will use 2")
            empty_mask = np.zeros(shape)
        else:
            logger.warning(f"ndim must be 2 or 3, but got {ndim}, will use 3")
            empty_mask = np.zeros((1,) + shape) # 创建一个形状为 (1, H, W) 的全零 numpy 数组

        # 使用 Type 类创建并转换空掩码
        return OpsType.convert(empty_mask, dtype=dtype)

    @staticmethod
    def binary(mask, threshold=4e-3, dtype=None, validity=None):
        """
        将掩码布尔型二值化。

        参数:
            mask (np.ndarray, torch.Tensor): 输入掩码，形状为 (H, W) 或 (B, H, W)。
            threshold (float or int): 零像素阈值，低于此阈值的像素将被视为零。默认值为 4e-3。
            dtype: 返回结果的数据类型，默认为与输入相同类型。
            validity: 已验证的有效性对象，默认为 None。

        返回:
            np.ndarray, torch.Tensor: 形状与 mask 相同的二值掩码，其中 True 表示非零像素，False 表示零像素。
        """
        VA = OpsMask.validate(mask) if validity is None else validity
        if VA.stype not in ("bhw", "hw"):
            raise ValueError(f"Unsupported mask shape type: : {VA.stype}.")

        # 如果掩码已经是布尔型，直接返回
        if VA.dtype == bool:
            return mask

        # 根据 dtype 和 threshold 类型调整 threshold
        adjusted_threshold = OpsMask._adjust_threshold(mask, threshold)

        # 确保掩码是批次形式 (B, H, W)，即使对于单个掩码也增加批次维度
        if VA.stype == "hw":
            mask = mask[None, ...]

        # 应用阈值处理
        mask_binary = mask >= adjusted_threshold

        # 如果原始掩码是 (H, W) 形状，则恢复输出为 (H, W)
        if VA.stype == "hw":
            mask_binary = mask_binary.squeeze(0)

        logger.info(f"OpsMask binary shape: {mask_binary.shape}, dtype: {mask_binary.dtype}")
        logger.debug(f"OpsMask binary: {mask_binary}")
        return OpsType.convert(mask_binary, dtype)

    @staticmethod
    def retain_nonzero(mask, threshold=4e-3, num=1, dtype=None, validity=None):
        """
        保留掩码中最大的连通非零区域，并返回与输入数据类型一致的结果。

        参数:
            mask (np.ndarray, torch.Tensor): 输入掩码，形状为 (H, W) 或 (B, H, W)。
            threshold (float): 非零判定阈值，默认值为 4e-3。
            num (int): 保留的最大连通区域数量，默认值为 1。

        返回:
            np.ndarray, torch.Tensor: 与输入形状和数据类型一致的掩码，仅保留指定数量的最大的连通非零区域。
        """

        VA = OpsMask.validate(mask) if validity is None else validity
        if VA.stype not in ("bhw", "hw"):
            raise ValueError(f"Unsupported mask shape type: : {VA.stype}.")

        # 将掩码转换为 NumPy 数组并过滤非零区域
        mask_binary = OpsMask.binary(mask, threshold, dtype=np.ndarray, validity=VA)
        logger.info(f"OpsMask binary shape: {mask_binary.shape}, dtype: {mask_binary.dtype}")

        # 处理批量掩码或单个掩码
        if VA.stype == "bhw":  # 批量掩码 (B, H, W)
            retained_masks_bool = np.array([OpsMask._extract_connected_area(mask_binary[b], num) for b in range(mask_binary.shape[0])])
        elif VA.stype == "hw":  # 单个掩码 (H, W)
            retained_masks_bool = OpsMask._extract_connected_area(mask_binary, num)
        else:
            raise ValueError(f"Unsupported mask shape type: {VA.stype}.")

        # 将结果转换为目标类型
        if dtype is None:
            retained_masks_bool = OpsType.convert(retained_masks_bool, VA.otype)
        else:
            retained_masks_bool = OpsType.convert(retained_masks_bool, dtype)
            mask = OpsType.convert(mask, dtype)

        # 应用布尔掩码到原始掩码上，以保留原始值
        retained_masks = mask * retained_masks_bool

        return retained_masks

    @staticmethod
    def nonzero_box(mask, threshold=4e-3, dtype=None, validity=None):
        VA = OpsMask.validate(mask) if validity is None else validity
        if VA.stype not in ("bhw", "hw"):
            raise ValueError(f"Unsupported mask shape type: {VA.stype}.")

        # 将掩码转换为 二值掩码
        mask_binary = OpsMask.binary(mask, threshold, validity=VA)

        # 获取掩码的维度
        batch_size = mask.shape[0] if VA.stype == "bhw" else 1

        if VA.otype == torch.Tensor:
            box = torch.zeros((batch_size, 4), dtype=torch.float32, device=mask.device)
        else:  # 默认为 NumPy 数组
            box = np.zeros((batch_size, 4), dtype=np.float32)

        for b in range(batch_size):
            current_mask = mask_binary[b] if VA.stype == "bhw" else mask_binary

            if VA.otype == torch.Tensor:
                nonzero_indices = current_mask.nonzero().t()
            else:  # 默认为 NumPy 数组
                nonzero_indices = np.where(current_mask)

            if len(nonzero_indices) == 0 or (len(nonzero_indices[0]) == 0 and len(nonzero_indices[1]) == 0):
                print(f"No non-zero elements found for batch {b}.")
                continue

            if VA.otype == torch.Tensor:
                y_indices, x_indices = nonzero_indices[0], nonzero_indices[1]
            else:  # 默认为 NumPy 数组
                y_indices, x_indices = nonzero_indices

            y_min, y_max = y_indices.min(), y_indices.max()
            x_min, x_max = x_indices.min(), x_indices.max()

            if VA.otype == torch.Tensor:
                box[b] = torch.tensor([x_min, y_min, x_max, y_max], dtype=torch.float32, device=mask.device)
            else:  # 默认为 NumPy 数组
                box[b] = [x_min, y_min, x_max, y_max]

        box = OpsType.convert(box, dtype)
        logger.debug(f"box:{box}, box.shape: {box.shape}, dtype: {box.dtype}")
        return box

    @staticmethod
    def slice_box(mask, box, dtype=None, validity=None):
        """
        根据给定的边界框对掩码进行切片，并返回切片后的掩码列表。

        参数:
            mask (np.ndarray, torch.Tensor): 输入掩码，形状为 (H, W) 或 (B, H, W)。
            box (np.ndarray): 边界框，形状为 (B, 4) 或 (4,)，每个边界框为 [x_min, y_min, x_max, y_max]。
            dtype (type): 目标数据类型，例如 np.float32, torch.Tensor。
            validity (OpsMask.ValidationResult): 掩码的验证结果，如果未提供则重新验证。

        返回:
            list of np.ndarray, torch.Tensor: 列表中的每个元素是一个形状为 (H, W) 或 (1, H, W) 的掩码。
        """
        VA = OpsMask.validate(mask) if validity is None else validity
        if VA.stype not in ("bhw", "hw"):
            raise ValueError(f"Unsupported mask shape type: {VA.stype}.")

        is_2d = VA.stype == "hw"
        B = 1 if is_2d else mask.shape[0]

        if dtype is None:
            dtype = VA.dtype

        mask_np = OpsType.convert(mask, np.float32)  # 将掩码转换为 NumPy 数组，以便进行切片操作

        if isinstance(box, torch.Tensor):
            box = box.numpy()  # 确保边界框为 NumPy 数组
        elif isinstance(box, np.ndarray):
            pass
        else:
            raise TypeError(f"Unsupported box type: {type(box)}.")

        sliced_masks = []
        for b in range(B):
            x_min, y_min, x_max, y_max = map(int, box[b] if box.ndim == 2 else box)

            # 计算切片后的高度和宽度
            H = y_max - y_min + 1  # 切片范围是 [y_min, y_max]，包含 y_max
            W = x_max - x_min + 1  # 切片范围是 [x_min, x_max]，包含 x_max

            # 创建一个全零的掩码
            final_mask = np.zeros((1, H, W) if not is_2d else (H, W), dtype=np.float32)

            if x_min < x_max and y_min < y_max:
                # 将切片后的掩码放入正确的位置
                h_slice = slice(y_min, y_max + 1)  # 切片范围是 [y_min, y_max + 1)
                w_slice = slice(x_min, x_max + 1)  # 切片范围是 [x_min, x_max + 1)
                if is_2d:
                    final_mask = mask_np[h_slice, w_slice]
                else:
                    final_mask[0] = mask_np[b, h_slice, w_slice]

            # 将结果转换回原始数据类型并添加到列表中
            sliced_mask_converted = OpsType.convert(final_mask, dtype)
            sliced_masks.append(sliced_mask_converted)

        return sliced_masks

    @classmethod
    def slice_nonzero(cls, mask, threshold=4e-3, num=1, dtype=None, validity=None):
        """
        按照阈值和数量要求保留最终需要的非零区域后，将非零区域按边界框切片出来形成新的mask列表。

        参数:
            mask (np.ndarray, torch.Tensor): 输入掩码，形状为 (H, W) 或 (B, H, W)。
            threshold (float): 非零判定阈值，默认值为 4e-3。
            num (int): 保留的最大连通区域数量，默认值为 1。
            dtype (type): 目标数据类型，例如 np.float32, torch.Tensor。
            validity (OpsMask.ValidationResult): 掩码的验证结果，如果未提供则重新验证。
            box (np.ndarray): 边界框，形状为 (B, 4) 或 (4,)，每个边界框为 [x_min, y_min, x_max, y_max]。

        返回:
            list of np.ndarray, torch.Tensor: 列表中的每个元素是一个形状为 (H, W) 或 (1, H, W) 的掩码。
        """
        VA = cls.validate(mask) if validity is None else validity
        if VA.stype not in ("bhw", "hw"):
            raise ValueError(f"Unsupported mask shape type: {VA.stype}.")

        if dtype is None:
            dtype = VA.dtype

        # 保留指定数量的非零区域
        retained_mask = cls.retain_nonzero(mask, threshold, num, validity=VA)

        # 提前计算所有批次的边界框
        box = cls.nonzero_box(retained_mask, threshold, validity=VA)

        # 调用 slice_box 方法进行切片
        sliced_masks = cls.slice_box(retained_mask, box, dtype, validity=VA)

        return sliced_masks

    @staticmethod
    def _create_meshgrid(height, width, dtype):
        if dtype == torch.Tensor:
            y_grid, x_grid = torch.meshgrid(torch.arange(height), torch.arange(width), indexing='ij')
            return y_grid.float(), x_grid.float()
        elif dtype == np.ndarray:
            y_grid, x_grid = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
            return y_grid.astype(float), x_grid.astype(float)
        else:
            raise ValueError("Unsupported tensor type.")

    @classmethod
    def _prepare_common(cls, mask, threshold=4e-3, validity=None):
        """
        准备不同类型的中心点计算所需的共有数据。
        """
        VA = cls.validate(mask) if validity is None else validity
        if VA.stype not in ("bhw", "hw"):
            raise ValueError(f"Unsupported mask shape type: {VA.stype}.")

        logger.debug(f"mask shape before binary conversion: {mask.shape}")
        mask_binary = cls.binary(mask, threshold, validity=VA)
        logger.debug(f"mask_binary shape after binary conversion: {mask_binary.shape}")

        batch_size = mask.shape[0] if VA.stype == "bhw" else 1
        height, width = VA.size[-2:]  # 获取高度和宽度

        y_grid, x_grid = cls._create_meshgrid(height, width, VA.otype)
        logger.debug(f"x_grid and y_grid shapes after creation: {x_grid.shape}, {y_grid.shape}")

        # 确保所有张量具有相同的批次维度
        if VA.stype == "hw":
            mask_binary = mask_binary[None, ...]  # 增加批次维度
            x_grid = x_grid[None, ...]
            y_grid = y_grid[None, ...]
            logger.debug(f"After adding batch dimension: mask_binary={mask_binary.shape}, x_grid={x_grid.shape}, y_grid={y_grid.shape}")
        else:  # 如果是 'bhw' 类型，则确保 x_grid 和 y_grid 也具有批次维度
            if isinstance(x_grid, np.ndarray):
                x_grid = np.broadcast_to(x_grid[None, ...], (batch_size, *x_grid.shape))
                y_grid = np.broadcast_to(y_grid[None, ...], (batch_size, *y_grid.shape))
            elif isinstance(x_grid, torch.Tensor):
                x_grid = x_grid[None, ...].expand(batch_size, -1, -1)
                y_grid = y_grid[None, ...].expand(batch_size, -1, -1)
            logger.debug(f"After expanding batch dimension: x_grid={x_grid.shape}, y_grid={y_grid.shape}")

        if isinstance(mask_binary, torch.Tensor):
            nonzero_count = mask_binary.sum(dim=(-2, -1), keepdim=True)
        elif isinstance(mask_binary, np.ndarray):
            nonzero_count = mask_binary.sum(axis=(-2, -1), keepdims=True)
        else:
            raise TypeError(f"Unsupported tensor type: {type(mask_binary)}")
        logger.debug(f"nonzero_count shape: {nonzero_count.shape}, nonzero_count: {nonzero_count}")

        valid_masks = nonzero_count > 0
        invalid_masks = ~valid_masks.squeeze()

        center_coord = cls._zero_coord(batch_size, VA.otype, mask.device if VA.otype == torch.Tensor else None)

        return center_coord, valid_masks, invalid_masks, nonzero_count, height, width, mask_binary, x_grid, y_grid

    @classmethod
    def mass_center(cls, mask, threshold=4e-3, dtype=None, validity=None):
        """
        以非零区域的灰度作为权重，计算掩码的重心。
        """
        VA = cls.validate(mask) if validity is None else validity
        logger.debug(f"mask shape: {mask.shape}, dtype: {mask.dtype}.")
        
        center_coord, valid_masks, invalid_masks, _, height, width, mask_binary, x_grid, y_grid = cls._prepare_common(mask, threshold, validity=VA)
        logger.debug(f"Final shapes: center_coord={center_coord.shape}, valid_masks={valid_masks.shape}, invalid_masks={invalid_masks.shape}, height={height}, width={width}, mask_binary={mask_binary.shape}, x_grid={x_grid.shape}, y_grid={y_grid.shape}.")
        # logger.debug(f"valid_masks: {valid_masks}")

        weighted_values = mask * mask_binary  # 使用原始灰度值作为权重
        logger.debug(f"mask shape: {mask.shape}, dtype: {mask.dtype}. mask_binary shape: {mask_binary.shape}, dtype: {mask_binary.dtype}. weighted_values shape: {weighted_values.shape}, dtype: {weighted_values.dtype}.")

        # 确保加权值和网格具有相同的形状
        if weighted_values.shape != x_grid.shape or weighted_values.shape != y_grid.shape:
            raise ValueError(f"Weighted values shape {weighted_values.shape} and grid shapes {x_grid.shape}, {y_grid.shape} do not match.")

        # 根据不同的库类型选择求和方法
        if isinstance(weighted_values, np.ndarray):
            weighted_sum_x = (x_grid * weighted_values).sum(axis=(-2, -1))
            weighted_sum_y = (y_grid * weighted_values).sum(axis=(-2, -1))
            total_weight = weighted_values.sum(axis=(-2, -1), keepdims=True)
        elif isinstance(weighted_values, torch.Tensor):
            weighted_sum_x = (x_grid * weighted_values).sum(dim=(-2, -1))
            weighted_sum_y = (y_grid * weighted_values).sum(dim=(-2, -1))
            total_weight = weighted_values.sum(dim=(-2, -1), keepdim=True)
        else:
            raise TypeError("Unsupported tensor type.")

        logger.debug(f"weighted_sum_x shape: {weighted_sum_x.shape}, weighted_sum_y shape: {weighted_sum_y.shape}, total_weight shape: {total_weight.shape} and dtype: {total_weight.dtype}")

        # 确保总重量不为零，以避免除以零
        if isinstance(total_weight, np.ndarray):
            total_weight = np.where(total_weight == 0, 1.0, total_weight)
        elif isinstance(total_weight, torch.Tensor):
            total_weight = torch.where(total_weight == 0, torch.tensor(1.0, device=total_weight.device), total_weight)

        # 确保形状与索引兼容
        weighted_sum_x = weighted_sum_x[..., None]  # 扩展为 [batch_size, 1]
        weighted_sum_y = weighted_sum_y[..., None]  # 扩展为 [batch_size, 1]
        total_weight = total_weight.squeeze()[..., None]  # 移除额外维度并扩展至 [batch_size, 1]

        # 确保 valid_masks 是一维张量
        valid_masks = valid_masks.squeeze()
        invalid_masks = invalid_masks.squeeze()

        # 确保有效掩码存在
        if isinstance(valid_masks, np.ndarray):
            if np.any(valid_masks):
                valid_indices = np.nonzero(valid_masks)[0]
                center_coord[valid_indices, 0] = weighted_sum_x[valid_indices].squeeze() / total_weight[valid_indices].squeeze()
                center_coord[valid_indices, 1] = weighted_sum_y[valid_indices].squeeze() / total_weight[valid_indices].squeeze()
        elif isinstance(valid_masks, torch.Tensor):
            if torch.any(valid_masks):
                valid_indices = valid_masks.nonzero(as_tuple=True)[0]
                center_coord[valid_indices, 0] = weighted_sum_x[valid_indices].squeeze() / total_weight[valid_indices].squeeze()
                center_coord[valid_indices, 1] = weighted_sum_y[valid_indices].squeeze() / total_weight[valid_indices].squeeze()

        # 处理无效掩码
        if isinstance(invalid_masks, np.ndarray):
            if np.any(invalid_masks):
                invalid_indices = np.nonzero(invalid_masks)[0]
                center_coord[invalid_indices] = [width / 2, height / 2]
        elif isinstance(invalid_masks, torch.Tensor):
            if torch.any(invalid_masks):
                invalid_indices = invalid_masks.nonzero(as_tuple=True)[0]
                center_coord[invalid_indices] = [width / 2, height / 2]

        logger.debug(f"Final center_coord: {center_coord}")

        return OpsType.convert(center_coord, dtype=dtype)

    @classmethod
    def form_center(cls, mask, threshold=4e-3, dtype=None, validity=None):
        """
        计算非零像素个数的平均坐标（几何中心）。
        """
        VA = cls.validate(mask) if validity is None else validity
        # 调用 _prepare_common 函数准备通用数据
        center_coord, valid_masks, invalid_masks, nonzero_count, height, width, mask_binary, x_grid, y_grid = cls._prepare_common(mask, threshold, validity=VA)

        # 确保 valid_masks 和 invalid_masks 是一维张量
        valid_masks = valid_masks.squeeze()
        invalid_masks = invalid_masks.squeeze()

        # 确保 nonzero_count 不为零以避免除零错误
        nonzero_count = torch.where(nonzero_count == 0, torch.tensor(1.0, device=nonzero_count.device), nonzero_count)
        logger.debug(f"nonzero_count after handling zeros: {nonzero_count.shape}, values: {nonzero_count}")

        if torch.any(valid_masks):  # 如果存在有效掩码
            valid_indices = valid_masks.nonzero(as_tuple=True)[0]  # 获取有效掩码的索引
            logger.debug(f"valid_indices: {valid_indices}")

            # 计算有效掩码中非零像素的 x 和 y 坐标和
            nonzero_x = (x_grid * mask_binary).sum(dim=(-2, -1), keepdim=True)
            nonzero_y = (y_grid * mask_binary).sum(dim=(-2, -1), keepdim=True)
            logger.debug(f"nonzero_x shape: {nonzero_x.shape}, values: {nonzero_x}")
            logger.debug(f"nonzero_y shape: {nonzero_y.shape}, values: {nonzero_y}")

            # 确保形状兼容以进行索引操作
            nonzero_count = nonzero_count.squeeze().unsqueeze(-1)  # 调整 nonzero_count 的形状
            logger.debug(f"nonzero_count adjusted shape: {nonzero_count.shape}, values: {nonzero_count}")

            # 计算并分配重心坐标
            center_coord[valid_indices, 0] = (nonzero_x[valid_indices] / nonzero_count[valid_indices]).squeeze(-1)
            center_coord[valid_indices, 1] = (nonzero_y[valid_indices] / nonzero_count[valid_indices]).squeeze(-1)
            logger.debug(f"center_coord after valid updates: {center_coord}")

        if torch.any(invalid_masks):  # 如果存在无效掩码
            invalid_indices = invalid_masks.nonzero(as_tuple=True)[0]
            logger.debug(f"invalid_indices: {invalid_indices}")
            center_coord[invalid_indices] = [width / 2, height / 2]  # 分配默认的中心坐标
            logger.debug(f"center_coord after invalid updates: {center_coord}")

        logger.debug(f"Final center_coord: {center_coord}")  # 打印最终的重心坐标

        return OpsType.convert(center_coord, dtype=dtype)  # 返回转换后的结果

    @staticmethod
    def _is_all_zeros(tensor):
        """Check if a tensor or array is all zeros."""
        if isinstance(tensor, np.ndarray):
            return not np.any(tensor)
        elif isinstance(tensor, torch.Tensor):
            return not torch.any(tensor)
        else:
            raise TypeError("Unsupported tensor type.")

    @classmethod
    def region_center(cls, mask, threshold=4e-3, dtype=None, validity=None):
        """
        计算非零元素边界框的宽高中心点。
        """
        VA = cls.validate(mask) if validity is None else validity
        boxes = cls.nonzero_box(mask, threshold, dtype, validity=VA)

        batch_size = mask.shape[0] if VA.stype == "bhw" else 1
        center_coord = cls._zero_coord(batch_size, VA.otype, mask.device if isinstance(mask, torch.Tensor) else None)

        for b in range(batch_size):
            box = boxes[b]
            
            # 使用辅助函数检查是否所有元素都是0
            if cls._is_all_zeros(box):
                continue

            x_min, y_min, x_max, y_max = box
            center_x = (x_min + x_max) / 2
            center_y = (y_min + y_max) / 2

            if VA.otype == torch.Tensor:
                center_coord[b] = torch.tensor([center_x, center_y], dtype=torch.float32, device=mask.device)
            else:  # 默认为 NumPy 数组
                center_coord[b] = [center_x, center_y]

        return OpsType.convert(center_coord, dtype=dtype)

    @classmethod
    def convex_hull_kps(cls, mask, threshold=4e-3, dtype=None, validity=None):
        """
        获取mask的非零区域的凸包点，并返回为(n,2)形状的float32型张量或数组。

        参数:
            mask (np.ndarray | torch.Tensor): 形状为 (H, W) 或 (B, H, W) 的掩码数组，类型为 float32 或 uint8。
            threshold (float): 阈值，用于确定哪些像素被视为前景，默认值为 1e-5。

        返回:
            list: 内部元素是形状为 (n, 2) 的 np.ndarray, torch.Tensor，表示凸包点的坐标；没有找到凸包的对应批次，则返回 None。
        """
        VA = cls.validate(mask) if validity is None else validity
        if VA.stype not in ("bhw", "hw"):
            raise ValueError(f"Unsupported mask shape type: {VA.stype}.")

        # 确保掩码是批次形式 (B, H, W)，即使对于单个掩码也增加批次维度
        if VA.stype == "hw":
            mask = mask[None, ...]  # Add batch dimension for single mask

        B, H, W = mask.shape[:3]
        # 将掩码转换为 NumPy 数组并过滤非零区域

        mask_binary = cls.binary(mask, threshold, np.ndarray, validity=VA)
        logger.debug(f"mask_binary shape: {mask_binary.shape}, dtype: {mask_binary.dtype}")
        logger.debug(f"mask_binary:\n{mask_binary}")

        hull_points_list = []
        for b in range(B):
            single_mask = mask[b]
            logger.debug(f"Processing mask {b+1}/{B}")
            logger.debug(f"single_mask shape: {single_mask.shape}, dtype: {single_mask.dtype}")

            # 找到所有非零元素的位置
            coords = np.column_stack(np.where(mask_binary[b]))
            logger.debug(f"coords shape: {coords.shape}, dtype: {coords.dtype}")
            logger.debug(f"coords:\n{coords}")

            if len(coords) == 0:
                logger.debug("No valid points found in the mask.")
                hull_points_list.append(None)
                continue

            # 转换坐标为 (x, y) 形式
            coords = coords[:, [1, 0]]  # Swap to (col, row) -> (x, y)
            logger.debug(f"coords after swapping axes shape: {coords.shape}, dtype: {coords.dtype}")
            logger.debug(f"coords after swapping axes:\n{coords}")

            try:
                # 检查是否所有点都在一条直线上
                unique_y = np.unique(coords[:, 1])
                if len(unique_y) <= 1:
                    logger.warning("All points are collinear on the y-axis. Returning bounding box instead.")
                    min_x, max_x = np.min(coords[:, 0]), np.max(coords[:, 0])
                    min_y, max_y = np.min(coords[:, 1]), np.max(coords[:, 1])
                    bbox_points = np.array([[min_x, min_y], [max_x, min_y], [max_x, max_y], [min_x, max_y]], dtype=np.float32)
                    logger.debug(f"Bounding box points:\n{bbox_points}")
                    hull_points_list.append(bbox_points)
                    continue

                # 计算凸包
                hull = spatial.ConvexHull(coords)
                hull_points = coords[hull.vertices]
                hull_points = hull_points.astype(np.float32)
                logger.debug(f"hull_points shape: {hull_points.shape}, dtype: {hull_points.dtype}")
                logger.debug(f"hull_points:\n{hull_points}")

                hull_points_list.append(hull_points)

            except Exception as e:
                logger.error(f"Error computing convex hull for batch {b}: {e}")
                hull_points_list.append(None)

        # 如果原始输入是单个掩码，则返回单个结果而不是列表
        if VA.stype == "hw":
            return hull_points_list[0] if hull_points_list else None

        # 否则，将结果转换为目标类型并返回
        if dtype is None:
            dtype = VA.dtype

        return [OpsType.convert(hp, dtype) if hp is not None else None for hp in hull_points_list]

    @classmethod
    def convex_hull_mask(cls, mask, threshold=4e-3, dtype=None, validity=None, hull_points=None):
        """
        根据给定的掩码创建一个凸包掩码。

        参数:
            mask (np.ndarray, torch.Tensor): 输入掩码。
            threshold (float): 零像素阈值，默认值为 4e-3。
            dtype: 返回结果的数据类型，默认为与输入相同类型。
            validity: 已验证的有效性对象，默认为 None。
            hull_points (list, tuple, np.ndarray, torch.Tensor): 已计算的凸包点，默认为 None。

        返回:
            np.ndarray, torch.Tensor: 形状与 mask 相同的凸包掩码。
        """
        VA = cls.validate(mask) if validity is None else validity
        if VA.stype not in ("bhw", "hw"):
            raise ValueError(f"Unsupported mask shape type: {VA.stype}.")

        # 如果没有输入凸包点，则获取凸包点
        if hull_points is None:
            hull_points = cls.convex_hull_kps(mask, threshold=threshold, dtype=np.ndarray, validity=VA)
            # 如果没有找到凸包点，则返回原始掩码
            if hull_points is None:
                logger.warning(f"{cls.name} convex_hull_mask: No convex hull points found. Returning original mask.")
                return mask
            logger.debug(f"Got Convex hull points length: {len(hull_points)}")
        # 如果输入的凸包点是数组或张量，则转换成内部元素为 np.float32 型数据的列表
        elif isinstance(hull_points, (np.ndarray, torch.Tensor)):
            hull_points = OpsType.convert(hull_points, np.float32)
            if hull_points.ndim == 2:
                hull_points = [hull_points]
            elif hull_points.ndim == 3:
                hull_points = [hull_points[b] for b in range(hull_points.shape[0])]
            logger.debug(f"Fixed Convex hull points length: {len(hull_points)}")
        elif not isinstance(hull_points, (list, tuple)):
            raise TypeError(f"Invalid hull_points type: {type(hull_points)}.")

        logger.debug(f"Convex hull points: {hull_points}")

        # 确保掩码是批次形式 (B, H, W)，即使对于单个掩码也增加批次维度
        if VA.stype == "hw":
            mask = mask[None, ...]

        B, H, W = mask.shape[:3]

        convex_hull_masks = []
        if B != len(hull_points):
            logger.warning(f"Number of hull points ({len(hull_points)}) does not match batch size ({B}).")
        for b in range(min(B, len(hull_points))):
            points = hull_points[b]
            hull_mask = cls.empty((H, W), ndim=2, dtype=np.ndarray)

            if points is not None and len(points) >= 3:  # 至少需要三个点才能形成多边形
                try:
                    # 计算凸包并填充多边形
                    # hull = cv2.convexHull(points.astype(np.int32))
                    hull = points.astype(np.int32)
                    cv2.fillPoly(hull_mask, [hull], 1)
                except Exception as e:
                    logger.error(f"Error creating convex hull mask for batch {b}: {e}")
            else:
                logger.warning(f"No points for batch {b}, skipping convex hull mask creation.")

            convex_hull_masks.append(hull_mask)

        # 恢复原始形状
        convex_hull_mask = np.stack(convex_hull_masks, axis=0) if VA.stype == "bhw" else convex_hull_masks[0]
        logger.debug(f"Output before Convex hull mask shape: {convex_hull_mask.shape}")
        if VA.stype == "hw":
            convex_hull_mask = convex_hull_mask.squeeze(0)

        if dtype is None:
            dtype = VA.dtype
        logger.debug(f"Convex hull mask dtype: {dtype}")

        return OpsType.convert(convex_hull_mask, dtype)


def get_ic_mask(shape, direction="auto", dtype=None):
    """
    根据输入的图像 shape 参数生成一个用于 InContextLora 的新掩码。
    
    参数:
        shape (tuple): 输入图像的形状，结构为 (h, w)。
        direction (str): 指定全1区域的方向，可选值为 "auto", "right", "left", "top", "bottom"。
    
    返回:
        张量: 形状为 (1, h, w*2) 或 (1, h*2, w) 的掩码。
    """
    if len(shape) != 2:
        raise ValueError("Input shape must be a tuple of length 2 (h, w).")
    
    h, w = shape

    # 如果指定的方向是 "auto"，根据图像本身宽高判断在右或者下的较长的一边进行扩展
    if direction == "auto":
        if w <= h:
            direction = "right"
        else:
            direction = "bottom"
    
    # 定义方向到掩码大小和填充位置的映射
    direction_map = {
        "top": ((h * 2, w), slice(None, h)),
        "right": ((h, w * 2), slice(w, None)),
        "bottom": ((h * 2, w), slice(h, None)),
        "left": ((h, w * 2), slice(None, w)),
    }
    
    if direction not in direction_map:
        raise ValueError("Invalid direction. Expected 'right', 'left', 'top', or 'bottom'.")
    
    # 获取掩码大小和填充位置
    mask_shape, fill_slice = direction_map[direction]
    
    # 创建一个全0的掩码
    mask = np.zeros(mask_shape, dtype=np.float32)
    
    # 将指定区域填充为全 1
    if direction in ["top", "bottom"]:
        mask[fill_slice, :] = 1.0
    else:
        mask[:, fill_slice] = 1.0

    if dtype is None:
        dtype = torch.float32
    return OpsType.convert(mask, dtype)


def convert_mass_factor_to_iterations(mask, factor, kernel):
    """
    根据目标面积比例计算达到该比例所需的膨胀或腐蚀迭代次数。

    参数:
    mask (torch.Tensor): 二值图像掩码，形状为 (b, h, w)，其中前景像素值为1，背景像素值为0，数据类型为 float32。
    factor (float): 目标面积比例。大于1表示膨胀，小于1表示腐蚀。
    kernel (numpy.ndarray): 用于膨胀和腐蚀操作的结构元素。

    返回:
    int: 达到目标面积比例所需的膨胀或腐蚀迭代次数。
    """

    # 将 PyTorch 张量转换为 NumPy 数组
    if isinstance(mask, np.ndarray):
        mask_np = mask
    elif isinstance(mask, torch.Tensor):
        mask_np = mask.cpu().numpy().astype(np.uint8)
    else:
        raise TypeError(f"必须是torch张量，或numpy.")

    # 计算原始掩码的面积
    original_area = np.sum(mask_np > 0)

    # 执行一次膨胀和一次腐蚀
    eroded_once = cv2.erode(mask_np, kernel, iterations=1)
    dilated_once = cv2.dilate(mask_np, kernel, iterations=1)

    # 计算膨胀和腐蚀后的面积
    dilated_once_area = np.sum(dilated_once > 0)
    eroded_once_area = np.sum(eroded_once > 0)

    # 计算膨胀和腐蚀的面积变化率
    if original_area != 0:
        expansion_rate = (dilated_once_area - original_area) / original_area
        erosion_rate = (original_area - eroded_once_area) / original_area
    else:
        expansion_rate = 0
        erosion_rate = 0

    # 根据目标比例和面积变化率计算迭代次数
    if factor > 1:  # 膨胀
        if expansion_rate > 0:
            iterations = max(1, int(np.ceil(np.log(factor) / np.log(1 + expansion_rate))))
        else:
            iterations = 1  # 如果膨胀未产生有效变化，则至少执行一次
    else:  # 腐蚀
        if erosion_rate > 0:
            iterations = max(1, int(np.ceil(np.log(1 / factor) / np.log(1 - erosion_rate))))
        else:
            iterations = 1  # 如果腐蚀未产生有效变化，则至少执行一次

    return iterations

def gen_mask_by_mass(mask, n=1):
    """
    根据输入的二值掩码生成一个新的掩码，仅保留面积最大的n个连通区域。

    参数:
    mask (torch.Tensor): 二值图像掩码，形状为 (b, h, w)，其中前景像素值为1，背景像素值为0，数据类型为 float32。
    n (int, optional): 要保留的最大连通区域数量，默认为1。必须是一个介于1和5之间的整数。

    返回:
    torch.Tensor: 新的二值图像掩码，形状为 (b, h, w)，数据类型为 float32，仅包含面积最大的n个连通区域。

    异常:
    ValueError: 如果n不是介于1和5之间的整数。

    功能说明:
    该函数首先对输入的二值图像掩码进行连通区域标记，并计算每个连通区域的面积。
    然后，根据面积大小对连通区域进行排序，并保留面积最大的n个连通区域。
    最后，将结果转换为形状为 (b, h, w) 的 PyTorch 张量并返回。
    """
    from skimage.measure import label, regionprops
    # 确保n为>=1且<=5的整数
    if not isinstance(n, int) or n < 1 or n > 5:
        raise ValueError("n must be an integer between 1 and 5")

    # 将 PyTorch 张量转换为 NumPy 数组
    mask_np = mask.cpu().numpy().astype(np.uint8)

    new_masks = []
    for m in mask_np:
        labeled_mask = label(m, connectivity=1)  # 标记mask中的连通区域
        properties = regionprops(labeled_mask)  # 获取连通区域的属性
        areas = [prop.area for prop in properties]  # 计算每个连通区域的面积
        sorted_indices = np.argsort(areas)[::-1][:n]  # 获取面积最大的n个区域的索引

        # 创建一个新的mask，只包含最大的n个连通区域
        new_mask = np.zeros_like(m)
        for index in sorted_indices:
            new_mask[labeled_mask == (index + 1)] = 1  # 索引从0开始，所以加1

        new_masks.append(new_mask)

    # 转换为PyTorch张量
    new_masks_np = np.stack(new_masks).astype(np.float32)
    new_masks_tensor = torch.from_numpy(new_masks_np).to(mask.device)

    return new_masks_tensor

def mask_from_keypoints(keypoints, shape):
    """
    根据关键点生成掩码。

    参数:
    keypoints (torch.Tensor, numpy.ndarray): 关键点张量，形状为 (n, m, 2)、(n, m, 3) 或 (m, 2)、(m, 3) 的张量，其中 n 是坐标组的数量，m是每组坐标的数量，2 是 x,y 坐标，3 是 x,y,z 坐标。

    返回:
    torch.Tensor, numpy.ndarray: 生成的掩码张量，形状为 (b, h, w)，数据类型为 float32。

    功能说明:
    该函数根据输入的关键点生成掩码。对于每个批次中的关键点，首先将其转换为 numpy 数组，然后计算其凸包，并使用 OpenCV 的 fillConvexPoly 函数填充凸包区域，生成掩码。
    最后，将生成的掩码列表转换为 numpy 数组，再转换为原始输入格式并返回。
    """
    if not isinstance(keypoints, (torch.Tensor, np.ndarray)):
        raise ValueError("不支持的数据类型！data 必须是 torch.Tensor 或 numpy.ndarray 之一。")

    is_torch = isinstance(keypoints, torch.Tensor)
    is_np = isinstance(keypoints, np.ndarray)

    if is_torch:
        keypoints = keypoints.numpy()
    
    if len(keypoints.shape) == 2:  # 单个坐标组
        keypoints = keypoints[None, :, :]  # 扩展为 (1, m, 2) 或 (1, m, 3)

    h, w = shape
    n = keypoints.shape[0]
    mask = np.zeros((n, h, w), dtype=np.float32)  # 预先创建空掩码数组

    for i in range(n):
        kps_i = keypoints[i]

        if kps_i.shape[-1] == 3:  # 如果是3d坐标，去掉z坐标
            kps_i = kps_i[:, :2]

        points = cv2.convexHull(kps_i.astype(np.int32))
        cv2.fillConvexPoly(mask[i], points, color=1)  # 直接在预分配的掩码数组中填充

    if is_torch:
        return torch.from_numpy(mask)
    if is_np:
        return mask

def mask_resize(mask, shape):
    """
    调整掩码的尺寸。

    参数:
    mask (torch.Tensor): 输入的掩码张量，形状为 (b, h, w)，其中 b 是批次大小，h 是高度，w 是宽度。
    shape (tuple): 目标尺寸，格式为 (height, width)。

    返回:
    torch.Tensor: 调整尺寸后的掩码张量，形状为 (b, height, width)。

    功能说明:
    该函数使用 torchvision.transforms.Resize 将输入的掩码张量调整为指定的目标尺寸。
    """
    if isinstance(mask, torch.Tensor):
        resize = TT.Resize(shape)
        mask = resize(mask)
    elif isinstance(mask, np.ndarray):
        mask = cv2.resize(mask, shape)
    else:
        raise ValueError(f"Unsupported mask type: {type(mask)}.")
    return mask

#计算交集面积
def calc_intersection_area(mask1, mask2):
    """
    计算两个掩码的交集面积。

    参数:
    mask1 (torch.Tensor 或 np.ndarray): 第一个掩码张量，形状为 (b, h, w)，其中 b 是批次大小，h 是高度，w 是宽度。
    mask2 (torch.Tensor 或 np.ndarray): 第二个掩码张量，形状为 (b, h, w)，其中 b 是批次大小，h 是高度，w 是宽度。

    返回:
    int: 两个掩码的交集面积。

    功能说明:
    该函数首先将输入的两个掩码张量转换为布尔类型的 numpy 数组，然后计算它们的交集，并返回交集部分的面积。
    """
    if isinstance(mask1, torch.Tensor):
        mask1 = mask1.cpu().numpy().astype(bool)
        mask2 = mask2.cpu().numpy().astype(bool)
    elif isinstance(mask1, np.ndarray):
        mask1 = mask1.astype(bool)
        mask2 = mask2.astype(bool)

    # 计算两个mask的交集
    intersection = mask1 & mask2

    # 计算交集部分的面积
    intersection_area = np.sum(intersection)

    return intersection_area

#获取mask交集
'''
def intersection_mask(mask1,mask2): #mask1:[tensor], mask2:[tensor]
    # 计算两个mask的交集
    intersection_mask = mask1.int() & mask2.int()
    
    return intersection_mask
'''
def get_mask_inter(mask1: torch.Tensor, mask2: torch.Tensor) -> torch.Tensor:
    """
    获取两个掩码的交集掩码。

    参数:
        mask1 (torch.Tensor): 第一个掩码，形状为 (B, H, W)，类型为 float。
        mask2 (torch.Tensor): 第二个掩码，形状为 (B, H, W)，类型为 float。

    返回:
        torch.Tensor: 交集掩码，形状为 (B, H, W)，类型为 float。

    功能说明:
        该函数通过取两个掩码的最小值来计算它们的交集。
    """
    if not isinstance(mask1, torch.Tensor) or mask1.ndim!= 3 or mask1.dtype!= torch.float:
        raise ValueError("mask1 must be a 3D tensor of float type.")
    if not isinstance(mask2, torch.Tensor) or mask2.ndim!= 3 or mask2.dtype!= torch.float:
        raise ValueError("mask2 must be a 3D tensor of float type.")

    # 确保两个张量在同一设备上
    device = mask1.device
    if mask2.device!= device:
        mask2 = mask2.to(device)

    # 检查维度是否一致
    if mask1.shape[0]!= mask2.shape[0]:
        if mask1.shape[0] > 1 and mask2.shape[0] == 1:
            # 尝试匹配维度
            mask1 = get_mask_max_inter(mask1, mask2)
        elif mask1.shape[0] == 1 and mask2.shape[0] > 1:
            mask2 = get_mask_max_inter(mask2, mask1)
        else:
            raise ValueError("Both masks are multi-dimensional but their batch dimensions do not match.")

    return torch.minimum(mask1, mask2)

# 匹配mask(获取交叉面积最大的mask)
'''
def match_mask(masks, mask): #objs:[array],obj:[object]
    matched_mask = None
    max_area = 0
    index = 0
    for i, _mask in enumerate(masks):
        area_size = get_intersection_area(_mask, mask)
        # print("intersection_aera_size",area_size)
        if area_size > max_area:
            matched_mask = _mask
            max_area = area_size
            index = i

    return matched_mask, index
'''
'''
def get_max_intersection_mask(target_masks, reference_mask):
    """
    找出与参照掩码交集最大的目标掩码。

    参数:
    target_masks (torch.Tensor): 目标掩码张量，形状为 (b, h, w)，数据类型为 float32。
    reference_mask (torch.Tensor): 参照掩码张量，形状为 (1, h, w)，数据类型为 float32。

    返回:
    torch.Tensor: 与参照掩码交集最大的目标掩码，形状为 (1, h, w)，数据类型为 float32。
    """

    # 确保输入张量的数据类型正确
    assert target_masks.dtype == torch.float32, "target_masks should be of type float32"
    assert reference_mask.dtype == torch.float32, "reference_mask should be of type float32"

    # 确保参照掩码的形状与目标掩码的后两维一致
    assert target_masks.shape[1:] == reference_mask.shape[1:], "The shape of the last two dimensions of target_masks should match the shape of reference_mask"

    # 计算每个目标掩码与参照掩码的交集
    intersections = torch.sum(torch.min(target_masks, reference_mask), dim=(1, 2))

    # 找到交集最大的索引
    max_intersection_index = torch.argmax(intersections)

    # 返回交集最大的目标掩码，并调整形状为 (1, h, w)
    matched_mask = target_masks[max_intersection_index].unsqueeze(0)

    return matched_mask
'''

from .common_utils import align_properties, align_shapes

def convert_to_bool(mask):
    """
    确保掩码为布尔类型。

    :param mask: 掩码张量
    :return: 转换后的布尔类型掩码
    """
    if isinstance(mask, torch.Tensor):
        return mask.bool()
    elif isinstance(mask, np.ndarray):
        return mask.astype(bool)
    else:
        raise TypeError("Unsupported tensor type.")

def calc_inter_mask(target_mask, reference_mask):
    """
    计算目标掩码与参照掩码的交集面积。

    :param target_mask: 目标掩码张量，形状为 (n, h, w)，数据类型为 float32，同时兼容 uint8、bool。
    :param reference_mask: 参照掩码张量，形状为 (m, h, w) 或 (h, w)，数据类型为 float32，同时兼容 uint8、bool。
    :return: 交集面积张量，形状为 (m,)
    """
    target_mask = convert_to_bool(target_mask)
    target_mask, reference_mask = align_properties(target_mask, reference_mask)

    if reference_mask.ndim == 2:
        reference_mask = reference_mask.unsqueeze(0) if isinstance(target_mask, torch.Tensor) else \
                         reference_mask[np.newaxis, ...]

    if isinstance(target_mask, torch.Tensor):
        inter_area = torch.sum(target_mask & reference_mask, dim=(1, 2))
    elif isinstance(target_mask, np.ndarray):
        inter_area = np.sum(target_mask & reference_mask, axis=(1, 2))
    else:
        raise TypeError("Unsupported tensor type.")
    
    return inter_area

def calc_union_mask(target_mask, reference_mask):
    """
    计算目标掩码与参照掩码的并集面积。

    :param target_mask: 目标掩码张量，形状为 (n, h, w)，数据类型为 float32，同时兼容 uint8、bool。
    :param reference_mask: 参照掩码张量，形状为 (m, h, w) 或 (h, w)，数据类型为 float32，同时兼容 uint8、bool。
    :return: 并集面积张量，形状为 (m,)
    """
    target_mask = convert_to_bool(target_mask)
    target_mask, reference_mask = align_properties(target_mask, reference_mask)

    if reference_mask.ndim == 2:
        reference_mask = reference_mask[None, ...]

    if isinstance(target_mask, torch.Tensor):
        union_area = torch.sum(target_mask | reference_mask, dim=(1, 2))
    elif isinstance(target_mask, np.ndarray):
        union_area = np.sum(target_mask | reference_mask, axis=(1, 2))
    else:
        raise TypeError("Unsupported tensor type.")
    
    return union_area

def calc_suba_mask(target_mask, reference_mask):
    """
    计算并集面积减去目标掩码面积。即 reference_mask 相对于 target_mask 的补集面积。

    :param target_mask: 目标掩码张量，形状为 (n, h, w)，数据类型为 float32，同时兼容 uint8、bool。
    :param reference_mask: 参照掩码张量，形状为 (m, h, w) 或 (h, w)，数据类型为 float32，同时兼容 uint8、bool。
    :return: 并集面积减去目标掩码面积的张量，形状为 (m,)
    """
    union_area = calc_union_mask(target_mask, reference_mask)
    target_area = calc_inter_mask(target_mask, target_mask)
    return union_area - target_area

def calc_subb_mask(target_mask, reference_mask):
    """
    计算并集面积减去参照掩码面积。即 target_mask 相对于 reference_mask 的补集面积。

    :param target_mask: 目标掩码张量，形状为 (n, h, w)，数据类型为 float32，同时兼容 uint8、bool。
    :param reference_mask: 参照掩码张量，形状为 (m, h, w) 或 (h, w)，数据类型为 float32，同时兼容 uint8、bool。
    :return: 并集面积减去参照掩码面积的张量，形状为 (m,)
    """
    union_area = calc_union_mask(target_mask, reference_mask)
    reference_area = calc_inter_mask(reference_mask, reference_mask)
    return union_area - reference_area

def calc_subc_mask(target_mask, reference_mask):
    """
    计算并集面积减去交集面积。即 target_mask 与 reference_mask 的差集面积。

    :param target_mask: 目标掩码张量，形状为 (n, h, w)，数据类型为 float32，同时兼容 uint8、bool。
    :param reference_mask: 参照掩码张量，形状为 (m, h, w) 或 (h, w)，数据类型为 float32，同时兼容 uint8、bool。
    :return: 并集面积减去交集面积的张量，形状为 (m,)
    """
    union_area = calc_union_mask(target_mask, reference_mask)
    inter_area = calc_inter_mask(target_mask, reference_mask)
    return union_area - inter_area

def calc_iou_mask(target_mask, reference_mask):
    """
    计算目标掩码与参照掩码的IoU。

    :param target_mask: 目标掩码张量，形状为 (n, h, w)，数据类型为 float32，同时兼容 uint8、bool。
    :param reference_mask: 参照掩码张量，形状为 (m, h, w) 或 (h, w)，数据类型为 float32，同时兼容 uint8、bool。
    :return: IoU 张量，形状为 (m,)
    """
    inter_area = calc_inter_mask(target_mask, reference_mask)
    union_area = calc_union_mask(target_mask, reference_mask)

    if isinstance(target_mask, torch.Tensor):
        iou = inter_area.float() / union_area.float()
    elif isinstance(target_mask, np.ndarray):
        iou = inter_area.astype(np.float32) / union_area.astype(np.float32)
    else:
        raise TypeError("Unsupported tensor type.")
    
    return iou

def get_mask_max_inter(target_mask, reference_mask):
    """
    找出与参照掩码交集（inter_area）面积最大的目标掩码，并计算该面积。

    :param target_mask: 目标掩码张量，形状为 (n, h, w)，数据类型为 float32，同时兼容 uint8、bool
    :param reference_mask: 参照掩码张量，形状为 (m, h, w) 或 (h, w)，数据类型为 float32，同时兼容 uint8、bool
    :return: 与参照掩码匹配度最高的目标掩码，及其在 target_mask 中的索引号、inter_area Area 值，格式为 (matched_mask, max_inter_index, max_inter_value)
    """
    inter_area = calc_inter_mask(target_mask, reference_mask)

    if isinstance(target_mask, torch.Tensor):
        max_inter_index = torch.argmax(inter_area)
    elif isinstance(target_mask, np.ndarray):
        max_inter_index = np.argmax(inter_area)
    else:
        raise TypeError("Unsupported tensor type.")

    max_inter_value = inter_area[max_inter_index]

    matched_mask = target_mask[max_inter_index].unsqueeze(0) if isinstance(target_mask, torch.Tensor) else \
                   target_mask[max_inter_index][np.newaxis, ...]


    return (matched_mask, max_inter_index, max_inter_value)

def get_mask_min_union(target_mask, reference_mask):
    """
    找出与参照掩码并集（Union）面积最小的目标掩码，并计算该面积。

    :param target_mask: 目标掩码张量，形状为 (b, h, w)，数据类型为 float32，同时兼容 uint8、bool
    :param reference_mask: 参照掩码张量，形状为 (n, h, w) 或 (h, w)，数据类型为 float32，同时兼容 uint8、bool
    :return: 与参照掩码匹配度最高的目标掩码，及其在 target_mask 中的索引号、Union Area 值，格式为 (matched_mask, min_union_index, min_union_value)
    """
    union_area = calc_union_mask(target_mask, reference_mask)

    if isinstance(target_mask, torch.Tensor):
        min_union_index = torch.argmin(union_area)
    elif isinstance(target_mask, np.ndarray):
        min_union_index = np.argmin(union_area)
    else:
        raise TypeError("Unsupported tensor type.")

    min_union_value = union_area[min_union_index]

    matched_mask = target_mask[min_union_index].unsqueeze(0) if isinstance(target_mask, torch.Tensor) else \
                   target_mask[min_union_index][np.newaxis, ...]


    return (matched_mask, min_union_index, min_union_value)

def get_mask_max_iou(target_mask, reference_mask):
    """
    找出与参照掩码匹配度（IoU）最高的目标掩码，并计算该匹配度。

    :param target_mask: 目标掩码张量，形状为 (n, h, w)，数据类型为 float32，同时兼容 uint8、bool。
    :param reference_mask: 参照掩码张量，形状为 (m, h, w) 或 (h, w)，数据类型为 float32，同时兼容 uint8、bool。
    :return: 与参照掩码匹配度最高的目标掩码，及其在 target_mask 中的索引号、IoU 值，格式为 (matched_mask, max_iou_index, max_iou_value)
    """
    iou = calc_iou_mask(target_mask, reference_mask)

    if isinstance(target_mask, torch.Tensor):
        max_iou_index = torch.argmax(iou)
    elif isinstance(target_mask, np.ndarray):
        max_iou_index = np.argmax(iou)
    else:
        raise TypeError("Unsupported tensor type.")

    max_iou_value = iou[max_iou_index]

    matched_mask = target_mask[max_iou_index].unsqueeze(0) if isinstance(target_mask, torch.Tensor) else \
                   target_mask[max_iou_index][np.newaxis, ...]


    return (matched_mask, max_iou_index, max_iou_value)


def calc_inter_box(target_box, reference_box):
    """
    计算目标框与参照框的交集面积。

    :param target_box: 目标框张量，形状为 (n, 4)，内部为 (x1, y1, x2, y2)
    :param reference_box: 参照框张量，形状为 (1, 4)，内部为 (x1, y1, x2, y2)
    :return: 交集面积张量，形状为 (n,)
    """
    # 将参考框的数据格式向目标边界框对齐
    dtype = target_box.dtype
    if reference_box.dtype != dtype:
        target_box, reference_box = align_properties(target_box, reference_box)

    # 根据不同数据类型调用不同库的语法运算
    if isinstance(dtype, torch.dtype):
        inter_x1 = torch.max(target_box[:, 0], reference_box[0, 0])
        inter_y1 = torch.max(target_box[:, 1], reference_box[0, 1])
        inter_x2 = torch.min(target_box[:, 2], reference_box[0, 2])
        inter_y2 = torch.min(target_box[:, 3], reference_box[0, 3])
        inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)
    elif isinstance(dtype, np.dtype):
        inter_x1 = np.maximum(target_box[:, 0], reference_box[0, 0])
        inter_y1 = np.maximum(target_box[:, 1], reference_box[0, 1])
        inter_x2 = np.minimum(target_box[:, 2], reference_box[0, 2])
        inter_y2 = np.minimum(target_box[:, 3], reference_box[0, 3])
        inter_area = np.clip(inter_x2 - inter_x1, 0, None) * np.clip(inter_y2 - inter_y1, 0, None)
    else:
        raise ValueError("Unsupported dtype. Supported data type are 'torch', 'numpy'.")
    
    return inter_area

def calc_union_box(target_box, reference_box, inter_area=None):
    """
    计算与参照框并集面积。

    :param target_box: 目标框张量，形状为 (n, 4)，内部为 (x1, y1, x2, y2)
    :param reference_box: 参照框张量，形状为 (1, 4)，内部为 (x1, y1, x2, y2)
    :param inter_area: 边界框交集面积张量，形状为 (n,)，默认为 None
    :return: 并集面积张量，形状为 (n,)
    """
    if inter_area is None:
        inter_area = calc_inter_box(target_box, reference_box)

    # 将参考框的数据格式向目标边界框对齐
    dtype = target_box.dtype
    if reference_box.dtype != dtype:
        target_box, reference_box = align_properties(target_box, reference_box)
    
    # 不同数据类型计算面积的语法相同
    box1_area = (target_box[:, 2] - target_box[:, 0]) * (target_box[:, 3] - target_box[:, 1])
    box2_area = (reference_box[0, 2] - reference_box[0, 0]) * (reference_box[0, 3] - reference_box[0, 1])
    union_area = box1_area + box2_area - inter_area
    
    return union_area

def calc_iou_box(target_box, reference_box):
    """
    计算目标框与参照框的IoU。

    :param target_box: 目标框张量，形状为 (n, 4)，内部为 (x1, y1, x2, y2)
    :param reference_box: 参照框张量，形状为 (1, 4)，内部为 (x1, y1, x2, y2)
    :return: IoU 张量，形状为 (n,)
    """
    inter_area = calc_inter_box(target_box, reference_box)
    union_area = calc_union_box(target_box, reference_box, inter_area=inter_area)

    # 根据不同数据类型调用不同库的语法运算
    iou = inter_area / union_area
    
    return iou  # (n,) 形状，可用作索引

def get_box_max_inter(target_box, reference_box):
    """
    找出与参照框交集面积最大的目标框。

    :param target_box: 目标框张量，形状为 (n, 4)，内部为 (x1, y1, x2, y2)
    :param reference_box: 参照框张量，形状为 (m, 4)，内部为 (x1, y1, x2, y2)
    :return: 交集面积最大的目标框、其在 target_box 中的索引号、以及交集面积值
             格式为 (matched_box, index, inter_value)
    """
    inter_area = calc_inter_box(target_box, reference_box)
    dtype = target_box.dtype

    # 根据不同数据类型调用不同库的语法运算
    if isinstance(dtype, torch.dtype):
        max_inter_index = torch.argmax(inter_area)
    elif isinstance(dtype, np.dtype):
        max_inter_index = np.argmax(inter_area)
    else:
        raise ValueError("Unsupported dtype. Supported data type are 'torch', 'numpy'.")
    
    matched_box = target_box[max_inter_index]
    max_inter_value = inter_area[max_inter_index]

    return (matched_box, max_inter_index, max_inter_value)

def get_box_min_union(target_box, reference_box):
    """
    找出与参照框并集面积最小的目标框。

    :param target_box: 目标框张量，形状为 (n, 4)，内部为 (x1, y1, x2, y2)
    :param reference_box: 参照框张量，形状为 (1, 4)，内部为 (x1, y1, x2, y2)
    :return: 并集面积最小的目标框、其在 target_box 中的索引号、以及并集面积值
             格式为 (matched_box, index, union_value)
    """

    union_areas = calc_union_box(target_box, reference_box)
    dtype = target_box.dtype

    # 根据不同数据类型调用不同库的语法运算
    if isinstance(dtype, torch.dtype):
        min_union_index = torch.argmin(union_areas)
    elif isinstance(dtype, np.dtype):
        min_union_index = np.argmin(union_areas)
    else:
        raise ValueError("Unsupported dtype. Supported data type are 'torch', 'numpy'.")
    
    matched_box = target_box[min_union_index]
    min_union_value = union_areas[min_union_index]

    return (matched_box, min_union_index, min_union_value)

def get_box_max_iou(target_box, reference_box):
    """
    找出与参照框匹配度（IoU）最高的目标框。

    :param target_box: 目标框张量，形状为 (n, 4)，内部为 (x1, y1, x2, y2)
    :param reference_box: 参照框张量，形状为 (m, 4)，内部为 (x1, y1, x2, y2)
    :return: 匹配度最高的目标框、其在 target_box 中的索引号、以及 IoU 值
             格式为 (matched_box, index, iou_value)
    """
    ious = calc_iou_box(target_box, reference_box)
    dtype = target_box.dtype

    # 根据不同数据类型调用不同库的语法运算
    if isinstance(dtype, torch.dtype):
        max_iou_index = torch.argmax(ious)
    elif isinstance(dtype, np.dtype):
        max_iou_index = np.argmax(ious)
    else:
        raise ValueError("Unsupported dtype. Supported data type are 'torch', 'numpy'.")
    
    matched_box = target_box[max_iou_index]
    max_iou_value = ious[max_iou_index]
    print(f"get_box_max_iou: matched_box.shape: {matched_box.shape}, max_iou_index: {max_iou_index}, max_iou_value: {max_iou_value}")

    return (matched_box, max_iou_index, max_iou_value)

'''
def match_mask_list(match_masks, target_masks, device=None):
    """
    找到列表中与目标掩码最匹配的掩码。可选地将所有张量移动到指定设备。
    
    参数:
        match_masks (List[torch.Tensor]): 一组掩码，形状为 BxHxW。
        target_masks (List[torch.Tensor]): 一组目标掩码，形状为 1xHxW。
        device (torch.device, 可选): 将张量移动到的设备，默认为 CPU。
    
    返回:
        Tuple[List[torch.Tensor], List[Optional[int]]]: 匹配的掩码及其原始索引。
    """
    if not match_masks or not target_masks:
        return [], []

    device = device or torch.device('cpu')
    match_masks = [mask.to(device) if mask is not None else None for mask in match_masks]
    target_masks = [target_mask.to(device) for target_mask in target_masks]

    matched_masks = []
    original_indices = []
    
    # 确保两个列表长度相同
    assert len(match_masks) == len(target_masks), "两个列表必须长度相同。"

    for i, (match_mask, target_mask) in enumerate(zip(match_masks, target_masks)):
        print(f"正在处理第 {i + 1}/{len(match_masks)} 个掩码")
        
        if match_mask is None or torch.all(match_mask == 0):
            print(f"  - 未找到有效的 match_mask 对于 target_mask {i}")
            matched_masks.append(torch.zeros_like(target_mask, device=device))
            original_indices.append(None)
            continue
        
        # 如果目标掩码是全零，查询非零面积最大的 batch
        if torch.all(target_mask == 0):
            print(f"  - 目标掩码全是零，查询非零面积最大的 batch")
            matched_mask, original_index = max_nonzero_batch(match_mask)
            matched_masks.append(matched_mask)
            original_indices.append(original_index)
            continue

        print(f"  - 目标掩码扩展前的形状: {target_mask.shape}")
        print(f"  - 匹配掩码形状: {match_mask.shape}")

        # 扩展目标掩码以匹配 match_mask 的批次大小
        target_mask_expanded = target_mask.expand_as(match_mask)
        print(f"  - 扩展后的目标掩码形状: {target_mask_expanded.shape}")

        # 计算 match_mask 中每个批次与目标掩码的重叠区域
        overlaps = (match_mask * target_mask_expanded).sum(dim=(1, 2))
        print(f"  - 重叠区域: {overlaps}")

        # 找到最大重叠区域的索引
        max_overlap_index = torch.argmax(overlaps).item()
        max_overlap = overlaps[max_overlap_index].item()
        print(f"  - 最大重叠索引: {max_overlap_index}, 最大重叠值: {max_overlap}")

        # 设定最小重叠阈值
        min_overlap_threshold = 0.5  # 例如，设定最小重叠阈值为 50%

        if max_overlap > min_overlap_threshold:
            # 提取最佳匹配的掩码并重塑为 1xHxW
            matched_mask = match_mask[max_overlap_index].unsqueeze(0)
            matched_masks.append(matched_mask)
            original_indices.append(max_overlap_index)
            print(f"  - 匹配掩码形状: {matched_mask.shape}, 索引: {max_overlap_index}")
        else:
            # 如果没有找到匹配，添加一个零掩码，形状与目标掩码相同
            matched_masks.append(torch.zeros((1, *target_mask.shape), device=device))
            original_indices.append(None)
            print(f"  - 未找到匹配，添加零掩码形状: {matched_masks[i].shape}, 索引: {None}")
    
    return matched_masks

# 组合
'''

'''
def merge_masks(masks):
    merged_mask = None

    for mask in masks:
        mask = mask.bool()
        if merged_mask is None:
            merged_mask = mask
        else:
            merged_mask = merged_mask | mask

    return merged_mask

def merge_masks(masks, device=None):
    """
    Merge multiple masks into a single mask.
    
    Args:
        masks (List[torch.Tensor]): A list of masks, each of shape (B, H, W).
        device (torch.device, optional): The device to which tensors should be moved.
    
    Returns:
        torch.Tensor: Merged mask of shape (B, H, W).
    """
    if len(masks) == 0:
        return masks

    # 确定输出设备
    device = device or torch.device('cpu')
    
    # 将所有掩码移动到指定设备
    masks = [mask.to(device) if mask is not None else None for mask in masks]
    
    # 如果 masks 列表为空，则初始化 merged_mask 为零张量
    if len(masks) == 0:
        raise ValueError("The masks list is empty. Cannot merge empty list of masks.")
    merged_mask = torch.zeros_like(masks[0], dtype=torch.float32)
    
    # 合并掩码
    for mask in masks:
        merged_mask = torch.maximum(merged_mask, mask)
    
    return merged_mask
'''

def merge_masks(mask1, mask2):
    """
    将两组掩码合并为一组掩码。
    
    参数:
        mask1: 第一个掩码张量，可以是 numpy.ndarray、torch.Tensor 或 PIL.Image.Image。
        mask2: 第二个掩码张量，可以是 numpy.ndarray、torch.Tensor 或 PIL.Image.Image。
    
    返回:
        同类型张量: 合并后的掩码。
    """

    # 对齐张量的属性
    mask1, mask2 = align_properties(mask1, mask2)

    # 对齐张量的形状
    mask1, mask2 = align_shapes(mask1, mask2)

    # 确认两个掩码的 batch 维度是否匹配
    if mask1.shape[0] != mask2.shape[0]:
        print(f"Warning: Batch dimensions of the masks do not match. Returning original masks.")
        return mask1, mask2

    # 确认掩码的形状是否相同
    if mask1.shape != mask2.shape:
        print(f"Warning: Shapes of the masks do not match. Returning original masks.")
        return mask1, mask2

    # 确定输出设备
    device = mask1.device

    # 根据掩码的数据类型选择合适的合并方法
    if mask1.dtype == torch.bool:
        # 合并布尔掩码
        merged_mask = torch.logical_or(mask1, mask2)
    else:
        # 合并浮点掩码
        merged_mask = torch.max(mask1, mask2)

    # 输出合并后的掩码信息
    print(f"Merged mask shape: {merged_mask.shape}, device: {merged_mask.device}")

    return merged_mask

# 获取 mask 的 bbox 方法 box_from_mask 移入 common_utils.py
'''
def get_mask_bbox(mask):
    """
    获取每个batch的mask的非零元素的bbox
    
    参数:
    mask (torch.Tensor): 形状为 (batch_size, height, width) 的tensor张量
    
    返回:
    torch.Tensor: 形状为 (batch_size, 4) 的张量，每个元素表示一个bbox，格式为 [min_row, min_col, max_row, max_col]
    """
    b, h, w = mask.shape
    d = mask.device  # 获取 mask 所在的设备

    # 找到非零元素的索引
    nonzero_indices = mask.nonzero(as_tuple=True)
    
    # 如果没有非零元素，返回全零的bbox
    if len(nonzero_indices[0]) == 0:
        return torch.zeros((b, 4), dtype=torch.long, device=d)
    
    # 使用向量化操作来计算最小和最大索引
    batch_i, row_i, col_i = nonzero_indices
    
    # 使用scatter_reduce_来计算最小和最大值
    min_row = torch.zeros(b, dtype=torch.long, device=d).scatter_reduce_(0, batch_i, row_i, reduce='amin', include_self=False)
    max_row = torch.zeros(b, dtype=torch.long, device=d).scatter_reduce_(0, batch_i, row_i, reduce='amax', include_self=False)
    min_col = torch.zeros(b, dtype=torch.long, device=d).scatter_reduce_(0, batch_i, col_i, reduce='amin', include_self=False)
    max_col = torch.zeros(b, dtype=torch.long, device=d).scatter_reduce_(0, batch_i, col_i, reduce='amax', include_self=False)
    
    # 组合成bbox的形式
    bbox_tensor = torch.stack((min_row, min_col, max_row, max_col), dim=1)
    
    return bbox_tensor
'''

# 给boxes加上padding
def apply_padding_box(box, padding, limit):
    """
    给box加上padding，并确保不超出limit
    
    参数:
    box (torch.Tensor): 形状为 (b, 4) 的张量，格式为 [min_row, min_col, max_row, max_col]
    padding (float): 相对于bbox最小边长的padding比例
    limit (tuple): 限制bbox的最大范围，格式为 (max_row, max_col)
    
    返回:
    torch.Tensor: 加上padding后的bbox，格式为 [min_row, min_col, max_row, max_col]
    """
    if not isinstance(boxes, torch.Tensor):
        raise ValueError("boxes must be a torch.Tensor")
    
    if boxes.shape[1] != 4:
        raise ValueError("Each bbox must have 4 elements: [min_row, min_col, max_row, max_col]")
    
    batch_size, _ = boxes.shape
    
    # 将 boxes 转换为 float 类型以进行减法和加法操作
    boxes_float = boxes.float()
    
    min_side = torch.min(boxes_float[:, 2] - boxes_float[:, 0], boxes_float[:, 3] - boxes_float[:, 1])
    padding_value = padding * min_side
    # 应用 padding
    boxes_float[:, :2] -= padding_value.unsqueeze(1)
    boxes_float[:, 2:] += padding_value.unsqueeze(1)
    
    # 确保不超出限定范围
    max_row, max_col = limit
    max_values = torch.tensor([max_row, max_col, max_row, max_col], device=boxes.device, dtype=torch.float32)
    min_values = torch.tensor([0, 0, 0, 0], device=boxes.device, dtype=torch.float32)
    boxes_float = torch.clamp(boxes_float, min_values, max_values)
    
    # 将结果转换回整数类型
    boxes = boxes_float.to(torch.int32)
    
    return boxes


# 对mask进行膨胀处理
def dilate_mask(mask, kernel_size=3):
    mask = mask.cpu().numpy().astype(np.float32)

    if mask.ndim == 3:
        mask = mask.squeeze()
    
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    dilated_mask = cv2.dilate(mask, kernel, iterations=1)
    dilated_mask = torch.from_numpy(dilated_mask).unsqueeze(0)

    return dilated_mask

import torch.nn.functional as F
def predict_unscale_mask(image_bchw, mask):
    """
    将输入的 mask 放大到与输入图像相同的大小，并对边缘进行平滑处理。

    参数:
        image_bchw (torch.Tensor): 输入图像张量，形状为 (B, C, H, W)。
        mask (torch.Tensor): 输入 mask 张量，形状为 (B, H_mask, W_mask)，其中 H_mask 和 W_mask 可以小于 H 和 W。

    返回:
        torch.Tensor: 放大并平滑处理后的 mask 张量，形状为 (B, H, W)，数据类型为 float32。
    """
    print(f"predict_unscale_mask Input image_bchw Shape: {image_bchw.shape}, mask Shape: {mask.shape}")
    
    # 确保张量位于正确的设备上
    device = image_bchw.device
    
    # 1. 把 mask 按 ratio 还原成和 image_bchw 相同大小
    b, c, h, w = image_bchw.shape
    long_side = max(h, w)
    
    # 放大 mask 到和原始图像的长边相同
    resized_mask = torch.nn.functional.interpolate(mask.unsqueeze(1), size=(long_side, long_side), mode='nearest').squeeze(1)
    
    # 2. 把放大后的 mask 边缘进行平滑处理
    # 使用平均池化进行轻微平滑
    pool_size = 5  # 池化窗口大小
    smoothed_mask = F.avg_pool2d(resized_mask.unsqueeze(1), kernel_size=pool_size, stride=1, padding=pool_size//2).squeeze(1)
    
    # 3. 根据原始图像的尺寸裁剪 mask
    # 如果原始图像的高度较小，裁剪 mask 的顶部和底部
    if h < w:
        top = (long_side - h) // 2
        bottom = long_side - h - top
        unscaled_mask = smoothed_mask[:, top:top+h, :]
    # 如果原始图像的宽度较小，裁剪 mask 的左侧和右侧
    else:
        left = (long_side - w) // 2
        right = long_side - w - left
        unscaled_mask = smoothed_mask[:, :, left:left+w]
    
    # 4. 输出形状为 bhw 形状的 float32 型 mask
    return unscaled_mask
'''
def predict_unscale_mask(image, mask):
    print(f"predict_unscale_mask Input image Shape: {image.shape}, mask Shape: {mask.shape}")
    
    # 确保张量位于正确的设备上
    device = image.device
    
    # 1. 把 mask 按 ratio 还原成和 image 相同大小
    b, c, h, w = image.shape
    mask = mask.unsqueeze(1)  # 为bhw形状的mask增加一个通道维度
    resized_mask = torch.nn.functional.interpolate(mask, size=(h, w), mode='nearest')
    
    # 2. 把放大后的 mask 边缘进行平滑处理
    # 使用 PyTorch 的卷积操作进行平滑处理，避免在 CPU 和 GPU 之间传输数据
    kernel_size = 3  # 卷积核大小
    sigma = 1  # 高斯核的标准差
    radius = int(kernel_size / 2)
    kernel = gaussian_kernel(kernel_size, sigma)  # 创建高斯核
    kernel = torch.from_numpy(kernel).to(device).float()  # 将 numpy 数组转换为 PyTorch 张量，并移动到相应设备上，同时转换为 float 类型
    smoothed_mask = smooth_mask(resized_mask, kernel, radius)
    
    # 3. 输出形状为 bhw 形状的 float32 型 mask
    return smoothed_mask.squeeze(1)
'''
def gaussian_kernel(size, sigma):
    """创建一个高斯滤波器"""
    x, y = np.mgrid[-size//2 + 1:size//2 + 1, -size//2 + 1:size//2 + 1]
    g = np.exp(-((x**2 + y**2) / (2.0 * sigma**2)))
    return g / g.sum()

def smooth_mask(mask, kernel, radius):
    """使用高斯核对掩码进行平滑处理"""
    padding = (radius, radius, radius, radius)  # 四个方向的填充
    padded_mask = torch.nn.functional.pad(mask, padding, mode='reflect')
    smoothed_mask = torch.nn.functional.conv2d(padded_mask, kernel.unsqueeze(0).unsqueeze(0))
    return smoothed_mask

def calc_mask_gravity(mask, threshold=1e-5):
    """
    计算掩模的重心。
    
    参数:
        mask (torch.Tensor): 形状为 (B, H, W) 的掩码张量，类型为 float。
        threshold (float): 阈值，小于该值的掩码值将被视为0。
    
    返回:
        torch.Tensor: 形状为 (B, 2) 的重心坐标张量，每行包含 x 和 y 坐标。
    """
    # 添加调试信息
    print(f"Input mask shape: {mask.shape}")
    print(f"Input mask min value: {mask.min()}, max value: {mask.max()}")

    batch_size, height, width = mask.shape
    # 创建一个形状为 (B, 2) 的全零张量，用于存储重心坐标，数据类型为 float32
    center_coord = torch.zeros(batch_size, 2, dtype=torch.float32)

    for b in range(batch_size):
        # 对掩码进行阈值处理，将小于阈值的值视为0
        thresholded_mask = mask[b].clone()
        thresholded_mask[thresholded_mask < threshold] = 0

        # 获取当前批次掩码中非零元素的索引和值
        nonzero_indices = torch.nonzero(thresholded_mask, as_tuple=True)
        nonzero_values = thresholded_mask[nonzero_indices]

        if nonzero_values.numel() > 0:
            # 计算非零元素的加权和
            weighted_x = (nonzero_indices[1].float() * nonzero_values).sum()
            weighted_y = (nonzero_indices[0].float() * nonzero_values).sum()

            # 计算总权重
            total_weight = nonzero_values.sum()

            # 计算重心坐标
            center_coord[b, 0] = weighted_x / total_weight
            center_coord[b, 1] = weighted_y / total_weight

            # 添加调试信息
            print(f"Batch {b} non-zero indices: {nonzero_indices}")
            print(f"Batch {b} non-zero values: {nonzero_values}")
            print(f"Batch {b} weighted sum: ({weighted_x}, {weighted_y})")
            print(f"Batch {b} total weight: {total_weight}")
            print(f"Batch {b} center: {center_coord[b]}")
        else:
            # 如果当前批次掩码全为零，则将重心设置为掩码的中心位置
            center_coord[b, 0] = width / 2
            center_coord[b, 1] = height / 2
            # 添加调试信息
            print(f"Batch {b} mask is empty, setting center to ({width/2}, {height/2})")

    # 添加调试信息
    print(f"Final center tensor shape: {center_coord.shape}")
    return center_coord

def box_with_sym_gravity(target_mask, reference_mask):
    """
    根据目标掩码和参考掩码的重心对齐，生成边界框的坐标。

    参数:
        target_mask (torch.Tensor): 形状为 (B, H, W) 的目标掩码张量，数据类型为 float32。
        reference_mask (torch.Tensor): 形状为 (B, H, W) 的参考掩码张量，数据类型为 float32。

    返回:
        boxes (torch.Tensor): 形状为 (B, 4) 的边界框张量，每行包含 x1, y1, x2, y2 坐标。
    """
    # 1. 计算目标掩码和参考掩码的重心
    tgt_g = calc_mask_gravity(target_mask)
    ref_g = calc_mask_gravity(reference_mask)

    # 2. 找到参考掩码重心的对称点
    sym_g = torch.zeros_like(ref_g)
    sym_g[:, 0] = reference_mask.shape[2] - ref_g[:, 0]  # 对称的x坐标
    sym_g[:, 1] = reference_mask.shape[1] - ref_g[:, 1]  # 对称的y坐标

    # 3. 对齐目标掩码的重心到对称点，并计算边界框的坐标
    offset = sym_g - tgt_g
    x1 = (tgt_g[:, 0] + offset[:, 0]).unsqueeze(1)
    y1 = (tgt_g[:, 1] + offset[:, 1]).unsqueeze(1)
    x2 = x1 + target_mask.shape[2]
    y2 = y1 + target_mask.shape[1]

    # 4. 将坐标转换为边界框
    point1 = torch.cat((x1, y1), dim=1)
    point2 = torch.cat((x2, y2), dim=1)
    box = get_box_xyxy(point1, point2)
    return box

def mask_from_keypoints(image, keypoints):

    mask = np.zeros(image.shape[:2], dtype=np.float64)
    coords = cv2.convexHull(keypoints)
    cv2.fillConvexPoly(mask, coords, color=1)

    return mask


def mask_from_rgba_image(rgba_image):
    # 确保 rgba_image 的形状是 bhwc，其中 c=4
    assert rgba_image.shape[-1] == 4, "rgba_image must have 4 channels (RGBA)"
    
    # 提取 alpha 通道作为 mask
    mask = rgba_image[:, :, :, 3].squeeze(-1)
    
    return mask

def mask_from_rgb_image(rgb_image, threshold=3e-5):
    # 确保 rgb_image 的形状是 bhwc，其中 c=3
    assert rgb_image.shape[-1] == 3, "rgb_image must have 3 channels (RGB)"
    
    # 计算 RGB 三个通道的数据之和
    sum_channels = rgb_image.sum(dim=-1)
    
    # 设定阈值，将和低于阈值的元素设为0，其余设为1
    mask = (sum_channels > threshold).float()
    
    return mask


# based on https://github.com/ltdrdata/ComfyUI-Impact-Pack, \modules\impact\utils.py
def feather_mask(mask, thickness):
    mask = mask.permute(0, 3, 1, 2)

    # Gaussian kernel for blurring
    kernel_size = 2 * int(thickness) + 1
    sigma = thickness / 3  # Adjust the sigma value as needed
    blur_kernel = _gaussian_kernel(kernel_size, sigma).to(mask.device, mask.dtype)

    # Apply blur to the mask
    blurred_mask = F.conv2d(mask, blur_kernel.unsqueeze(0).unsqueeze(0), padding=thickness)

    blurred_mask = blurred_mask.permute(0, 2, 3, 1)

    return blurred_mask

def _gaussian_kernel(kernel_size, sigma):
    # Generate a 1D Gaussian kernel
    kernel = torch.exp(-(torch.arange(kernel_size) - kernel_size // 2)**2 / (2 * sigma**2))
    return kernel / kernel.sum()

# def tensor_gaussian_blur_mask(mask, kernel_size, sigma=10.0):
def gaussian_blur_mask(mask, kernel_size, sigma=10.0):
    """Return NHWC torch.Tenser from ndim == 2 or 4 `np.ndarray` or `torch.Tensor`"""
    # if isinstance(mask, np.ndarray):
    #     mask = torch.from_numpy(mask)

    # if mask.ndim == 2:
    #     mask = mask[None, ..., None]
    # elif mask.ndim == 3:
    #     mask = mask[..., None]

    # _tensor_check_mask(mask)

    if kernel_size <= 0:
        return mask

    f_mask = FormatMask.to_torch(mask, "bhwc", dtype=torch.float32)

    shortest = min(f_mask.shape[1], f_mask.shape[2])
    # kernel_size = kernel_size*2+1
    if shortest <= kernel_size:
        kernel_size = int(shortest/2)
        if kernel_size % 2 == 0:
            kernel_size += 1
        if kernel_size < 3:
            return f_mask  # skip feathering

    prev_device = mask.device

    # apply gaussian blur
    f_mask = f_mask[:, None, ..., 0]  # (n,1,h,w)
    blurred_mask = torchvision.transforms.GaussianBlur(kernel_size=kernel_size, sigma=sigma)(f_mask)
    blurred_mask = blurred_mask[:, 0, ..., None]  # (n,h,w,1)

    blurred_mask.to(prev_device)

    return blurred_mask

from ..vision_algorithm.cnn import kernel_size_from_nonzero, kernel_size_from_shape
def adaptive_gaussian_blur(mask, kernel_size, max_sigma=10.0, num_segments=10):
    """
    根据mask的透明度（灰度值）进行自适应高斯模糊处理
    :param mask: 输入的mask，可以是numpy数组或torch张量
    :param kernel_size: 高斯模糊的核大小
    :param max_sigma: 最大模糊程度
    :param num_segments: 分段数量
    :return: 模糊后的mask
    """
    if kernel_size <= 0:
        return mask

    # 计算实际的kernel size
    if isinstance(kernel_size, tuple):
        kernel_size = kernel_size_from_nonzero(mask)
    else:
        kernel_size = kernel_size_from_shape(mask.shape[1:3])

    if kernel_size < 3:
        return mask

    f_mask = FormatMask.to_torch(mask, "bhwc", dtype=torch.float32)

    # 将mask归一化到[0, 1]
    f_mask = (f_mask - f_mask.min()) / (f_mask.max() - f_mask.min())

    # 计算基于mask透明度的sigma权重
    sigma_weights = (1 - f_mask) * max_sigma

    device = comfy.model_management.get_torch_device()
    f_mask = f_mask.to(device)
    sigma_weights = sigma_weights.to(device)

    # 提取关键点
    key_points = keypoints_from_edge(f_mask.squeeze(), num_segments=num_segments)

    # 初始化输出mask
    blurred_mask = torch.zeros_like(f_mask).to(device)

    # 应用高斯模糊
    for y, x in key_points:
        sigma = sigma_weights[0, y, x, 0].item()
        if sigma > 0:
            # 为每个关键点附近的区域应用高斯模糊
            patch = f_mask[0, y-1:y+2, x-1:x+2, 0]  # 提取3x3的邻域
            blurred_patch = TT.GaussianBlur(kernel_size=kernel_size, sigma=sigma)(patch[None, None, ...])  # 应用高斯模糊
            blurred_mask[0, y-1:y+2, x-1:x+2, 0] = blurred_patch[0, 0, 0, ...]

    blurred_mask = blurred_mask.to(mask.device)

    return blurred_mask


def adjust_mask_fade(mask, min_value=0.2, max_value=0.5):
    # 找到非零元素的最小值
    nonzero_values = mask[mask > 0]
    min_non_zero_value = torch.min(nonzero_values)
    
    # 计算调整因子
    adjustment_factor = min_value / min_non_zero_value
    
    # 调整灰度值
    adjusted_mask = torch.where(
        mask == 0,  # 条件：mask 为 0
        mask,  # 如果条件为真，保持不变
        torch.where(
            mask >= max_value,  # 条件：mask 大于等于 max_value
            mask,  # 如果条件为真，保持不变
            torch.where(
                mask < min_value,  # 条件：mask 小于 min_value
                mask * adjustment_factor,  # 如果条件为真，按调整因子调整
                (mask - min_value) / (max_value - min_value) * (max_value - min_value) + min_value  # 如果条件为真，按新的过度规律调整
            )
        )
    )
    
    return adjusted_mask


def mask_align_paste(target_mask, paste_mask, edges, scale=1):
    """
    根据给定的edges信息，将paste_mask贴入到target_mask中。
    
    参数:
    target_mask -- 目标mask，hw形状，float32型numpy数组
    paste_mask -- 要贴入的mask，hw形状，float32型numpy数组
    edges -- 边缘信息，(4,6)形状，float32型numpy数组
    scale -- 缩放比例，默认为1，范围是0到2
    
    返回:
    updated_target_mask -- 更新后的target_mask
    """

    # 检查scale参数是否有效
    if not (0 <= scale <= 2):
        raise ValueError("Scale must be between 0 and 2")

    # 计算最大允许尺寸
    max_height = target_mask.shape[0] * scale
    max_width = target_mask.shape[1] * scale

    # 如果paste_mask超出限制，则需要调整大小
    if paste_mask.shape[0] > max_height or paste_mask.shape[1] > max_width:
        new_height = min(int(max_height), paste_mask.shape[0])
        new_width = min(int(max_width), paste_mask.shape[1])
        paste_mask = OpsResize.fill_center(paste_mask, new_width, new_height)

    # 提取edges中的边长信息
    edge_lengths = edges[:, 5]

    # 确定贴合侧
    # 这里我们假设贴合度最高是指长度最接近target_mask对应边长
    target_h, target_w = target_mask.shape
    target_edges_length = np.array([target_h, target_w, target_h, target_w], dtype=np.float32)

    # 计算贴合度（使用绝对差值的负数，以模拟“越小越好”的逻辑）
    fit_scores = -(np.abs(edge_lengths - target_edges_length))

    # 找到贴合度最高的两个方向
    sorted_indices = np.argsort(fit_scores)[-2:]
    top_fit_index, side_fit_index = sorted_indices

    # 确保贴合侧没有非零元素溢出target_mask
    paste_h, paste_w = paste_mask.shape
    top_offset = 0 if top_fit_index in [0, 2] else (target_w - paste_w) // 2
    side_offset = 0 if side_fit_index in [1, 3] else (target_h - paste_h) // 2

    # 创建一个新的target_mask副本进行修改
    updated_target_mask = target_mask.copy()

    # 将paste_mask贴入到updated_target_mask中
    if top_fit_index in [0, 2]:  # 上下贴合
        if top_fit_index == 0:  # 上边贴合
            updated_target_mask[:paste_h, top_offset:top_offset+paste_w] += paste_mask
        else:  # 下边贴合
            offset = target_h - paste_h
            updated_target_mask[offset:, top_offset:top_offset+paste_w] += paste_mask
    else:  # 左右贴合
        if side_fit_index == 1:  # 右边贴合
            offset = target_w - paste_w
            updated_target_mask[side_offset:side_offset+paste_h, offset:] += paste_mask
        else:  # 左边贴合
            updated_target_mask[side_offset:side_offset+paste_h, :paste_w] += paste_mask

    return updated_target_mask