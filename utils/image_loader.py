# utils/image_loader.py
"""
format:
✅ comfy：兼容 ComfyUI 原生生态 → (B, H, W, C) torch.float32 [0~1]
✅ torch：面向 PyTorch 模型 → (B, C, H, W) torch.float32 [0~1]
✅ cv2：面向 OpenCV / ONNX / TensorRT 等 → 保持原始 (H, W, C) np.uint8 [0~255]，单图不加 batch，多帧仍为 list
→ 这样可避免冗余 .permute() / .unsqueeze(0) / astype()，极大提升推理效率
"""

import os
import json
from urllib.request import urlopen
from io import BytesIO
import hashlib
import time
from collections import OrderedDict
import math
from typing import List, Tuple, Optional, Dict, Any, Union
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, ImageSequence
import node_helpers
import folder_paths

from .profiler import profile_call
from .logger import logger

# 1. OpsResize 预加载
from .common_utils import OpsResize  # ← 本地副本，OP-1 收编自 custom_nodes.opvision

# 预构建方法映射（启动时一次构建）
_RESIZE_METHOD_MAP = {name: getattr(OpsResize, name) for name in OpsResize.METHODS}
_RESAMPLER_LIST = list(OpsResize.RESAMPLER_MAP.keys())

# 无配置，无检测
# 模块顶部：轻量级文件稳定检查（无平台依赖，无路径检测）
_FILE_STABLE_CHECK_ENABLED = os.getenv("FILE_STABLE_CHECK", "true").lower() == "true"
_FILE_STABLE_WAIT_SEC = float(os.getenv("FILE_STABLE_WAIT_SEC", "0.1"))  # 默认100ms

# 2. 进程上下文
_GPU_ID = os.getenv("CUDA_VISIBLE_DEVICES", "0")
_PROCESS_TAG = f"[GPU-{_GPU_ID}]"

# 3. 统一日志
def _log(msg: str, level="info", **kwargs):
    extra = {"gpu_id": _GPU_ID, "process_tag": _PROCESS_TAG}
    extra.update(kwargs)
    getattr(logger, level)(f"{_PROCESS_TAG} {msg}", extra=extra)

# region 🧩 Constants & Utilities
# ==============================

@profile_call
def _get_pil_extensions():
    try:
        supported_formats = []
        for fmt in Image.registered_extensions():
            ext = fmt.lower()
            if ext.startswith('.'):
                supported_formats.append(ext)
        return tuple(sorted(set(supported_formats)))
    except:
        return ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp', '.gif', '.ico')

EXTENSIONS = _get_pil_extensions()

@profile_call
def get_available_memory_mb():
    try:
        import psutil
        available = psutil.virtual_memory().available
        return available / (1024 * 1024)
    except ImportError:
        import sys
        return 8192.0 if sys.platform == "win32" else 16384.0

# endregion

# region 🗺️ Path Resolution
# ==============================

@profile_call
def resolve_comfyui_path(path: str) -> str:
    if not path:
        raise ValueError("Empty path")
    if path.lower().startswith(('http://', 'https://')):
        return path
    if os.path.isabs(path):
        return path
    return folder_paths.get_annotated_filepath(path)

@profile_call
def resolve_input_to_paths(input_source: str):
    s = input_source.strip()
    if not s:
        return []

    if s.startswith('[') and s.endswith(']'):
        try:
            paths = json.loads(s)
            if isinstance(paths, list) and all(isinstance(p, str) for p in paths):
                return [resolve_comfyui_path(p.strip()) for p in paths if p.strip()]
        except (json.JSONDecodeError, ValueError):
            pass

    try:
        resolved = resolve_comfyui_path(s)
        if os.path.isdir(resolved):
            return get_all_image_files(resolved)
        else:
            return [resolved]
    except:
        return [resolve_comfyui_path(s)]

# endregion

# region 📁 File System Operations
# ==============================

@profile_call
def get_all_image_files(root_dir: str) -> list:
    root = os.path.abspath(root_dir)
    if not os.path.isdir(root):
        return []
    all_files = []
    for dirpath, _, filenames in os.walk(root):
        files_in_dir = [os.path.join(dirpath, f) for f in filenames 
                       if f.lower().endswith(EXTENSIONS)]
        files_in_dir.sort()
        all_files.extend(files_in_dir)
    all_files.sort()
    return all_files

@profile_call
def group_images_by_subdir(image_files: list) -> list:
    groups = {}
    for f in image_files:
        parent_dir = os.path.dirname(os.path.abspath(f))
        groups.setdefault(parent_dir, []).append(f)
    result = []
    for subdir in sorted(groups.keys()):
        result.append(groups[subdir])
    return result

# endregion

# region 🖼️ Image Loading
# ==============================
@profile_call
def load_image_frames(image_source: Union[str, Image.Image], keep_alpha: bool):
    """
    加载图像帧和mask，支持路径或已打开的Image对象
    
    Args:
        image_source: 图像路径(str)或PIL.Image对象
        keep_alpha: 是否保留alpha通道
        
    Returns:
        Tuple[List[Image.Image], List[np.ndarray], str]: (帧列表, mask列表, 路径)
    """
    # 1. 统一加载逻辑：支持路径或Image对象
    if isinstance(image_source, str):
        if image_source.lower().startswith(('http://', 'https://')):
            # HTTP/HTTPS加载
            try:
                with urlopen(image_source, timeout=10) as response:
                    if response.status != 200:
                        raise ValueError(f"HTTP {response.status}")
                    img = node_helpers.pillow(Image.open, BytesIO(response.read()))
            except Exception as e:
                raise IOError(f"Failed to load image from URL {image_source}: {e}")
        else:
            # 本地文件加载（通过文件对象，避免NFS句柄问题）
            try:
                with open(image_source, 'rb') as f:
                    img = node_helpers.pillow(Image.open, f)
                    img.load()  # 立即加载，释放文件句柄
            except Exception as e:
                raise IOError(f"Failed to load image from path {image_source}: {e}")
        path = image_source
    elif isinstance(image_source, Image.Image):
        img = image_source
        path = getattr(image_source, 'filename', '<ImageObject>')
    else:
        raise TypeError(f"Unsupported image_source type: {type(image_source)}")
    
    # 2. 处理所有帧
    frames, masks = [], []
    try:
        for frame in ImageSequence.Iterator(img):
            # 自动纠正EXIF方向
            frame = node_helpers.pillow(ImageOps.exif_transpose, frame)
            
            # 处理16位图像
            if frame.mode == "I":
                frame = frame.point(lambda i: i * (1 / 255))
            
            # 检查alpha通道
            has_alpha = "A" in frame.getbands()
            rgb_img = frame.convert("RGBA") if (has_alpha and keep_alpha) else frame.convert("RGB")
            
            # 生成mask
            if has_alpha:
                alpha = np.array(frame.getchannel("A")).astype(np.float32) / 255.0
                mask = 1.0 - alpha
            else:
                mask = np.zeros((rgb_img.height, rgb_img.width), dtype=np.float32)
            
            frames.append(rgb_img)
            masks.append(mask)
    except Exception as e:
        raise ValueError(f"Failed to process frames from {path}: {e}")
    
    return frames, masks, path

def _wait_file_stable(image_path: str):
    """极简方案：所有文件统一检查，防御网络文件系统延迟"""
    if not _FILE_STABLE_CHECK_ENABLED:
        return

    try:
        stat = os.stat(image_path)
        time.sleep(_FILE_STABLE_WAIT_SEC)
        if os.stat(image_path).st_size != stat.st_size:
            raise IOError(f"File is being modified (size changed): {image_path}")
    except OSError:
        # 文件可能已被删除或无法访问，让后续逻辑处理
        pass

# 修复后的完整方法
@profile_call
def load_single_image_tensor(image_path: str, keep_alpha: bool):
    # ✅ 1. 等待文件稳定（防御网络文件系统）
    _wait_file_stable(image_path)
    
    # ✅ 2. 使用文件对象打开（避免句柄依赖和NFS锁问题）
    with open(image_path, 'rb') as f:
        img = node_helpers.pillow(Image.open, f)
        img.load()  # 关键：立即加载数据到内存，可安全关闭文件句柄
    
    # ✅ 3. 原有逻辑保持不变
    frames, masks, path = load_image_frames(img, keep_alpha)  # 注意：传入已加载的 img 对象
    if not frames:
        raise ValueError(f"No valid frames loaded from {path}")
    
    valid_tensors, valid_masks = [], []
    for frame, mask in zip(frames, masks):
        w, h = frame.size
        if w <= 0 or h <= 0:
            # ✅ 4. 统一日志格式（带进程标签）
            _log(f"Skipping frame with invalid dimensions ({w}x{h}) in {path}", level="warning")
            continue
            
        img_tensor = torch.from_numpy(np.array(frame).astype(np.float32) / 255.0)
        mask_tensor = torch.from_numpy(mask)
        if img_tensor.shape[0] <= 0 or img_tensor.shape[1] <= 0:
            _log(f"Skipping frame with invalid tensor shape {img_tensor.shape} in {path}", level="warning")
            continue
            
        valid_tensors.append(img_tensor[None, :])
        valid_masks.append(mask_tensor[None, :, :, None])
    
    if not valid_tensors:
        raise ValueError(f"No valid frames with positive dimensions in {path}")
    
    img_tensor = torch.cat(valid_tensors, dim=0) if len(valid_tensors) > 1 else valid_tensors[0]
    mask_tensor = torch.cat(valid_masks, dim=0) if len(valid_masks) > 1 else valid_masks[0]
    return img_tensor, mask_tensor, valid_tensors[0].shape[2], valid_tensors[0].shape[1]

@profile_call
def load_paths_to_tensors(image_paths: list, keep_alpha: bool, format: str = "comfy"):
    """
    加载路径列表为张量列表
    Args:
        image_paths: 图像路径列表
        keep_alpha: 是否保留 alpha 通道
        format: 目标格式 ["comfy", "torch", "cv2"]
    Returns:
        (image_tensors, mask_tensors, paths, sizes)
        mask_tensors 为 [H, W, 1] 张量列表，与 image_tensors 逐帧对齐，
        取自 load_single_image_tensor 按源图 alpha 计算的 mask
        （1.0 - alpha，与官方 LoadImage 同公式），不依赖 keep_alpha：
        keep_alpha=False 时图像帧已截断为 RGB，但 mask 仍须按源图给出。
    """
    image_tensors, mask_tensors, paths, sizes = [], [], [], []

    for path in image_paths:
        try:
            img_tensor, mask_tensor, w, h = load_single_image_tensor(path, keep_alpha)
            if w <= 0 or h <= 0:
                logger.warning(f"Skipping invalid image {path} with dimensions ({w}x{h})")
                continue

            for i in range(img_tensor.shape[0]):
                frame_img = img_tensor[i]
                if frame_img.shape[0] <= 0 or frame_img.shape[1] <= 0:
                    logger.warning(f"Skipping frame {i} with invalid shape {frame_img.shape} in {path}")
                    continue
                    
                # 根据 format 调整张量格式
                if format == "torch":
                    frame_img = frame_img.permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
                elif format == "cv2":
                    frame_img = (frame_img * 255).clamp(0, 255).to(torch.uint8).numpy()  # (H, W, C) uint8
                else:  # comfy
                    frame_img = frame_img.unsqueeze(0)  # (1, H, W, C)
                    
                image_tensors.append(frame_img)
                # mask_tensor 形状 (B, H, W, 1)：逐帧取 (H, W, 1) 透传，
                # 不经通道截断，与 image_tensors 逐帧对齐
                mask_tensors.append(mask_tensor[i])
                paths.append(path)
                sizes.append((w, h))

        except Exception as e:
            logger.warning(f"[LoadImage] Skip {path}: {e}")
            continue

    return image_tensors, mask_tensors, paths, sizes

# endregion

# region 📦 Batch Processing
# ==============================

@profile_call
def estimate_image_memory(width: int, height: int) -> int:
    return height * width * 3 * 4

@profile_call
def smart_batch_paths(image_paths: list, max_memory_mb: float = 1024.0) -> list:
    available_mb = get_available_memory_mb()
    safe_max_memory_mb = min(max_memory_mb, available_mb * 0.5)
    max_bytes = safe_max_memory_mb * 1024 * 1024
    
    batches = []
    current_batch = []
    current_memory = 0
    current_sizes = []
    
    for path in image_paths:
        try:
            with Image.open(path) as img:
                frame_count = getattr(img, 'n_frames', 1)
                w, h = img.size
                if w <= 0 or h <= 0:
                    continue
                mem = estimate_image_memory(w, h) * frame_count
                size_info = (w, h, frame_count)
        except:
            continue
            
        if current_batch and (current_memory + mem > max_bytes):
            batches.append({
                "paths": current_batch.copy(),
                "memory_estimate": current_memory,
                "sizes": current_sizes.copy(),
                "timestamp": time.time()
            })
            current_batch = [path]
            current_memory = mem
            current_sizes = [size_info]
        else:
            current_batch.append(path)
            current_memory += mem
            current_sizes.append(size_info)
            
    if current_batch:
        batches.append({
            "paths": current_batch.copy(),
            "memory_estimate": current_memory,
            "sizes": current_sizes.copy(),
            "timestamp": time.time()
        })
    return batches

@profile_call
def smart_batch_paths_with_cache(input_source: str, max_memory_mb: float = 1024.0, subdir_keep: bool = False):
    input_hash = _compute_input_hash(f"{input_source}_{subdir_keep}")
    cache_key = _get_cache_key(input_hash, max_memory_mb)
    
    cached = _BATCH_CACHE.get(cache_key)
    if cached is not None:
        return cached, cache_key
    
    all_paths = resolve_input_to_paths(input_source)
    if not all_paths:
        return [], cache_key
        
    if subdir_keep:
        grouped_paths = group_images_by_subdir(all_paths)
        batches = []
        for group in grouped_paths:
            group_batches = smart_batch_paths(group, max_memory_mb)
            batches.extend(group_batches)
    else:
        batches = smart_batch_paths(all_paths, max_memory_mb)
    
    _BATCH_CACHE.put(cache_key, batches)
    return batches, cache_key

# endregion

# region 🧠 Cache System
# ==============================

class LRUCache:
    def __init__(self, maxsize=10):
        self.maxsize = maxsize
        self.cache = OrderedDict()

    @profile_call
    def get(self, key):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        return None

    @profile_call
    def put(self, key, value):
        if key in self.cache:
            self.cache.move_to_end(key)
        elif len(self.cache) >= self.maxsize:
            self.cache.popitem(last=False)
        self.cache[key] = value

_BATCH_CACHE = LRUCache(maxsize=10)

@profile_call
def _compute_input_hash(input_source: str) -> str:
    return hashlib.md5(input_source.encode('utf-8')).hexdigest()

@profile_call
def _get_cache_key(input_hash: str, max_memory_mb: float) -> str:
    return f"{input_hash}_{max_memory_mb}"

@profile_call
def get_batch_by_id_or_index(cache_key: str, batch_id: int = None):
    batches = _BATCH_CACHE.get(cache_key)
    if not batches:
        return None, None, None, 0
        
    total_batches = len(batches)
    
    if batch_id is None:
        current_batch = batches[0]["paths"]
        current_metadata = batches[0]
        next_batch_id = 1 if total_batches > 1 else None
        return current_batch, current_metadata, next_batch_id, total_batches
    
    if 0 <= batch_id < total_batches:
        current_batch = batches[batch_id]["paths"]
        current_metadata = batches[batch_id]
        next_batch_id = batch_id + 1 if batch_id + 1 < total_batches else None
        return current_batch, current_metadata, next_batch_id, total_batches
    
    current_batch = batches[0]["paths"]
    current_metadata = batches[0]
    next_batch_id = 1 if total_batches > 1 else None
    return current_batch, current_metadata, next_batch_id, total_batches

# endregion

# region 📐 Tensor Operations
# ==============================

@profile_call
def _is_portrait(width: int, height: int) -> bool:
    return height > width

@profile_call
def _is_square(width: int, height: int) -> bool:
    return width == height

@profile_call
def _rotate_tensor_90(tensor: torch.Tensor, clockwise: bool = True) -> torch.Tensor:
    if clockwise:
        return torch.flip(tensor.permute(1, 0, 2), [0])
    else:
        return torch.flip(tensor.permute(1, 0, 2), [1])

@profile_call
def calculate_optimal_batch_size(image_sizes: list, width_limit: int, height_limit: int, 
                                orientation: str = "keep") -> tuple:
    """
    计算最优统一输出尺寸
    Returns:
        (target_width, target_height, final_orientation)
    """
    if not image_sizes:
        return width_limit, height_limit, orientation

    if orientation == "keep":
        max_width = max(size[0] for size in image_sizes)
        max_height = max(size[1] for size in image_sizes)
        target_width = min(max_width, width_limit)
        target_height = min(max_height, height_limit)
        return target_width, target_height, orientation

    if orientation == "square":
        side = min(width_limit, height_limit)
        return side, side, orientation

    portrait_ratios = []
    landscape_ratios = []
    square_count = 0

    for w, h in image_sizes:
        if w <= 0 or h <= 0:
            continue
        ratio = w / h
        if abs(ratio - 1.0) < 0.01:
            square_count += 1
        elif ratio < 1.0:
            portrait_ratios.append(ratio)
        else:
            landscape_ratios.append(ratio)

    def get_median(lst):
        if not lst:
            return None
        sorted_lst = sorted(lst)
        n = len(sorted_lst)
        if n % 2 == 0:
            return (sorted_lst[n//2 - 1] + sorted_lst[n//2]) / 2
        else:
            return sorted_lst[n//2]

    if orientation == "auto":
        portrait_median = get_median(portrait_ratios) if portrait_ratios else None
        landscape_median = get_median(landscape_ratios) if landscape_ratios else None
        
        if portrait_median is None and landscape_median is None:
            target_ratio = 1.0
            target_orientation = "square"
        elif portrait_median is None:
            target_ratio = landscape_median
            target_orientation = "landscape"
        elif landscape_median is None:
            target_ratio = portrait_median
            target_orientation = "portrait"
        else:
            if landscape_median >= (1.0 / portrait_median):
                target_ratio = landscape_median
                target_orientation = "landscape"
            else:
                target_ratio = portrait_median
                target_orientation = "portrait"
    else:
        target_orientation = orientation
        # 显式 portrait/landscape：取该方向样本的中位比；无同方向样本时
        # 回落另一方向中位，再无则 1.0（保持高度优先的钳制语义）。
        if target_orientation == "portrait":
            target_ratio = get_median(portrait_ratios) or \
                get_median(landscape_ratios) or 1.0
        elif target_orientation == "landscape":
            target_ratio = get_median(landscape_ratios) or \
                get_median(portrait_ratios) or 1.0
        else:
            target_ratio = 1.0

    if target_orientation == "portrait":
        target_height = height_limit
        target_width = min(int(target_height * target_ratio), width_limit)
    elif target_orientation == "landscape":
        target_width = width_limit
        target_height = min(int(target_width / target_ratio), height_limit)
    else:
        target_size = min(width_limit, height_limit)
        target_width = target_height = target_size
    
    return target_width, target_height, target_orientation

@profile_call
def process_tensors_by_orientation(image_tensors: list, image_sizes: list, orientation: str = "keep"):
    """
    根据指定方向处理张量列表
    Returns:
        (processed_image_tensors, processed_sizes)
    """
    if orientation == "keep" or orientation is None:
        return image_tensors, image_sizes
    
    processed_image_tensors = []
    processed_sizes = []
    
    for img_tensor, (orig_w, orig_h) in zip(image_tensors, image_sizes):
        if _is_square(orig_w, orig_h):
            processed_image_tensors.append(img_tensor)
            processed_sizes.append((orig_w, orig_h))
        else:
            current_is_portrait = _is_portrait(orig_w, orig_h)
            target_is_portrait = (orientation == "portrait")
            
            if current_is_portrait == target_is_portrait:
                processed_image_tensors.append(img_tensor)
                processed_sizes.append((orig_w, orig_h))
            else:
                rotated_img = _rotate_tensor_90(img_tensor, clockwise=True)
                processed_image_tensors.append(rotated_img)
                processed_sizes.append((orig_h, orig_w))
    
    return processed_image_tensors, processed_sizes

@profile_call
def extra_masks(image_tensors: list) -> list:
    """
    从图像张量列表中提取掩码列表
    """
    mask_tensors = []
    for img_tensor in image_tensors:
        if img_tensor.dim() == 4:  # (B, H, W, C)
            if img_tensor.shape[-1] == 4:
                mask = 1.0 - img_tensor[:, :, :, 3:4]  # alpha is transparency
            else:
                mask = torch.zeros((img_tensor.shape[0], img_tensor.shape[1], img_tensor.shape[2], 1), dtype=img_tensor.dtype, device=img_tensor.device)
        elif img_tensor.dim() == 3:  # (H, W, C)
            if img_tensor.shape[-1] == 4:
                mask = 1.0 - img_tensor[:, :, 3:4]
            else:
                mask = torch.zeros((img_tensor.shape[0], img_tensor.shape[1], 1), dtype=img_tensor.dtype, device=img_tensor.device)
        else:
            raise ValueError(f"Unsupported tensor shape: {img_tensor.shape}")
        mask_tensors.append(mask)
    return mask_tensors


# Fallback if OpsResize is not available
def _dummy_resize(tensor, w, h, resamp):
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
    elif tensor.dim() != 4:
        raise ValueError(f"Unsupported shape: {tensor.shape}")
    
    tensor_chw = tensor.permute(0, 3, 1, 2)
    resized_chw = F.interpolate(
        tensor_chw, 
        size=(h, w), 
        mode='bilinear' if resamp != 'nearest' else 'nearest',
        align_corners=False if resamp != 'nearest' else None
    )
    resized = resized_chw.permute(0, 2, 3, 1)
    return resized.squeeze(0)

# resize 列表中的图像到统一的形状
@profile_call
def unify_image_list_to_batch(
    image_tensors: List[torch.Tensor],
    target_width: int,
    target_height: int,
    method: str = "fill_center",
    resampler: str = "auto",  # 支持 "auto" 智能选择
    channels: int = 3,
) -> torch.Tensor:
    """
    将张量列表统一批次化为单个Tensor (强依赖 OpsResize)
    
    Args:
        image_tensors: [(H, W, C) 或 (1, H, W, C), ...]
        target_width: 目标宽度
        target_height: 目标高度
        method: OpsResize.METHODS 中任一（如 'fill_center', 'crop_center' 等28种）
        resampler: "auto" | "nearest" | "bilinear" | "area" | "bicubic" | "lanczos"
        channels: 输出通道数 (3=RGB, 4=RGBA)
        
    Returns:
        torch.Tensor: (B, H, W, C) float32 ∈ [0, 1]
    """
    if not image_tensors:
        raise RuntimeError("No valid images to unify")

    # 🔷 Step 1: 获取 resize 方法（直接查表，O(1)）
    if method not in _RESIZE_METHOD_MAP:
        raise ValueError(f"Unsupported resize method: '{method}'. "
                         f"Available: {OpsResize.METHODS}")
    resize_fn = _RESIZE_METHOD_MAP[method]

    # 🔷 Step 2: 批量处理
    resized_images = []
    for img in image_tensors:
        # —— 形状标准化: → (H, W, C) ——
        if img.dim() == 4:
            if img.shape[0] != 1:
                logger.warning(f"Unexpected batch size {img.shape[0]}, using first frame")
            img = img[0]  # (H, W, C)
        elif img.dim() != 3:
            raise ValueError(f"Unsupported tensor shape: {img.shape}")

        # —— 通道对齐 ——
        c = img.shape[-1]
        if channels == 4 and c == 3:
            alpha = torch.ones_like(img[..., :1])
            img = torch.cat([img, alpha], dim=-1)
        elif channels == 3 and c == 4:
            img = img[..., :3]
        elif c != channels:
            raise ValueError(f"Channel mismatch: got {c}, expected {channels}")

        # —— 智能 resampler 选择（仅当 resampler=="auto"）——
        final_resampler = resampler
        if resampler == "auto":
            h, w = img.shape[0], img.shape[1]
            scale_w = target_width / w if w > 0 else 1.0
            scale_h = target_height / h if h > 0 else 1.0
            avg_scale = (scale_w + scale_h) / 2.0
            
            if avg_scale > 1.0:    # 上采样 → 高质量
                final_resampler = "bicubic"
            elif avg_scale < 1.0:  # 下采样 → 抗锯齿
                final_resampler = "area"     # ✅ 优于 "nearest"
            else:                  # 等比
                final_resampler = "bilinear"

        if final_resampler not in _RESAMPLER_LIST:
            raise ValueError(f"Unsupported resampler: '{final_resampler}'. "
                             f"Available: {_RESAMPLER_LIST}")

        # —— 执行 resize ——
        resized = resize_fn(img, target_width, target_height, final_resampler)
        
        # 确保输出为 (H, W, C)
        if resized.dim() == 4 and resized.shape[0] == 1:
            resized = resized[0]
        if resized.dim() != 3 or resized.shape[-1] != channels:
            raise RuntimeError(f"Resize failed: expected (H, W, {channels}), got {resized.shape}")

        resized_images.append(resized.unsqueeze(0))  # (1, H, W, C)

    if not resized_images:
        raise RuntimeError("No images processed successfully")

    # 🔷 Step 3: 合并批次
    return torch.cat(resized_images, dim=0)  # (B, H, W, C)

# endregion

# region 🎯 Unified Processing Pipeline (Public API)
# ==============================

@profile_call
def process_input_with_batching(input_source: str, 
                               batch_id: int = 0, 
                               max_memory_mb: float = 1024.0, 
                               subdir_keep: bool = False):
    """
    接口一 - 完整批次处理
    """
    batches, cache_key = smart_batch_paths_with_cache(
        input_source, max_memory_mb, subdir_keep
    )
    if not batches:
        raise ValueError("No valid images found")
    
    current_batch, batch_metadata, next_batch_id, total_batches = get_batch_by_id_or_index(cache_key, batch_id)
    if not current_batch:
        raise RuntimeError("No images in selected batch")
    
    batch_info_dict = {
        "current_batch_id": batch_id,
        "next_batch_id": next_batch_id,
        "total_batches": total_batches,
        "num_images": len(current_batch),
        "memory_estimate_mb": batch_metadata["memory_estimate"] / (1024 * 1024),
        "image_sizes": batch_metadata["sizes"],
        "status": "completed"
    }
    
    return current_batch, batch_info_dict, cache_key

@profile_call
def build_batch_info_json(batch_info_dict: dict, mode: str = "list") -> str:
    """构建 JSON 格式的 batch_info"""
    if mode == "advanced":
        advanced_info = {
            "mode": "batch",
            "batch_id": batch_info_dict["current_batch_id"],
            "num_images": batch_info_dict["num_images"],
            "memory_estimate_mb": batch_info_dict["memory_estimate_mb"],
            "image_sizes": batch_info_dict["image_sizes"],
            "status": batch_info_dict["status"]
        }
        return json.dumps(advanced_info, ensure_ascii=False)
    else:
        return json.dumps(batch_info_dict, ensure_ascii=False)

# endregion