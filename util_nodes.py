from .utils.logger import logger
# logger.add("logs/anytojson_{time:YYYY-MM-DD}.log", filter="ComfyUI_Hjh_nodes.util_nodes")

category_global = "HJH-Tools 🎨/Utils"

# Code from pythongosssss repo https://github.com/pythongosssss/ComfyUI-Custom-Scripts/blob/main/py/show_text.py
class ShowText:
    """
    ShowText 类用于显示文本信息，并且可以更新节点的 widgets_values 字段以存储额外的信息。

    该类可以根据输入的文本和其他参数，在控制台打印信息，并且如果提供了额外的参数，
    则可以更新工作流中的某个节点的 widgets_values 字段。
    """

    @classmethod
    def INPUT_TYPES(s):
        """
        INPUT_TYPES 类方法定义了类的输入类型和默认值。

        返回一个字典，其中包含输入字段的定义。
        """
        return {
            "required": {
                "name": ("STRING", {"default": "text_Name"}),  # 文本名称
                "text": ("STRING", {"forceInput": True}),  # 要显示的文本
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",  # 唯一标识符
                "extra_pnginfo": "EXTRA_PNGINFO",  # 额外的 PNG 信息
            },
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("STRING",)
    FUNCTION = "notify"
    OUTPUT_NODE = True
    OUTPUT_IS_LIST = (True,)

    CATEGORY = category_global  # 假设 category_global 是定义好的类别名称

    def notify(self, name, text, unique_id=None, extra_pnginfo=None):
        """
        notify 方法用于显示文本信息，并且如果提供了额外的参数，
        则可以更新工作流中的某个节点的 widgets_values 字段。

        参数:
        - name (str): 文本名称。
        - text (str): 要显示的文本。
        - unique_id (list): 唯一标识符，默认为 None。
        - extra_pnginfo (list): 额外的 PNG 信息，默认为 None。

        返回:
        - dict: 包含 UI 显示的文本和结果的元组。
        """
        if unique_id is not None and extra_pnginfo is not None:
            # 检查 extra_pnginfo 是否为列表
            if not isinstance(extra_pnginfo, list):
                logger.error("extra_pnginfo is not a list")
            # 检查列表的第一个元素是否为字典并且包含 'workflow' 键
            elif (
                not isinstance(extra_pnginfo[0], dict)
                or "workflow" not in extra_pnginfo[0]
            ):
                logger.error("extra_pnginfo[0] is not a dict or missing 'workflow' key")
            else:
                # 从 extra_pnginfo 中获取工作流信息
                workflow = extra_pnginfo[0]["workflow"]
                # 寻找具有相同唯一 ID 的节点
                node = next(
                    (x for x in workflow["nodes"] if str(x["id"]) == str(unique_id[0])),
                    None,
                )
                if node:
                    # 更新节点的 widgets_values 字段
                    node["widgets_values"] = [text]
        
        # 打印文本信息
        logger.debug("name:", name, "result:", text)

        # 返回 UI 显示的文本和结果的元组
        return {"ui": {"text": text}, "result": (text,)}
        
import os
import json

class StringInput:
    """
    StringInput 类用于接收一个字符串输入，并将其原样返回。
    """

    @classmethod
    def INPUT_TYPES(cls):
        """
        定义输入类型，这里我们需要一个可以接受多行文本输入的字符串。
        """
        return {
            "required": {
                "str": ("STRING", {"multiline": True}),
            },
        }

    CATEGORY = category_global  # 假设 category_global 是一个预定义的类别名称
    FUNCTION = "process"  # 定义主要的功能函数
    RETURN_NAMES = ("TEXT_INPUT",)  # 返回值的名称
    RETURN_TYPES = ("STRING",)  # 返回值的类型

    def process(self, str):
        """
        处理函数，接收一个字符串参数，并直接返回它。

        参数:
        - str (str): 输入的字符串

        返回:
        - tuple: 包含输入字符串的元组
        """
        return (str,)


class StringConcat:
    """
    StringConcat 类用于拼接两个字符串。
    """

    @classmethod
    def INPUT_TYPES(cls):
        """
        定义输入类型，这里我们需要两个可以接受多行文本输入的字符串。
        """
        return {
            "required": {
                "str1": ("STRING", {"multiline": True}),
                "str2": ("STRING", {"multiline": True}),
            },
        }

    CATEGORY = category_global  # 假设 category_global 是一个预定义的类别名称
    FUNCTION = "process"  # 定义主要的功能函数
    RETURN_NAMES = ("spliced_string",)  # 返回值的名称
    RETURN_TYPES = ("STRING",)  # 返回值的类型

    def process(self, str1, str2):
        """
        处理函数，接收两个字符串参数，并将它们拼接在一起。

        参数:
        - str1 (str): 第一个输入字符串
        - str2 (str): 第二个输入字符串

        返回:
        - tuple: 包含拼接后的字符串的元组
        """
        return (str1 + str2,)

import torch
from .utils.common_utils import anytype, batch_dimension_to_list, list_to_batch_dimension, relative_box, relative_coord


class BatchDim2List:
    """
    BatchDim2List 类用于将批量数据转换为列表形式，并可以选择保留原始形状。

    该类根据输入的批量数据和是否保留形状的标志，将批量数据转换为列表。
    """

    @classmethod
    def INPUT_TYPES(cls):
        """
        INPUT_TYPES 类方法定义了类的输入类型和默认值。

        返回一个字典，其中包含输入字段的定义。
        """
        return {
            "required": {
                "batch_item": (anytype,),  # 任意类型的批量数据
                "keep_shape": ("BOOLEAN", {"default": True}),  # 是否保留形状
            },
        }

    RETURN_TYPES = (anytype,)  # 返回类型为任意类型
    RETURN_NAMES = ("any_list",)  # 返回值的名称
    OUTPUT_IS_LIST = (True,)  # 表明输出是一个列表

    FUNCTION = "apply"  # 主要功能函数
    CATEGORY = category_global  # 假设 category_global 是定义好的类别名称

    def apply(self, batch_item, keep_shape):
        """
        apply 方法用于将批量数据转换为列表形式，并可以选择保留原始形状。

        参数:
        - batch_item (anytype): 批量数据。
        - keep_shape (bool): 是否保留形状，默认为 True。

        返回:
        - tuple: 包含转换后的列表。
        """
        # batch_dimension_to_list 是一个预定义的函数
        return (batch_dimension_to_list(batch_item, keep_shape),)

class List2BatchDim:
    """
    List2BatchDim 类用于将列表转换为批量数据，并可以选择合并模式。

    该类根据输入的列表和指定的合并模式，将列表转换为批量数据。
    """

    @classmethod
    def INPUT_TYPES(cls):
        """
        INPUT_TYPES 类方法定义了类的输入类型和默认值。

        返回一个字典，其中包含输入字段的定义。
        """
        return {
            "required": {
                "tensor_list": (anytype,),  # 列表数据
                "mode": (["concat", "stack"],),  # 合并模式
            },
        }

    RETURN_TYPES = (anytype,)  # 返回类型为任意类型
    RETURN_NAMES = ("batch_tensor",)  # 返回值的名称
    INPUT_IS_LIST = True  # 表明输入是一个列表

    FUNCTION = "apply"  # 主要功能函数
    CATEGORY = category_global  # 假设 category_global 是定义好的类别名称

    def apply(self, tensor_list, mode="concat"):
        """
        apply 方法用于将列表转换为批量数据，并可以选择合并模式。

        参数:
        - tensor_list (anytype): 列表数据。
        - mode (str): 合并模式，默认为 "concat"。

        返回:
        - tuple: 包含转换后的批量数据。
        """
        # 假设 list_to_batch_dimension 是一个预定义的函数
        return (list_to_batch_dimension(tensor_list, mode[0]),)


import imagehash
from .utils.common_utils import get_hash_list, get_random_by_hash, IMAGE_HASH_AHASH, IMAGE_HASH_PHASH, IMAGE_HASH_DHASH
from .utils.image_utils import tensor_to_pil
from PIL import Image

class GetImageHash:
    """
    GetImageHash 类用于计算给定图像的哈希值。

    该类支持多种哈希算法，包括平均哈希 (AHASH)、感知哈希 (PHASH) 和差异哈希 (DHASH)。
    用户可以通过选择不同的哈希方法来计算图像的哈希值。
    """

    @classmethod
    def INPUT_TYPES(cls):
        """
        INPUT_TYPES 类方法定义了类的输入类型和默认值。

        返回一个字典，其中包含输入字段的定义。
        """
        return {
            "required": {
                "image": ("IMAGE", ),  # 输入图像
                "method": (get_hash_list(), ),  # 哈希方法
            },
        }

    RETURN_TYPES = ("STRING",)  # 返回类型为字符串
    RETURN_NAMES = ("image_hash",)  # 返回值的名称
    FUNCTION = "process"  # 主要功能函数
    CATEGORY = category_global  # 假设 category_global 是定义好的类别名称

    def process(self, image, method):
        """
        process 方法用于计算给定图像的哈希值。

        参数:
        - image (np.ndarray): 输入的图像数据。
        - method (str): 选择的哈希方法，可以是 "ahash", "phash", 或 "dhash"。

        返回:
        - tuple: 包含计算出的图像哈希值的字符串。
        """
        # 假设 tensor_to_pil 是一个预定义的函数，用于将图像张量转换为 PIL 图像对象
        img = tensor_to_pil(image)
        
        # 打印所选的哈希方法
        logger.debug(method)
        
        # 根据所选方法计算图像哈希值
        if method == IMAGE_HASH_AHASH:
            hash_value = imagehash.average_hash(img)
        elif method == IMAGE_HASH_PHASH:
            hash_value = imagehash.phash(img)
        elif method == IMAGE_HASH_DHASH:
            hash_value = imagehash.dhash(img)
        else:
            # 如果方法未知，则默认使用感知哈希
            hash_value = imagehash.phash(img)
        
        # 返回计算出的哈希值作为字符串
        return (str(hash_value),)

    
import random

class RandomImageByHash:
    """
    GetRandomImageByHash 类用于从给定的图像 URL 列表中随机选择一个图像 URL，
    该选择基于图像的哈希值来进行。

    该类接收一个包含多个图像 URL 的字符串，每个 URL 占一行，并返回一个随机选择的 URL。
    """

    @classmethod
    def INPUT_TYPES(cls):
        """
        INPUT_TYPES 类方法定义了类的输入类型和默认值。

        返回一个字典，其中包含输入字段的定义。
        """
        return {
            "required": {
                "image_urls": ("STRING", {'multiline': True, }),  # 输入图像 URL 列表，每个 URL 占一行
            },
        }

    RETURN_TYPES = ("STRING",)  # 返回类型为字符串
    RETURN_NAMES = ("r_image_urls",)  # 返回值的名称
    # OUTPUT_NODE = True  # 表明这是一个输出节点
    OUTPUT_IS_LIST = (True,)  # 表明输出是一个列表
    CATEGORY = category_global  # category_global 是定义好的类别名称变量
    FUNCTION = "process"  # 主要功能函数

    def process(self, image_urls):
        """
        process 方法用于从给定的图像 URL 列表中随机选择一个图像 URL。

        参数:
        - image_urls (str): 包含多个图像 URL 的字符串，每个 URL 占一行。

        返回:
        - tuple: 包含随机选择的图像 URL 的字符串。
        """
        # 将输入的字符串按行分割成列表
        if isinstance(image_urls, str):
            image_urls = image_urls.split("\n")

        # 假设 get_random_by_hash 是一个预定义的函数，用于根据哈希值随机选择一个 URL
        results = get_random_by_hash(image_urls)

        return (results,)

from .utils import json_utils

class AnyToJson:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"multiline": True}),
                "anytype_value": (anytype,),
            },
            "optional": {
                
            },
        }
    #INPUT_IS_LIST = True

    CATEGORY = category_global
    RETURN_TYPES = ("STRING", "JSON", )
    RETURN_NAMES = ("string", "json_str", )
    OUTPUT_NODE = True

    FUNCTION = "execute"

    def execute(self, name, anytype_value=None, **kwargs):
        data = {}
        keys = []
        if(name != ""):
            keys = name.split(",")
        if(len(keys) > 0):
            if(torch.is_tensor(anytype_value)):
                anytype_value = anytype_value.tolist()
            if(isinstance(anytype_value, np.ndarray)):
                anytype_value = anytype_value.tolist()
            data[keys[0]] = anytype_value
        # name anytype_value
        for k, v in kwargs.items():
            if(k is not None):
                index = k.replace("anytype_value", "")
                key = int(index) - 1
                if(len(keys) < int(index)):
                    key = len(keys) - 1
                if(torch.is_tensor(v)):
                    v = v.tolist()
                if(isinstance(v, np.ndarray)):
                    v = v.tolist()
                data[keys[key]] = v;
            else:
                logger.info(f"hjh json: {v}")
        json_str = json_utils.hjh_success(data)

        logger.info("test")
        logger.debug("test")
        logger.error("test")
        logger.warning("test")
        logger.opt(colors=True).info(f"hjh json: {json_str}")

        return {"ui": {"text": [json_str]}, "result": (json_str, json_str, )}


class GetCenter:
    def __init__(self):
        self.name = self.__class__.__name__
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
            },
            "optional": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "box_xyxy": ("BOX",),
                "box_xywh": ("BOX",),
                "latent": ("LATENT",),
            },
        }

    RETURN_TYPES = ("COORD", )
    RETURN_NAMES = ("center", )

    CATEGORY = category_global
    FUNCTION = "get"

    def get(self, image=None, mask=None, box_xyxy=None, box_xywh=None, latent=None):
        if image is not None:
            _, image_h, image_w, _ = image.shape
            return (torch.tensor([image_w / 2, image_h / 2]),)
        elif mask is not None:
            _, mask_h, mask_w = mask.shape
            return (torch.tensor([mask_w / 2, mask_h / 2]),)
        elif box_xyxy is not None:
            return ((box_xyxy[:, :2] + box_xyxy[:, 2:]) / 2, )
        elif box_xywh is not None:
            return (box_xywh[:, :2], )
        elif latent is not None:
            latent_tensor = latent['samples']
            _, _, latent_h, latent_w = latent_tensor.shape
            return (torch.tensor([latent_w / 2, latent_h / 2]),)
        else:
            raise ValueError(f"{self.name} No input provided")

class GetLatentSize:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
            }
        }

    RETURN_TYPES = ("INT", "INT")
    RETURN_NAMES = ("width", "height")

    FUNCTION = "get_size"

    CATEGORY = category_global

    def get_size(self, latent):
        # 获取 latent 字典中的样本张量
        latent_tensor = latent['samples']
        
        # 获取张量的形状
        batch_size, channels, height, width = latent_tensor.shape
        
        # 返回 width 和 height
        return (width, height)


# Peter: 2024-11-07 Debug Complete.
class GetRelativeBox:
    def __init__(self):
        self.name = self.__class__.__name__
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "box": ("BOX",),
                "reference_box": ("BOX",),
            },
            "optional": {
                "image": ("IMAGE",),
                "scale_factor": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 10.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("BOX", )
    RETURN_NAMES = ("relative_box", )

    CATEGORY = category_global
    FUNCTION = "get"

    def get(self, box, reference_box, image=None, scale_factor=None):
        if image is not None:
            img_w = image.shape[2]
            box_w = reference_box[:, 2] - reference_box[:, 0]
            scale_factor = box_w / img_w
            logger.debug(f"{self.name} scale_factor: {box_w} / {img_w} = {scale_factor}")
            rel_box = relative_box(box, reference_box, scale_factor)
        elif scale_factor is not None:
            logger.debug(f"{self.name} scale_factor: {scale_factor}")
            rel_box= relative_box(box, reference_box, scale_factor)
        else:
            logger.debug(f"{self.name} scale_factor: None.")
            rel_box = relative_box(box, reference_box)
        return (rel_box, )


class GetRelativeCoord:
    def __init__(self):
        self.name = self.__class__.__name__
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "coord": ("COORD",),
                "reference_box": ("BOX",),
            },
            "optional": {
                "image": ("IMAGE",),
                "scale_factor": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 10.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("COORD", )
    RETURN_NAMES = ("relative_coord", )

    CATEGORY = category_global
    FUNCTION = "get"

    def get(self, coord, reference_box, image=None, scale_factor=None):
        if image is not None:
            img_w = image.shape[2]
            box_w = reference_box[:, 2] - reference_box[:, 0]
            scale_factor = box_w / img_w
            logger.debug(f"{self.name} scale_factor: {box_w} / {img_w} = {scale_factor}")
            rel_coord = relative_coord(coord, reference_box, scale_factor)
        elif scale_factor is not None:
            logger.debug(f"{self.name} scale_factor: {scale_factor}")
            rel_coord = relative_coord(coord, reference_box, scale_factor)
        else:
            logger.debug(f"{self.name} scale_factor: None.")
            rel_coord = relative_coord(coord, reference_box)
        return (rel_coord, )


class GetRelativeKeypoint:
    # def __init__(self):
        # self.name = self.__class__.__name__
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "keypoint": ("KEYPOINT",),
                "reference_box": ("BOX",),
            },
            "optional": {
                "image": ("IMAGE",),
                "scale_factor": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 10.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("KEYPOINT", )
    RETURN_NAMES = ("relative_keypoint", )

    CATEGORY = category_global
    FUNCTION = "get"

    def get(self, keypoint, reference_box, image=None, scale_factor=None):
        if scale_factor is not None:
            rel_keypoint = relative_coord(keypoint, reference_box, scale_factor)
        elif image is not None:
            scale_factor = image.shape[2] / (reference_box[2] - reference_box[0])

            rel_keypoint = relative_coord(keypoint, reference_box, scale_factor)
        else:
            rel_keypoint = relative_coord(keypoint, reference_box)
        return (rel_keypoint, )


import numpy as np
import cv2

from .utils.common_utils import FormatImage, FormatMask, OpsType
from .utils.mask_utils import OpsMask, mask_from_rgba_image, mask_from_rgb_image
from .utils.line_utils import edge_from_convex_points, get_convex_hull_segs
from .vision_algorithm.similarity import method_func
from .utils.color_space import create_color_cycle, rgb_base, rgb_7, rgb_32, rgb_90

class FitStraightEdge:
    def __init__(self):
        self.name = self.__class__.__name__
    @classmethod
    def INPUT_TYPES(s):
        logger.debug(f"FitStraightEdge: method_func.keys():{method_func.keys()}")
        return {
            "required": {
                "mask": ("MASK", ),
                "debug": ("BOOLEAN", {"default": False}),
                "method": (list(method_func.keys()),),
            },
            "optional": {
                "image": ("IMAGE", ),
            },
        }

    RETURN_TYPES = ("KEYPOINT", "IMAGE")
    RETURN_NAMES = ("edges", "debug_image")

    FUNCTION = "fit"

    CATEGORY = category_global

    def fit(self, mask, image=None, debug=False, method="cos"):
        batch_size, h, w = mask.shape if mask is not None else image.shape[:3]
        shape = (h, w)

        logger.info(f"Batch size detected as {batch_size}.")

        # 在循环外一次性获得长度与 mask 的 batch 等长度的凸包点列表
        mask_np = OpsType.convert(mask, np.float32)
        fg_convex_points = OpsMask.convex_hull_kps(mask_np, threshold=0.008, dtype=np.ndarray)  # 获取凸包点列表

        image_np = OpsType.convert(image, np.float32) if image is not None else None

        edge_list = []
        visualized_images = []
        for i in range(batch_size):
            single_mask_np = mask_np[i]
            convex_kps = fg_convex_points[i]

            logger.debug(f"Processing mask {i+1}/{batch_size}")
            logger.debug(f"single_mask_np shape: {single_mask_np.shape}, dtype: {single_mask_np.dtype}")

            if convex_kps is None or convex_kps.size == 0:
                logger.warning(f"No convex hull points found for mask {i+1}. Skipping.")
                visualized_images.append(torch.zeros((single_mask_np.shape[0], single_mask_np.shape[1], 3), dtype=torch.uint8))
                edge_list.append(np.array([[np.nan] * 4] * 4, dtype=np.float32))
                continue

            best_edges_dict = edge_from_convex_points(convex_kps, method, shape)
            # 提取 best_edges 字典中的所有值，并将其转换为 numpy 数组
            best_edges = np.array(list(best_edges_dict.values()), dtype=np.float32)  # 默认顺序为 "top", "right", "bottom", "left"

            edge_list.append(torch.tensor(best_edges, dtype=torch.float32))

            if debug:
                img = image_np[i] if image is not None else None
                visualized_image = self.plot(single_mask_np, convex_kps, get_convex_hull_segs(convex_kps), best_edges, method, image=img)
                visualized_images.append(visualized_image)

        debug_image = torch.stack(visualized_images, dim=0) if debug else mask.unsqueeze(-1).repeat(1, 1, 1, 3)

        logger.info(f"{self.name} with method: {method}, edge_list: {edge_list}, debug_image.shape: {debug_image.shape}")

        return torch.stack(edge_list, dim=0), debug_image
    def is_point_in_bounds(self, point, image_shape):
        return (0 <= point[0] < image_shape[1]) and (0 <= point[1] < image_shape[0])
    def plot(self, single_mask_np, convex_kps, hull_segments, best_edges, method, image=None):
        """
        绘制凸包点、线段以及最佳边线。

        参数:
            single_mask_np (numpy.ndarray): 单个mask的numpy数组。
            convex_kps (numpy.ndarray): 凸包点。
            hull_segments (numpy.ndarray): 凸包线段。
            best_edges (dict): 每个方向的最佳边线。
            method (str): 使用的方法。
            
        返回:
            torch.Tensor: 可视化结果作为torch张量。
        """
        # 定义绘制边界线的颜色
        boundary_colors = {
            'top': (0, 1, 0),  # 绿色
            'right': (0, 0, 1),  # 蓝色
            'bottom': (0, 1, 1),  # 青色
            'left': (0.5, 0, 0.5)  # 紫色
        }

        # 将掩码转换为具有三个通道的图像
        plot_image_np = np.repeat(single_mask_np[:, :, np.newaxis], 3, axis=2)
        output_image = plot_image_np.copy()

        # 绘制所有点和线段
        for point in convex_kps:
            if self.is_point_in_bounds(point, output_image.shape[:2]):
                cv2.circle(output_image, tuple(map(int, point)), 2, (0, 0, 1), -1)

        for seg in hull_segments:
            start_point = tuple(map(int, seg[:2]))
            end_point = tuple(map(int, seg[2:4]))
            mid_point = ((start_point[0] + end_point[0]) // 2, (start_point[1] + end_point[1]) // 2)
            if self.is_point_in_bounds(start_point, output_image.shape[:2]) and \
               self.is_point_in_bounds(end_point, output_image.shape[:2]):
                cv2.line(output_image, start_point, end_point, (1, 0, 0), thickness=1)

        # 绘制当前使用的相似度计算方法f
        min_x, min_y = np.min(convex_kps[:, 0]), np.min(convex_kps[:, 1])
        text_position = (int(min_x), int(min_y) - 9)
        cv2.putText(output_image, f"Method: {method}", text_position, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (1, 1, 1), 2)

        # 绘制最佳边线
        for side, color in boundary_colors.items():
            edge = best_edges[side]
            if not np.isnan(edge).any():
                start_point = tuple(map(int, edge[:2]))
                end_point = tuple(map(int, edge[2:4]))
                if self.is_point_in_bounds(start_point, output_image.shape[:2]) and \
                   self.is_point_in_bounds(end_point, output_image.shape[:2]):
                    cv2.line(output_image, start_point, end_point, color, thickness=3)

        return torch.from_numpy(output_image)


import inspect
from collections import OrderedDict


class InspectAnyObject:
    def __init__(self):
        self.name = self.__class__.__name__

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "anytype_object": (anytype,),
            }
        }

    RETURN_TYPES = ("JSON",)
    OUTPUT_NODE = True
    CATEGORY = "utils"
    FUNCTION = "inspect"

    def inspect(self, anytype_object):
        """主入口方法"""
        logger.debug(f"Inspecting object: {anytype_object}")
        inspected_obj = self.parse_any(anytype_object)
        posted_obj = self.post_process_dict(inspected_obj)
        logger.warning(f"Inspected and Posted object: {posted_obj}")
        json_data = json.dumps(posted_obj, default=str, ensure_ascii=False)
        logger.debug(f"Inspected object JSON: {json_data}")
        return (json_data,)

    def parse_any(self, obj, seen=None):
        """统一解析入口，使用seen参数跟踪已处理对象"""
        # 0. 预设 seen 集合，用于处理重复对象，避免循环递归
        # 初始化 seen 集合
        if seen is None:
            seen = set()
        obj_id = id(obj)

        # 提前返回条件放到最前面
        if obj_id in seen:
            return {f"$ref_0x{obj_id:x}": "circular_reference"}

        # 创建新的seen集合给当前对象及其子元素使用
        new_seen = seen.copy()
        new_seen.add(obj_id)

        # 1. 优先处理张量/数组
        if isinstance(obj, (np.ndarray, torch.Tensor)):
            return self.parse_tensor(obj)

        # 2. 处理容器类型
        if isinstance(obj, (list, tuple)):
            return [self.parse_any(item, new_seen) for item in obj]

        if isinstance(obj, dict):
            return {k: self.parse_any(v, new_seen) for k, v in obj.items()}

        # 3. 处理函数对象
        if callable(obj):
            return self.parse_callable(obj, new_seen)

        # 4. 处理自定义对象（非张量，非函数）
        if hasattr(obj, '__dict__'):
            return self.parse_custom(obj, new_seen)

        # 5. 其他类型保持原样
        return obj

    def parse_tensor(self, data):
        # 1. 记录数据基础类型
        base_type = type(data).__name__

        # 2. 转换张量为numpy格式
        if isinstance(data, torch.Tensor):
            data_np = data.detach().cpu().numpy()
        else:
            data_np = data

        # 3. 如果 data_np 是 1D 或 2D 数组，则每维度最多显示头尾3个元素，中间部分用省略号表示
        def recursive_truncate(arr, max_show=3):
            """递归处理多维数组"""
            if arr.ndim == 0:
                # 标量处理
                return float(arr) if arr.dtype == np.float32 else int(arr)
            
            if arr.ndim == 1:
                # 一维数组处理
                if len(arr) > max_show * 2:
                    return (
                        [recursive_truncate(x) for x in arr[:max_show]] +
                        ['...'] +
                        [recursive_truncate(x) for x in arr[-max_show:]]
                    )
                else:
                    return [recursive_truncate(x) for x in arr]
            else:
                # 多维数组处理
                return [recursive_truncate(sub_arr, max_show) for sub_arr in arr]

        truncated_data = recursive_truncate(data_np) if data_np.ndim in [1, 2] else data_np

        return {f"{base_type}": repr(truncated_data),
                "dtype": data.dtype, 
                "shape": data.shape
                }

    def parse_callable(self, func, seen):
        """优化后的可调用对象解析"""
        # 获取前缀和详细信息
        prefix = self.get_obj_prefix(func)
        if prefix in ["Obj"]:
            return self.parse_custom(func, seen)
        if prefix in ["Torch"]:
            return self.parse_torch_module(func, seen)

        func_name = self.get_callable_name(func)
        module_name = getattr(func, "__module__", "unknown")

        # 构建信息字典
        return {
            f"{prefix}.{func_name}": {
                module_name: f"0x{id(func):x}",
                "signature": str(inspect.signature(func)) if inspect.isfunction(func) else None
            }
        }

    def get_callable_name(self, obj):
        """获取可调用对象的准确名称"""
        if inspect.isfunction(obj):
            return obj.__name__
        if inspect.ismethod(obj):
            return obj.__func__.__name__
        if inspect.isclass(obj):
            return obj.__name__
        return type(obj).__name__

    def get_obj_prefix(self, obj):
        """获取对象类型前缀"""
        if isinstance(obj, torch.nn.Module):
            return "Torch"
        if inspect.isfunction(obj):
            return "Func"
        if inspect.ismethod(obj):
            return "Meth"
        if inspect.isclass(obj):
            return "Cls"
        if hasattr(obj, '__dict__') and not isinstance(obj, type):
            return "Obj"
        return "Ins"

    def parse_custom(self, obj, seen):
        # 检测是否继承自Torch模块
        if isinstance(obj, torch.nn.Module):
            return self.parse_torch_module(obj, seen)

        # 普通自定义对象处理
        return {
            f"Custom.{obj.__class__.__name__}": {
                "__attrs__": {
                    k: self.parse_any(v, seen) 
                    for k, v in vars(obj).items()
                    if not k.startswith('_')
                }
            }
        }

    def parse_torch_module(self, module, seen):
        # 判断是否为原生Torch模块
        is_native = module.__class__.__module__.startswith("torch.")
        type_prefix = "Torch" if is_native else "ext.Torch"

        module_dict = {}
        # 如果有参数，则解析参数
        if self.get_layer_params(module):
            module_dict = {
                # "__type__": f"{type_prefix}.{module.__class__.__name__}",
                # "__native__": is_native,  # 添加原生标识
                "__params__": self.get_layer_params(module),
            }

        # 递归解析子模块
        for name, child in module.named_children():
            module_dict[name] = self.parse_any(child, seen)

        return {f"{type_prefix}.{module.__class__.__name__}": module_dict}

    def get_layer_params(self, layer):
        """获取层的参数信息"""
        params = {}
        for name, param in layer.named_parameters(recurse=False):
            params[name] = {
                "dtype": str(param.dtype),
                "shape": tuple(param.shape),
                "device": str(param.device)
            }
        return params

    def get_direct_parameters(self, module):
        """获取当前模块的直接参数（不包含子模块参数）"""
        params = {}
        for param_name, param in module.named_parameters(recurse=False):
            params[param_name] = {
                "dtype": str(param.dtype),
                "shape": tuple(param.shape),
                "device": str(param.device)
            }
        return params
    
    def get_object_structure(self, obj):
        """生成对象结构描述"""
        if isinstance(obj, torch.nn.Module):
            return self.describe_torch_structure(obj)
        # 其他框架的结构描述可在此扩展
        return str(obj.__class__)

    def describe_torch_structure(self, module, depth=0):
        """增强的结构描述方法（带参数位置标记）"""
        indent = "  " * depth
        desc = [f"{indent}{module.__class__.__name__}("]

        # 添加直接参数
        direct_params = self.get_direct_parameters(module)
        if direct_params:
            param_list = [f"{k}: {v['shape']}" for k, v in direct_params.items()]
            desc.append(f"{indent}  Parameters: {', '.join(param_list)}")

        # 递归描述子模块
        for name, child in module.named_children():
            child_desc = self.describe_torch_structure(child, depth+1)
            desc.append(f"{indent}  ({name}): {child_desc}")

        desc.append(f"{indent})")
        return "\n".join(desc)
    
    def post_process_dict(self, data):
        """后处理字典，检查并转换 weight 和 bias 的值为字符串"""
        if isinstance(data, dict):
            processed_data = {}
            for key, value in data.items():
                if key in ["weight", "bias", "scale", "latent","pos_embed", "logit_scale"]:
                    processed_data[key] = str(value)
                elif isinstance(value, (dict, list, tuple, set, frozenset)) and len(value) >= 100:
                    # 根据具体类型生成不同的长度描述
                    type_map = {
                        dict: "dict_length",
                        list: "list_length",
                        tuple: "tuple_length",
                        set: "set_length",
                        frozenset: "frozenset_length"
                    }
                    length_str = f"{type_map.get(type(value), 'Unknown_iterable_length')} = {len(value)}"
                    processed_data[key] = length_str
                else:
                    processed_data[key] = self.post_process_dict(value)
            return processed_data
        elif isinstance(data, list):
            return [self.post_process_dict(item) for item in data]
        else:
            return data
        
class CombineStrings:
    def __init__(self):
        self.name = "Combine Strings"
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "string1": ("STRING",{"forceInput": True}),
                "string2": ("STRING",{"forceInput": True}),
                "line_break": ("BOOLEAN", {"default": True, "tooltip": "True is a line break between paragraphs."}),
            },
            "optional": {
                "string3": ("STRING",{"forceInput": True}),
                "string4": ("STRING",{"forceInput": True}),
                "string5": ("STRING",{"forceInput": True}),
                "string6": ("STRING",{"forceInput": True}),
                "string7": ("STRING",{"forceInput": True}),
                "string8": ("STRING",{"forceInput": True}),
                "string9": ("STRING",{"forceInput": True}),
            }
        }
    
    RETURN_TYPES = ("STRING",)
    FUNCTION = "combine"

    CATEGORY = category_global


    def combine(self, string1, string2, line_break=True ,string3=None, string4=None, string5=None, string6=None, string7=None, string8=None, string9=None):
        # 将所有输入字符串连接为一个字符串，并根据需要添加换行符
        strings = [string1, string2, string3, string4, string5, string6, string7, string8, string9]
        combined_string = ""
        for string in strings:
            if string is not None:
                combined_string += string
                if line_break:
                    combined_string += "\n"
        return combined_string

import os
import re

class AbsolutePathToPrefix:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "absolute_path": ("STRING", {"default": "", "multiline": False}),
            },
            "optional": {
                "remove_prefix": ("STRING", {"default": "", "multiline": False}),
                "new_prefix": ("STRING", {"default": "", "multiline": False}),
                "remove_extension": ("BOOLEAN", {"default": True}),
                "remove_number_suffix": ("BOOLEAN", {"default": True}),
                "remove_filename": ("BOOLEAN", {"default": False}),  # 新增参数
                "new_filename": ("STRING", {"default": "", "multiline": False}),  # 新增参数
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prefix",)
    FUNCTION = "process_path"
    CATEGORY = category_global
    INPUT_IS_LIST = True   # 所有输入参数都是列表
    OUTPUT_IS_LIST = (True,)  # 输出是列表

    def process_path(self, absolute_path, remove_prefix, new_prefix, remove_extension, remove_number_suffix, remove_filename, new_filename):
        """
        将绝对路径列表转换为文件名前缀列表
        - absolute_path: 路径列表
        - 其他参数: 配置参数列表（通常只包含一个元素）
        """
        # 提取配置参数（取第一个元素，如果存在）
        prefix_to_remove = remove_prefix[0] if remove_prefix else ""
        prefix_to_add = new_prefix[0] if new_prefix else ""
        should_remove_ext = remove_extension[0] if remove_extension else True
        should_remove_num_suffix = remove_number_suffix[0] if remove_number_suffix else True
        should_remove_filename = remove_filename[0] if remove_filename else False
        filename_to_add = new_filename[0] if new_filename else ""

        
        logger.info(f"Processing {len(absolute_path)} paths")
        logger.info(f"Remove prefix: '{prefix_to_remove}'")
        logger.info(f"New prefix: '{prefix_to_add}'")
        logger.info(f"Remove extension: {should_remove_ext}")
        logger.info(f"Remove number suffix: {should_remove_num_suffix}")
        logger.info(f"Remove filename: {should_remove_filename}")
        
        result_prefixes = []
        
        # 处理 absolute_path 列表中的每个路径
        for single_path in absolute_path:
            original_path = single_path
            current_path = single_path
            
            logger.debug(f"Processing path: {current_path}")
            
            # 1. 移除指定前缀
            if prefix_to_remove and isinstance(current_path, str) and current_path.startswith(prefix_to_remove):
                current_path = current_path[len(prefix_to_remove):]
                # 移除前缀后可能有前导分隔符
                if current_path.startswith(('/', '\\')):
                    current_path = current_path[1:]
                logger.debug(f"After removing prefix: {current_path}")
            
            # 2. 移除扩展名（仅在未移除文件名时处理）
            if should_remove_ext and isinstance(current_path, str) and not should_remove_filename:
                root, ext = os.path.splitext(current_path)
                if ext:
                    current_path = root
                    logger.debug(f"After removing extension '{ext}': {current_path}")

            # 3. 移除数字后缀（仅在未移除文件名时处理）
            if should_remove_num_suffix and isinstance(current_path, str) and not should_remove_filename:
                # 匹配 _数字_ 结尾的模式
                pattern = r'_[0-9]{5}_$'
                if re.search(pattern, current_path):
                    current_path = re.sub(pattern, '', current_path)
                    logger.debug(f"After removing number suffix '_XXXXX_': {current_path}")
                # 也处理没有尾部下划线的情况（如 _00001）
                elif re.search(r'_[0-9]{5}$', current_path):
                    current_path = re.sub(r'_[0-9]{5}$', '', current_path)
                    logger.debug(f"After removing number suffix '_XXXXX': {current_path}")

            # 4. 如果需要移除文件名，只保留目录路径
            if should_remove_filename and isinstance(current_path, str):
                # 使用 os.path.dirname 移除文件名
                dir_path = os.path.dirname(current_path)
                if dir_path:
                    # 确保目录路径以分隔符结尾（兼容 Windows/Linux）
                    if not dir_path.endswith(('/', '\\')):
                        dir_path += '/'
                    current_path = dir_path + filename_to_add
                    logger.debug(f"After removing filename: {current_path}")
                else:
                    # 如果路径本身就是文件名（无目录），则变为空字符串
                    current_path = filename_to_add
                    logger.debug("Path is just filename, removed completely")
            
            logger.debug(f"Final prefix: {current_path}")
            result_prefixes.append(prefix_to_add + current_path)
        
        logger.info(f"Processed {len(result_prefixes)} paths successfully")
        logger.info(f"Result prefixes (first 10): {result_prefixes[:10]}")
        return (result_prefixes,)