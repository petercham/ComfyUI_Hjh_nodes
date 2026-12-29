from nodes import MAX_RESOLUTION

from .utils.common_utils import OpsResize
from .utils.logger import logger

category_global = "HJH-Tools 🎨/Utils"

class SorterRangeINT:
    """
    SorterRange 类用于根据给定的数值范围对输入值进行分类。
    
    输入值被分为三类：
    - 低于最小阈值（below_min）
    - 在最小阈值和最大阈值之间（within_range）
    - 高于最大阈值（above_max）
    
    输入和输出路径是字符串形式，用于指示分类结果的输出目录。
    """

    @classmethod
    def INPUT_TYPES(s):
        """
        INPUT_TYPES 类方法定义了类的输入类型和默认值。
        
        返回一个字典，其中包含输入字段的定义。
        """
        return {
            "required": {
                "value": ("INT", {"forceInput": True}),
                # 最小阈值，默认为16384
                "threshold_min": ("INT", {"default": 16384.0, "min": -9999999999, "max": 9999999999, "step": 1}),
                # 最大阈值，默认为149504
                "threshold_max": ("INT", {"default": 149504.0, "min": -9999999999, "max": 9999999999, "step": 1}),
                # 低于最小阈值时的输出路径，默认为"Sorted/BelowMin/"
                "below_min_output": ("STRING", {"default":"Sorted/BelowMin/"}),
                # 在最小阈值和最大阈值之间的输出路径，默认为"Sorted/Passes/"
                "within_range_output": ("STRING", {"default":"Sorted/Passes/"}),
                # 高于最大阈值时的输出路径，默认为"Sorted/AboveMax/"
                "above_max_output": ("STRING", {"default":"Sorted/AboveMax/"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", )
    RETURN_NAMES = ("result", "result_output")

    FUNCTION = "sort"

    CATEGORY = category_global  # category_global是定义好的类别名称

    def sort(self, value, threshold_min, threshold_max, below_min_output, within_range_output, above_max_output):
        """
        sort 方法根据给定的数值范围对输入值进行分类。
        
        参数:
        - value (int, float, str): 输入的数值或数值字符串。
        - threshold_min (float): 最小阈值。
        - threshold_max (float): 最大阈值。
        - below_min_output (str): 低于最小阈值时的输出路径。
        - within_range_output (str): 在最小阈值和最大阈值之间的输出路径。
        - above_max_output (str): 高于最大阈值时的输出路径。
        
        返回:
        - str: 分类结果对应的输出路径。
        """
        # 将输入的字符串转换为整数
        if isinstance(value, str):
            try:
                value = int(round(value))
            except ValueError:
                raise ValueError("无法将输入的字符串转换为数值，请检查输入格式。")
        
        # 如果输入的是浮点数，将其转换为整数以进行比较
        if isinstance(value, float):
            value = int(round(value))
        
        logger.debug(f"SorterRange input value: {value}")
        result = ""
        result_output = ""

        # 根据数值范围判断分类结果
        if value < threshold_min:
            result = "min"
            result_output = below_min_output
        elif value > threshold_max:
            result = "max"
            result_output = above_max_output
        else:
            result = "pass"
            result_output = within_range_output

        # 返回分类结果
        return (result,result_output,)


class SorterRangeFLOAT:
    """
    SorterRange 类用于根据给定的数值范围对输入值进行分类。
    
    输入值被分为三类：
    - 低于最小阈值（below_min）
    - 在最小阈值和最大阈值之间（within_range）
    - 高于最大阈值（above_max）
    
    输入和输出路径是字符串形式，用于指示分类结果的输出目录。
    """

    @classmethod
    def INPUT_TYPES(s):
        """
        INPUT_TYPES 类方法定义了类的输入类型和默认值。
        
        返回一个字典，其中包含输入字段的定义。
        """
        return {
            "required": {
                "value": ("FLOAT", {"forceInput": True}),
                # 最小阈值，默认为-35.00
                "threshold_min": ("FLOAT", {"default": -35.00, "min": -9999999999, "max": 9999999999, "step": 0.01}),
                # 最大阈值，默认为35.00
                "threshold_max": ("FLOAT", {"default": 35.00, "min": -9999999999, "max": 9999999999, "step": 0.01}),
                # 低于最小阈值时的输出路径，默认为"Sorted/BelowMin/"
                "below_min_output": ("STRING", {"default":"Sorted/BelowMin/"}),
                # 在最小阈值和最大阈值之间的输出路径，默认为"Sorted/Passes/"
                "within_range_output": ("STRING", {"default":"Sorted/Passes/"}),
                # 高于最大阈值时的输出路径，默认为"Sorted/AboveMax/"
                "above_max_output": ("STRING", {"default":"Sorted/AboveMax/"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", )
    RETURN_NAMES = ("result", "result_output")

    FUNCTION = "sort"

    CATEGORY = category_global  # category_global是定义好的类别名称

    def sort(self, value, threshold_min, threshold_max, below_min_output, within_range_output, above_max_output):
        """
        sort 方法根据给定的数值范围对输入值进行分类。
        
        参数:
        - value (int, float, str): 输入的数值或数值字符串。
        - threshold_min (float): 最小阈值。
        - threshold_max (float): 最大阈值。
        - below_min_output (str): 低于最小阈值时的输出路径。
        - within_range_output (str): 在最小阈值和最大阈值之间的输出路径。
        - above_max_output (str): 高于最大阈值时的输出路径。
        
        返回:
        - str: 分类结果对应的输出路径。
        """
        # 将输入的字符串转换为浮点数
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                raise ValueError("无法将输入的字符串转换为数值，请检查输入格式。")
        
        # 如果输入的是整数，将其转换为浮点数以进行比较
        if isinstance(value, int):
            value = float(value)
        
        logger.debug(f"SorterRange input value: {value}")
        result = ""
        result_output = ""

        # 根据数值范围判断分类结果
        if value < threshold_min:
            result = "min"
            result_output = below_min_output
        elif value > threshold_max:
            result = "max"
            result_output = above_max_output
        else:
            result = "pass"
            result_output = within_range_output

        # 返回分类结果
        return (result,result_output,)


class SorterHVS:
    """
    SorterHVS 类用于根据图像的宽高比对图像进行分类。

    该类根据输入图像的宽度和高度，将其归类为水平方向、垂直方向或正方形。
    """

    @classmethod
    def INPUT_TYPES(cls):
        """
        INPUT_TYPES 类方法定义了类的输入类型和默认值。

        返回一个字典，其中包含输入字段的定义。
        """
        return {
            "required": {
                "image": ("IMAGE",),
                # 水平方向的输出路径，默认为"horizontal/"
                "Horizontal": ("STRING", {"default": "horizontal/"}),
                # 垂直方向的输出路径，默认为"vertical/"
                "Vertical": ("STRING", {"default": "vertical/"}),
                # 正方形的输出路径，默认为"square/"
                "Square": ("STRING", {"default": "square/"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("Image_sorting",)

    FUNCTION = "sort"

    OUTPUT_NODE = True

    CATEGORY = category_global  # 假设 category_global 是定义好的类别名称

    def sort(self, image, Horizontal, Vertical, Square):
        """
        sort 方法根据图像的宽高比对其进行分类。

        参数:
        - image (np.ndarray): 输入的图像数组。
        - Horizontal (str): 图像宽度大于高度时的输出路径。
        - Vertical (str): 图像高度大于宽度时的输出路径。
        - Square (str): 图像是正方形时的输出路径。

        返回:
        - str: 分类结果对应的输出路径。
        """
        # 获取图像的宽度和高度
        width, height = image.shape[1], image.shape[2]

        # 初始化分类结果
        Image_sorting = ""

        # 根据宽度和高度的关系进行分类
        if width > height:
            Image_sorting = Horizontal
        elif width < height:
            Image_sorting = Vertical
        else:
            Image_sorting = Square

        return (Image_sorting,)


import numpy as np
from .utils.common_utils import anytype
class ValsSum:
    """
    ValsSum 类用于将两个数值相加，并返回总和。

    该类主要用于处理数值的加法运算，输入值可以是字符串、整数、浮点数、数组、向量、张量等，只要符合加法运算即可。
    """

    @classmethod
    def INPUT_TYPES(cls):
        """
        INPUT_TYPES 类方法定义了类的输入类型和默认值。

        返回一个字典，其中包含输入字段的定义。
        """
        return {
            "required": {
                "val1": (anytype, {"forceInput": True}),
                "val2": (anytype, {"forceInput": True}),
            }
        }

    RETURN_TYPES = (anytype,)
    RETURN_NAMES = ("total",)
    FUNCTION = "doit"
    OUTPUT_NODE = True

    CATEGORY = category_global  # 假设 category_global 是定义好的类别名称

    def doit(self, val1, val2):
        """
        doit 方法将两个数值相加，并返回总和。

        参数:
        - val1 (str, int, float, list, tuple, np.ndarray, etc.): 第一个数值。
        - val2 (str, int, float, list, tuple, np.ndarray, etc.): 第二个数值。

        返回:
        - (str, int, float, list, tuple, np.ndarray, etc.): 总和。
        """
        logger.debug(f"val1: {val1}, val2: {val2}")

        try:
            # 检查输入是否为标量
            if isinstance(val1, (str, int, float)) and isinstance(val2, (str, int, float)):
                # 将标量转换为浮点数并相加
                total = float(val1) + float(val2)
                return (total,)

            # 尝试将输入转换为 numpy 数组
            val1 = np.array(val1)
            val2 = np.array(val2)

            # 检查形状是否相同
            if val1.shape != val2.shape:
                raise ValueError("Input shapes must be the same for element-wise addition.")

            # 进行对位相加
            total = val1 + val2

            # 如果结果是 numpy 数组，保持其形状
            if isinstance(total, np.ndarray):
                if total.ndim == 0:
                    total = total.item()

            return (total,)

        except Exception as e:
            # 如果输入不能进行加法运算，则返回错误信息
            logger.debug(f"Error: {e}")
            return ("Error: Invalid input values or unsupported operation.",)


# author: Trung0246 --->
class TautologyStr(str):
    """
    TautologyStr 类继承自 str 类，重写了不等于 (`!=`) 操作符的方法。
    
    任何实例与其它对象进行不等于比较时，总是返回 False。
    这意味着 TautologyStr 实例被认为是与任何其他对象相等的。
    """

    def __ne__(self, other):
        """
        重写不等于 (`!=`) 操作符的方法。

        参数:
        - other (object): 用于比较的对象。

        返回:
        - bool: 始终返回 False。
        """
        return False


class ByPassTypeTuple(tuple):
    """
    ByPassTypeTuple 类继承自 tuple 类，重写了获取项 (`__getitem__`) 的方法。
    
    当索引大于 0 时，始终返回第一个元素。如果该元素是字符串，则返回一个 TautologyStr 的实例。
    否则，返回原样。
    """

    def __getitem__(self, index):
        """
        重写获取项 (`__getitem__`) 的方法。

        参数:
        - index (int): 索引位置。

        返回:
        - object: 根据索引返回的元素。
        """
        if index > 0:
            index = 0  # 如果索引大于 0，则返回第一个元素
        item = super().__getitem__(index)
        if isinstance(item, str):
            return TautologyStr(item)  # 如果元素是字符串，则返回 TautologyStr 的实例
        return item
        

import cv2
import numpy as np
from .utils.image_utils import tensor_to_np, np_to_tensor

class FilterFourier:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "frequency": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "scale_factor": ("INT", {"default": 8, "min": 1, "max": 1000.0, "step": 1}),
                "filter_type": (["radial", "horizontal", "vertical"],),  # 添加滤波器类型选项

            }
        }

    RETURN_TYPES = ("IMAGE","IMAGE",)
    RETURN_NAMES = ("filtered_gray","filtered_image",)
    FUNCTION = "apply_filter"

    CATEGORY = category_global

    def apply_filter(self, image, frequency, scale_factor, filter_type):
        image_np = tensor_to_np(image)
        logger.debug("image_np shape:", image_np.shape)
        rows, cols, _ = image_np.shape
        
        # 转换为灰度图像并进行傅里叶变换滤波
        gray_image = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
        logger.debug("gray_image shape:", gray_image.shape)
        f = np.fft.fft2(gray_image)
        fshift = np.fft.fftshift(f)
        
        if filter_type == "radial":
            # 构建放射波纹滤波器掩模
            radius = int(frequency * min(rows, cols) / scale_factor)
            logger.debug("radius:", radius)
            crow, ccol = rows // 2, cols // 2
            mask = np.ones((rows, cols), np.uint8)
            mask[crow-radius:crow+radius, ccol-radius:ccol+radius] = 0
        elif filter_type == "horizontal":
            # 构建水平波纹滤波器掩模
            mask = np.ones((rows, cols), np.uint8)
            mask[:, cols // 2 - int(frequency * cols / (2 * scale_factor)):cols // 2 + int(frequency * cols / (2 * scale_factor))] = 0
        elif filter_type == "vertical":
            # 构建垂直波纹滤波器掩模
            mask = np.ones((rows, cols), np.uint8)
            mask[rows // 2 - int(frequency * rows / (2 * scale_factor)):rows // 2 + int(frequency * rows / (2 * scale_factor)), :] = 0
        
        fshift_filtered = fshift * mask
        f_ishift = np.fft.ifftshift(fshift_filtered)
        img_back = np.fft.ifft2(f_ishift)
        img_back = np.abs(img_back)
        img_back = np.clip(img_back, 0, 255).astype(np.uint8)
        logger.debug("img_back shape:", img_back.shape)
        
        # 尝试复原色彩的简化方法（保持原有变量名filtered_image）
        # 注意：此步骤仅为示意，真实色彩复原需更复杂处理
        avg_color = np.mean(image_np, axis=(0, 1))
        avg_color_rgb = [int(c) for c in avg_color[:3]]
        img_recolor = cv2.cvtColor(img_back, cv2.COLOR_GRAY2BGR)
        logger.debug("img_recolor shape:", img_recolor.shape)
        # filtered_np = np.clip(img_recolor + np.array(avg_color_rgb), 0, 255).astype(np.uint8)
        alpha = img_back.astype(float) / 255.0  # 将灰度图像归一化到0-1范围
        filtered_np = (1 - alpha)[:, :, np.newaxis] * image_np + alpha[:, :, np.newaxis] * img_recolor
        logger.debug("filtered_np shape:", filtered_np.shape)
        
        # 转换回Tensor格式
        filtered_gray = np_to_tensor(img_back)
        filtered_image = np_to_tensor(filtered_np)
        
        return (filtered_gray, filtered_image)


class FinderNearestMultiple:
    """
    FinderNearestMultiple 类用于找到给定两个整数中的较大者，并找出最接近该较大整数的指定倍数。

    该类的方法 `find_nearest_multiple` 接受两个整数和一个倍数作为参数，
    并返回最接近较大整数的指定倍数。
    """

    @classmethod
    def INPUT_TYPES(cls):
        """
        INPUT_TYPES 类方法定义了类的输入类型和默认值。

        返回一个字典，其中包含输入字段的定义。
        """
        return {
            "required": {
                "num1": ("INT", {"default": 0}),  # 第一个整数
                "num2": ("INT", {"default": 0}),  # 第二个整数
                "multiple": ("INT", {"default": 32}),  # 指定的倍数
            }
        }

    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("nearest_multiple",)

    FUNCTION = "find_nearest_multiple"

    CATEGORY = category_global  # 假设 category_global 是定义好的类别名称

    def find_nearest_multiple(self, num1, num2, multiple):
        """
        find_nearest_multiple 方法查找两个整数中的较大者，并返回最接近该较大整数的指定倍数。

        参数:
        - num1 (int): 第一个整数。
        - num2 (int): 第二个整数。
        - multiple (int): 指定的倍数。

        返回:
        - nearest_multiple (int): 最接近较大整数的指定倍数。
        """
        # 检查 multiple 是否为 0，以防除法错误
        if multiple == 0:
            logger.warning("Multiple cannot be zero. Setting multiple to 1.")
            multiple = 1
        
        # 找到较大的数
        larger_num = max(num1, num2)
        
        # 计算最接近较大数的指定倍数
        # 使用 round() 函数来四舍五入，使得结果更接近较大数
        nearest_multiple = round(larger_num / multiple) * multiple
        
        return (int(nearest_multiple), )

class CalTargetShaper:
    """
    CalTargetShaper 类用于计算图像的目标分辨率、宽度和高度。

    该类根据指定的目标大小、宽高比、是否使用阈值以及方向来计算目标图像的尺寸。
    """

    @classmethod
    def INPUT_TYPES(s):
        """
        INPUT_TYPES 类方法定义了类的输入类型和默认值。

        返回一个字典，其中包含输入字段的定义。
        """
        orientation_map = ["auto", "portrait", "landscape"]
        return {
            "required": {
                "image": ("IMAGE",),  # 输入图像
                "target_resolution_mpx": ("FLOAT", {"default": 1000000, "min": 196608, "max": 1048576, "step": 1024}),  # 目标大小（百万像素）
                "aspect_ratio": (OpsResize.RATIOS, {"default": "4:3"}),  # 宽高比
                "is_threshold": ("BOOLEAN", {"default": True}),  # 是否使用阈值
                "orientation": (orientation_map, {"default": "auto"})  # 方向
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT",)    
    RETURN_NAMES = ("Resolution", "Width", "Height")
    FUNCTION = "get"
    CATEGORY = category_global  # 假设 category_global 是定义好的类别名称

    def get(self, image, target_resolution_mpx, aspect_ratio="4:3", is_threshold=True, orientation="auto"):
        """
        get 方法根据指定的目标大小、宽高比、是否使用阈值以及方向来计算目标图像的尺寸。

        参数:
        - image (np.ndarray): 输入的图像数组。
        - target_size (float): 目标大小（百万像素）。
        - aspect_ratio (str): 宽高比，默认为 "4:3"。
        - is_threshold (bool): 是否使用阈值，默认为 True。
        - orientation (str): 方向，默认为 "auto"。

        返回:
        - Resolution (int): 目标分辨率。
        - Width (int): 目标宽度。
        - Height (int): 目标高度。
        """
        # 获取图像的宽高
        image_height, image_width = image.shape[1], image.shape[2]

        # 将 target_size 从百万像素转换为像素数
        tgt_res_px = target_resolution_mpx * 1_000_000

        # 解析宽高比
        ratio_parts = aspect_ratio.split(':')
        long_side = int(ratio_parts[0])
        short_side = int(ratio_parts[1])

        # 计算 unit_length
        unit_length = (tgt_res_px / (long_side * short_side)) ** 0.5

        if is_threshold:
            # 向下取整，并确保 unit_length 是 32 的整数倍
            unit_length = (unit_length // 32) * 32
        else:
            # 四舍五入找到最接近的 unit_length
            unit_length = round(unit_length / 32) * 32
        
        # 根据宽高比和图像的宽高关系计算目标图像的尺寸
        if orientation == "auto":
            if image_width >= image_height:
                # 宽为长边
                target_width = long_side * unit_length
                target_height = short_side * unit_length
            else:
                # 高为长边
                target_width = short_side * unit_length
                target_height = long_side * unit_length
        elif orientation == "portrait":
            # 固定按高为长边
            target_width = short_side * unit_length
            target_height = long_side * unit_length
        elif orientation == "landscape":
            # 固定按宽为长边
            target_width = long_side * unit_length
            target_height = short_side * unit_length

        target_width = int(target_width)
        target_height = int(target_height)
        return (target_width * target_height, target_width, target_height)


class CalRatioSize:
    """
    CalRatioSize 类用于根据基数、比率、倍数和是否向下取整来计算比例大小。

    该类根据提供的参数计算一个基于基数的比例大小，并根据是否需要向下取整来调整结果。
    """

    @classmethod
    def INPUT_TYPES(s):
        """
        INPUT_TYPES 类方法定义了类的输入类型和默认值。

        返回一个字典，其中包含输入字段的定义。
        """
        return {
            "required": {
                "value": ("INT", {"default": 1000000, "min": 196608, "max": 1048576, "step": 1024}),  # 基数
                "ratio": ("FLOAT", {"default": 0.18, "min": 0.01, "max": 1.00, "step": 0.01}),  # 比率
                "multiple": ("INT", {"default": 32, "min": 1, "max": 256, "step": 1}),  # 倍数
                "round_down": ("BOOLEAN", {"default": False})  # 是否向下取整
            },
        }

    RETURN_TYPES = ("INT",)    
    RETURN_NAMES = ("Ratio_Size",)
    FUNCTION = "get"
    CATEGORY = category_global  # 假设 category_global 是定义好的类别名称

    def get(self, value, ratio, multiple, round_down=False):
        """
        get 方法根据基数、比率、倍数和是否向下取整来计算比例大小。

        参数:
        - value (int): 基数。
        - ratio (float): 比率。
        - multiple (int): 倍数。
        - round_down (bool): 是否向下取整，默认为 False。

        返回:
        - Ratio_Size (int): 计算得到的比例大小。
        """
        # 计算原始的 ratio_size
        ratio_size = value * ratio

        if round_down:
            # 如果是阈值，则向下取整
            ratio_size = (ratio_size // multiple) * multiple
        else:
            # 如果不是阈值，则四舍五入
            ratio_size = round(ratio_size / multiple) * multiple

        return (int(ratio_size),)


class CalBoxSize:
    """
    CalBoxSize 类用于根据给定的边界框计算宽度、高度和分辨率。

    输入是一个包含边界框的张量，边界框为 [x1, y1, x2, y2] 的形式。
    输出是一个元组，包含宽度、高度和分辨率。
    """

    @classmethod
    def INPUT_TYPES(cls):
        """
        返回一个字典，指定该类所需的输入类型。

        返回:
            dict: 包含输入类型的字典。
        """
        return {"required": {
            "box": ("BOX", {}),  # 输入的边界框张量
        }}

    RETURN_TYPES = ("FLOAT", "FLOAT", "INT")  # 定义返回的数据类型
    RETURN_NAMES = ("width", "height", "resolution")  # 定义返回值的名字
    FUNCTION = "calculate"  # 指定执行的方法
    CATEGORY = category_global  # 定义类别（全局变量）

    def calculate(self, box):
        """
        计算边界框的宽度、高度和分辨率。

        参数:
            box (torch.Tensor): 包含边界框的张量，形状为 [n, 4]，其中 n 为边界框数量，4 分别对应 x1, y1, x2, y2。

        返回:
            tuple: 包含宽度、高度和分辨率的元组。
        """
        # 将输入张量转换为 numpy 数组以便处理
        box_array = box.numpy()

        # 确保 box_array 至少是二维的
        if box_array.ndim == 1:
            box_array = box_array[np.newaxis, :]

        # 计算宽度和高度
        widths = box_array[:, 2] - box_array[:, 0]
        heights = box_array[:, 3] - box_array[:, 1]

        # 计算分辨率（假设为正方形，即宽度和高度相等的情况下的分辨率）
        resolutions = np.round(widths * heights).astype(int)

        # 返回宽度、高度和分辨率的元组
        return (widths, heights, resolutions)