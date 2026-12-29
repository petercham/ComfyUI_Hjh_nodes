import numpy as np
import torch

from typing import  Callable, List, Optional, Tuple, Union
from numba import jit, prange

from ..operations.box import OpsBox, contain_box_by_pan_box
from ..operations.coord import OpsCoord
from ..operations.shape import OpsShape
from ..utils.common_utils import OpsResize, OpsType, OpsVisionFormat
from ..utils.image_utils import organization_image_list
from ..utils.mask_utils import OpsMask
from ..utils.line_utils import get_segment_info
from ..util_nodes import FitStraightEdge
from ..utils.logger import logger


# 启用Numba内存池（减少内存分配开销）
# from numba.cuda import close, deallocations
# set_memory_pool(max_size=32*1024*1024)  # 32MB

# 预热函数（首次调用时触发JIT编译）
def warmup():
    dummy_mask = torch.zeros((1, 512, 512), dtype=torch.float32)
    dummy_box = torch.tensor([[100, 100, 200, 200]], dtype=torch.float32)
    gold_segm_alg(0.5, dummy_mask, dummy_box, dummy_box[:, :2], 10000, (256, 256), dummy_box[:, :2])

from numba import types
from numba.extending import overload
import time


# 核心计算部分用Numba JIT加速（启用并行和缓存）
@jit(nopython=True, parallel=True, cache=True)
def gold_segm_alg(
    # 算法核心参数
    bias: np.float32,
    max_iter: int,
    s_low: np.float32,
    s_high: np.float32,
    # 源数据及目标参数
    integral: np.ndarray,
    shot_scale: np.float32,
    cover_align_coord: np.ndarray,  # (1,2) float32
    cover_sub_h: np.float32,
    cover_sub_w: np.float32,
    sub_mass: np.ndarray,           # (1,2) float32
    mask_h: int,
    mask_w: int,
    dst_h: int,
    dst_w: int,
) -> Tuple[float, Tuple[int, int], np.ndarray, np.ndarray, np.ndarray]:
    # 初始化计时器（使用 perf_counter 更高精度）
    # total_start = time.perf_counter()
    print(np.array([0]))  # 输出初始标记 [0]

    # --- 强制转换所有可能为 Python 标量的参数 ---
    bias = np.float32(bias)
    s_low = np.float32(s_low)
    s_high = np.float32(s_high)
    cover_sub_h = np.float32(cover_sub_h)
    cover_sub_w = np.float32(cover_sub_w)
    shot_scale = np.float32(shot_scale)
    mask_h = np.int64(mask_h)
    mask_w = np.int64(mask_w)
    dst_h = np.int64(dst_h)
    dst_w = np.int64(dst_w)

    # 初始化参数
    golden_ratio = np.float32(0.618)
    match_error = np.float32(1e9)
    match_scale = np.float32(1e9)
    match_ratio = np.float32(s_high)
    match_shape = (0, 0)
    crop_box = np.zeros((1, 4), dtype=np.float32)
    match_crop_box = np.zeros((1, 4), dtype=np.int32)
    match_paste_box = np.zeros((1, 4), dtype=np.int32)

    integral_h, integral_w = integral.shape

    for iter_num in range(max_iter):
        # iter_start = time.perf_counter()
        print(np.int16([iter_num + 1]))  # 输出迭代开始标记 [1, iter_num+1]

        delta = s_high - s_low
        s_values = np.array([
            s_high - golden_ratio * delta,
            s_low + golden_ratio * delta
        ], dtype=np.float32)

        curr_scales = np.zeros(2, dtype=np.float32)  # 新增：存储每个迭代的 curr_scale
        errors = np.full(2, np.inf, dtype=np.float32)
        ratios = np.zeros(2, dtype=np.float32)
        shapes = np.zeros((2, 2), dtype=np.int64)
        crop_boxes = np.zeros((2, 4), dtype=np.int32)
        paste_boxes = np.zeros((2, 4), dtype=np.int32)

        for i in prange(2):
            # --- 每个线程的局部变量 ---
            s = s_values[i]
            scaled_h = cover_sub_h * s
            scaled_w = cover_sub_w * s
            current_align = cover_align_coord * s  # (1,2) float32

            # --- 源坐标系边界框计算 ---
            src_xyxy = _get_box_by_coord_align(
                scaled_h, scaled_w,
                current_align,
                sub_mass  # (1,2) float32
            )  # 返回 (1,4) float32

            # 边界截断
            src_xyxy = _box_within_shape(
                src_xyxy,  # 直接传递 (1,4) 数组
                mask_h,
                mask_w
            )
            # 检查不同 s 值是否生成不同的坐标
            # print(f"s={s}, src_xyxy={src_xyxy}")

            # 提取坐标并转换为整数
            x1_src = int(np.round(src_xyxy[0, 0].item()))
            y1_src = int(np.round(src_xyxy[0, 1].item()))
            x2_src = int(np.round(src_xyxy[0, 2].item()))
            y2_src = int(np.round(src_xyxy[0, 3].item()))

            # --- 目标坐标系边界框计算 ---
            dst_xyxy = _get_box_by_coord_align(
                mask_h, mask_w,
                sub_mass,
                current_align
            )  # 返回 (1,4) float32

            dst_xyxy = _box_within_shape(
                dst_xyxy,
                scaled_h,
                scaled_w
            )

            # --- 积分图区域计算 ---
            valid_area = np.float32(0)
            if x2_src > x1_src and y2_src > y1_src:
                x1 = max(0, min(x1_src, integral_w - 1))
                y1 = max(0, min(y1_src, integral_h - 1))
                x2 = max(0, min(x2_src, integral_w - 1))
                y2 = max(0, min(y2_src, integral_h - 1))
                a = integral[y1, x1] if y1 >= 0 and x1 >= 0 else 0
                b = integral[y1, x2] if y1 >= 0 else 0
                c = integral[y2, x1] if x1 >= 0 else 0
                d = integral[y2, x2]
                valid_area = np.float32((d - b - c + a).item())  # 强制转换为标量

            # 误差计算（显式标量化）
            scaled_area = np.float32(scaled_h * scaled_w)
            curr_scale = np.float32(valid_area / scaled_area)
            diff = curr_scale - shot_scale
            error = np.abs(diff)  # 结果为 np.float32 标量

            # --- 赋值（标量 → 标量）---
            curr_scales[i] = curr_scale  # 保存到数组中
            errors[i] = error  # 正确：error 是标量
            ratios[i] = 1.0 / s
            shapes[i] = (
                np.int64(np.round(mask_h / s)),
                np.int64(np.round(mask_w / s))
            )
            crop_boxes[i] = np.array([x1_src, y1_src, x2_src, y2_src], dtype=np.int32)

            # 目标框缩放
            dst_xyxy_scaled = dst_xyxy.astype(np.float32) * (dst_h / scaled_h)
            paste_boxes[i] = np.round(dst_xyxy_scaled).astype(np.int32)

        # 输出迭代耗时（强制转换为 float32 数组）
        # iter_duration = time.perf_counter() - iter_start
        # print(np.array([2, iter_num + 1], dtype=np.float32))  # 迭代结束标记
        # print(np.array([iter_duration], dtype=np.float32))      # 耗时数值

        # --- 更新最优解 ---
        best_idx = 0 if errors[0] < errors[1] else 1
        if errors[best_idx] < match_error:
            match_scale = curr_scales[best_idx]  # 关键修复：通过索引获取对应值
            match_error = errors[best_idx]
            match_ratio = ratios[best_idx]
            match_shape = (shapes[best_idx][0], shapes[best_idx][1])

            # 显式转换数据类型并保持二维
            crop_box = crop_boxes[best_idx].astype(np.float32).reshape(1, 4)  # 关键修复
            match_crop_box = np.round(crop_box / s_values[best_idx]).astype(np.int32)

            # 粘贴框直接取最优值
            match_paste_box = paste_boxes[best_idx:best_idx+1]

            # 提前终止条件
            scaled_area = (cover_sub_h * s_values[best_idx]) * (cover_sub_w * s_values[best_idx])
            if match_error <= bias:
                # print(np.array([3]))  # 提前终止标记
                break
        # 动态缩小搜索区间
        if best_idx == 0:
            s_high = s_values[1]  # 保留左区间
        else:
            s_low = s_values[0]  # 保留右区间

    # --- 归一化计算 ---
    # 修正归一化分母
    denominator = np.array(
        [mask_w - 1, mask_h - 1, mask_w - 1, mask_h - 1],  # 修改这里
        dtype=np.float32
    ).reshape(1, 4)
    norm_crop_box = crop_box / denominator

    # 总耗时
    # total_duration = time.perf_counter() - total_start
    # print(np.array([4]))                   # 结束标记
    # print(np.array([total_duration], dtype=np.float32))

    return match_scale, match_ratio, match_shape, match_crop_box, norm_crop_box, match_paste_box

@jit(nopython=True, cache=True)
def _get_box_by_coord_align(
    dst_h: float,
    dst_w: float,
    dst_coord: np.ndarray,  # (2,) or (b, 2) float32
    ref_coord: np.ndarray,  # (2,) or (b, 2) float32
    dtype: np.dtype = np.float32    # 运算精度参数
) -> np.ndarray:
    """根据坐标对齐，计算目标图像和源图像的坐标变换关系"""
    # 强制转换输入类型，并 shape -1 转为 box 右侧坐标值
    dst_h = dtype(dst_h - 1)
    dst_w = dtype(dst_w - 1)
    dst_coord = dst_coord.astype(dtype)
    ref_coord = ref_coord.astype(dtype)
    # 确保输入始终是二维数组（统一批量处理）
    if dst_coord.ndim == 1:
        dst_coord = dst_coord.reshape(1, -1)
    if ref_coord.ndim == 1:
        ref_coord = ref_coord.reshape(1, -1)
    
    offset = np.array([dst_w/2, dst_h/2], dtype=dtype) - dst_coord
    new_center = ref_coord + offset
    
    x1 = new_center[:, 0] - dst_w/2
    y1 = new_center[:, 1] - dst_h/2
    x2 = new_center[:, 0] + dst_w/2
    y2 = new_center[:, 1] + dst_h/2
    
    # 按列堆叠成 (batch_size, 4)
    return np.column_stack((x1, y1, x2, y2)).astype(dtype)

@jit(nopython=True, cache=True)
def _box_within_shape(
    boxes: np.ndarray,
    max_h: float,
    max_w: float,
    dtype: np.dtype = np.float32,  # 运算精度参数
) -> np.ndarray:
    # 强制转换输入类型（防御性编程）
    boxes = boxes.astype(dtype)
    max_h = dtype(max_h)
    max_w = dtype(max_w)
    
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)
    
    clipped = np.empty_like(boxes, dtype=dtype)
    clipped[:, 0] = np.maximum(boxes[:, 0], dtype(0))
    clipped[:, 1] = np.maximum(boxes[:, 1], dtype(0))
    clipped[:, 2] = np.minimum(boxes[:, 2], max_w - 1)
    clipped[:, 3] = np.minimum(boxes[:, 3], max_h - 1)
    
    return clipped.reshape(boxes.shape)

""" 用于在初始化构图实例时，一次性计算目标图像坐标系的所有构图关键点，并按指定模式进行提取 """
import numpy as np
from numba import jit, prange
from typing import Dict, Tuple, Optional
import threading
import time

class VisionCompositionKeypoints:
    # 类属性缓存所有归一化关键点 {mode_index: keypoints}
    _NORM_CACHE: Dict[int, np.ndarray] = {}
    _initialized = False  # 预计算完成标志
    _lock = threading.RLock()  # 修改为可重入锁

    # 用于将允许出现的多种习惯描述，映射到 NORM_MODES 的索引号
    MODE_INDEX_MAP = {
        # 模式词汇映射(实际使用的映射部分，确保没有连接符并且都是小写)
        "auto": 0, "all": 0, "a": 0,
        "center": 2, "centre": 2, "central": 2, "cc": 2, "cen": 2, "ce": 2, "c": 2,
        "edgefitting": 4, "closetoedge": 4, "edge": 4, "efc": 4, "ef": 4, "e": 4,
        "goldenratio": 6, "goldensection": 6, "golden": 6, "grc": 6, "gsc": 6, "gr": 6, "gs": 6, "g": 6,
        "ruleofthirds": 8, "thirdsrule": 8, "thirds": 8, "rotc": 8, "rtc": 8, "rt": 8, "th": 8, "t": 8,

        # 带 base 的模式词汇映射(实际解析中没有用到以下，只用做可能的别称的示例参考，所以不对所有可能的简写进行映射)
        "base_auto": 1, "base_all": 1,
        "base_center": 3, "base_centre": 3, "base_central": 3, 
        "base_fit_to_edge": 5, "base_edge_fitting": 5, "base_edge": 5, 
        "base_golden_ratio": 7, "base_golden_section": 7, "base_golden": 7, 
        "base_rule_of_thirds": 9, "base_thirds_rule": 9, "base_thirds": 9, 
        }

    NORM_MODES = ["all", "base_all", "center", "base_center", "edge", "base_edge", "golden", "base_golden", 
                "thirds", "base_thirds"]  # 总共10种模式，对应 MODE_IINDEX_MAPPING 的索引

    def __init__(self):
        print(f"🟢 进入 {self.__class__.__name__} 初始化")
        if not self._initialized:
            print("🔍 检测到未初始化，尝试直接触发预计算...")
            self._init_norm_composition_keypoints()  # 临时移除锁，强制触发
        
        super().__init__() if hasattr(super(), '__init__') else None

    @classmethod
    def _init_norm_composition_keypoints(cls):
        print("\n🔥 预计算入口触发！")  # 强制输出
        if cls._initialized:
            return
        
        # with VisionCompositionKeypoints._lock:
        #     if VisionCompositionKeypoints._initialized:
        #        return
            
        print("🚀 全局预计算开始")
        try:
            for mode_index in range(len(cls.NORM_MODES)):
                print(f"⏳ 处理模式 {mode_index}...")
                kps = cls._calc_composition_keypoints_np(1.0, 1.0, mode_index)
                cls._NORM_CACHE[mode_index] = kps
            print("✅ 全局预计算完成")
            cls._initialized = True  # 设置初始化标志
        except Exception as e:
            print(f"💥 预计算失败: {str(e)}")
            raise

    @staticmethod
    def _calc_composition_keypoints_np(w: float, h: float, mode_index: int) -> np.ndarray:
        """纯NumPy实现的核心算法"""
        print(f"🔧 进入计算方法 mode_index={mode_index}")
        
        # 边界校验
        if mode_index < 0 or mode_index >= len(VisionCompositionKeypoints.NORM_MODES):
            raise ValueError(f"非法模式索引: {mode_index} (最大允许值: {len(VisionCompositionKeypoints.NORM_MODES)-1})")
        
        try:
            # 预生成坐标集（向量化计算）
            x_coords = [
                np.array([w/2]),              # center
                np.array([0, w]),             # edge
                np.array([w/2.618, w/1.618]), # golden
                np.array([w/3, 2*w/3]),       # thirds
            ]
            y_coords = [
                np.array([h/2]),              # center
                np.array([0, h]),             # edge
                np.array([h/2.618, h/1.618]), # golden
                np.array([h/3, 2*h/3]),       # thirds
            ]

            # 新增边界检查
            if mode_index < 0 or mode_index >= 10:
                raise ValueError(f"Invalid mode_index: {mode_index}")

            # 模式分发逻辑
            if mode_index == 1:  # base_all
                logger.debug("Calculation by mode: base_all")
                parts = [np.array(np.meshgrid(x, y)).T.reshape(-1,2) 
                        for x, y in zip(x_coords, y_coords)]
                combined = np.vstack(parts)
            elif mode_index % 2 != 0:  # base模式
                logger.debug(f"Calculation by mode: {VisionCompositionKeypoints.NORM_MODES[mode_index]}")
                rule_idx = (mode_index - 3) // 2
                x, y = x_coords[rule_idx], y_coords[rule_idx]
                combined = np.array(np.meshgrid(x, y)).T.reshape(-1,2)
            else:
                x_all = np.concatenate(x_coords)
                y_all = np.concatenate(y_coords)
                
                if mode_index == 0:  # all模式
                    logger.debug("Calculation by mode: all")
                    combined = np.array(np.meshgrid(x_all, y_all)).T.reshape(-1,2)
                else:  # extension模式
                    logger.debug(f"Calculation by mode: {VisionCompositionKeypoints.NORM_MODES[mode_index]}")
                    rule_idx = (mode_index - 2) // 2
                    x_curr = x_coords[rule_idx]
                    y_curr = y_coords[rule_idx]
                    
                    part1 = np.array(np.meshgrid(x_curr, y_all)).T.reshape(-1,2)
                    part2 = np.array(np.meshgrid(x_all, y_curr)).T.reshape(-1,2)
                    combined = np.vstack((part1, part2))

            # 去重排序
            print(f"🆗 模式 {mode_index} 计算完成")
            return np.unique(combined.round(6), axis=0)  # 六位小数去重
        except Exception as e:
            print(f"❌ 计算崩溃: {str(e)}")
            raise

    @classmethod
    def _parse_mode_index(cls, mode: str) -> int:
        """模式编码解析（优化版）"""
        mode_lower = mode.lower().replace("_", "").replace("-", "").replace(" ", "")
        
        # 处理base模式
        is_base = False
        if mode_lower.startswith("base"):
            is_base = True
            mode_lower = mode_lower[4:]
        elif mode_lower.startswith("b"):
            is_base = True
            mode_lower = mode_lower[1:]
        
        # 查找基础编码
        extend_mode = None
        for k, v in cls.MODE_INDEX_MAP.items():
            if k == mode_lower or (len(k)>1 and k.startswith(mode_lower)):
                extend_mode = v
                break
        
        if extend_mode is None:
            raise ValueError(f"Invalid mode: {mode}")
        
        parsed_mode = extend_mode + 1 if is_base else extend_mode
        logger.debug(f"mode: {mode} -> {mode_lower} -> parsed: {parsed_mode}")
        return parsed_mode

    @classmethod
    def get_kps(cls, 
                dst_shape: Union[Tuple[int, int],Tuple[int, int, int]], 
                mode: str = "golden",
                dtype=np.float32) -> Union[np.ndarray, torch.Tensor]:
        """添加类型转换和异常处理"""
        # 形状验证
        if not (isinstance(dst_shape, tuple) and len(dst_shape)==2):
            raise ValueError("dst_shape must be (h, w) tuple")
        
        # 模式解析
        mode_index = cls._parse_mode_index(mode)
        #logger.debug(f"{cls.__name__} get_kps mode_index: {mode_index}")

        # 等待预计算完成
        # 实时追踪等待过程
        timeout = 5.0
        start_time = time.time()
        while not cls._initialized:
            elapsed = time.time() - start_time
            print(f"⏱ 已等待 {elapsed:.1f} 秒，当前缓存大小: {len(cls._NORM_CACHE)}")
            
            if elapsed > timeout:
                print("💣 超时！最后尝试强制初始化...")
                cls._init_norm_composition_keypoints()
                if not cls._initialized:
                    raise TimeoutError("即使强制初始化也失败，请检查计算逻辑")
            
            time.sleep(1.0)  # 降低CPU占用

        # 获取并转换数据
        #logger.debug(f"{cls.__name__}._NORM_CACHE: {cls._NORM_CACHE}")
        norm_kps = VisionCompositionKeypoints._NORM_CACHE[mode_index]
        if dst_shape == (1, 1):
            return OpsType.convert(norm_kps, dtype)
        else:
            denorm_kps = OpsCoord.denorm(norm_kps, dst_shape)
            return OpsType.convert(denorm_kps, dtype)


from ..predict.face_align import get_face_center, get_feature_dict
class VisionComposition(VisionCompositionKeypoints):
    # 景别：对应到画面占比的比例值
    SHOT_SCALE_MAP = {
        "closeup": 0.75, "close": 0.75, "cu": 0.75,  # 特写
        "mediumcloseup": 0.618, "mediumclose": 0.618, "mcu": 0.618,  # 近景
        "medium": 0.5, "ms": 0.5,  # 中景
        "mediumlong": 0.382, "mls": 0.382,  # 中远景
        "long": 0.25, "ls": 0.25,  # 远景
        "extremelong": 0.10, "extreme": 0.10, "els": 0.10,  # 极远景
        }
    
    SHOT_SCALE_RANGE = {
        "closeup": (0.8, 1.0), "close": (0.8, 1.0), "cu": (0.8, 1.0),  # 特写
        "mediumcloseup": (0.6, 0.8), "mediumclose": (0.6, 0.8), "mcu": (0.6, 0.8),  # 近景
        "medium": (0.4, 0.6), "ms": (0.4, 0.6),  # 中景
        "mediumlong": (0.25, 0.4), "mls": (0.25, 0.4),  # 中远景
        "long": (0.1, 0.25), "ls": (0.1, 0.25),  # 远景
        "extremelong": (0.0, 0.1), "extreme": (0.0, 0.1), "els": (0.0, 0.1),  # 极远景
        }

    # 策略：对应到策略编码
    STRATEGY_CODE = {
        "contain_full_subject": 0, "contain": 0,  # 包含完整主体
        "cover_target_image": 1, "cover": 1,  # 覆盖目标图
        "retain_full_face": 2, "face": 2,  # 包含完整人脸
        "keep_face_layout": 3, "keep": 3,  # 保持原图布局及完整人脸（实际是用原图定义景别，与策略 retain_full_face 的组合）
        }

    # 以下属性用于快速构建可选列表
    ABBR_SHOTS = ["CU", "MCU", "MS", "MLS", "LS", "ELS"]
    NORM_SHOTS = ["Close-up", "Medium-close", "Medium shot", "Medium long", "Long shot", "Extreme long"]
    ABBR_STRATEGIES = ["Cover", "Contain", "Face", "Keep"]
    NORM_STRATEGIES = ["cover_target_image", "contain_full_subject", "retain_full_face", "keep_source_layout", "depends_on_shot_scale"]
    def __init__(self):
        print(f"🔵 进入 VisionComposition 初始化")
        super().__init__()  # 必须显式调用

        self.name = "VisionComposition"
        self.get_kps = VisionCompositionKeypoints.get_kps

    @classmethod
    def _parse_shot_scale(cls, shot_scale: str) -> float:
        """解析方向参数"""
        if shot_scale is None:
            return 0.618
        # 小写化并去除_,-,空格,"shot"
        shot_scale = shot_scale.lower().replace("-", "").replace(" ", "").replace("shot", "")
        if shot_scale in cls.SHOT_SCALE_MAP:
            return cls.SHOT_SCALE_MAP[shot_scale]
        try:
            val = float(shot_scale)
            if 0 <= val <= 1:
                return val
        except ValueError:
            pass
        raise ValueError(f"Invalid shot_scale: {shot_scale}")

    @classmethod
    def _parse_strategy_code(cls, strategy: str) -> int:
        """解析策略参数"""
        if strategy is None:
            return 2  # 默认策略为 contain
        strategy = strategy.lower()
        if strategy in cls.STRATEGY_CODE:
            return cls.STRATEGY_CODE[strategy]
        try:
            val = int(strategy)
            if 0 <= val <= max(cls.STRATEGY_CODE.values()):
                return val
        except ValueError:
            pass
        raise ValueError(f"Invalid strategy: {strategy}")

    """ 步骤一：准备基础数据 """
    @classmethod
    def _prepare(self, images: List[torch.Tensor], masks: List[torch.Tensor], 
                 megapixels: float, aspect_ratio: Union[str,float], 
                 composition_mode: str, 
                 orientation: Optional[str] = None, max_pre_side_length: int = 4096) -> \
                Tuple[List[torch.Tensor], List[torch.Tensor], List[Tuple[int, int]], Tuple[int, int], float, int, int]:
        """封装步骤1的基础数据准备"""
        # 组织图像列表
        single_images, single_masks, single_shapes, min_shape, max_shape = organization_image_list(*images, mean_threshold=None)

        # 动态替换掩码
        for i, mask in enumerate(masks):
            if mask is not None and i < len(single_masks):
                single_masks[i] = mask

        # 将目标分辨率百万像素转换为实际像素数的目标分辨率
        dst_resolution = int(megapixels * 1e6)

        # 计算列表中所有图像的最大交集分辨率
        min_resolution = min_shape[0] * min_shape[1]

        # 计算预处理分辨率
        pre_resolution = min(4 * dst_resolution, min_resolution, max_pre_side_length ** 2)

        # 计算目标形状高宽元组
        logger.debug(f"dst_resolution: {dst_resolution}, aspect_ratio: {aspect_ratio}, min_shape: {min_shape}, orientation: {orientation}")
        dst_h, dst_w = OpsShape.by_res_ratio(
            resolution=dst_resolution, aspect_ratio=aspect_ratio, ref_shape=min_shape, orientation=orientation, unit=32
        )
        logger.debug(f"dst_h: {dst_h}, dst_w: {dst_w}")

        # 计算目标形状高宽比
        wh_ratio = dst_w / dst_h

        # 获取指定模式的归一化构图点集
        norm_mode_kps = self.get_kps((1, 1), composition_mode, dtype=torch.float32)
        logger.debug(f"VC._prepare: single_images.shape: {len(single_images)}, single_masks.shape: {len(single_masks)}, single_shapes: {single_shapes}, dst_shape: {dst_h, dst_w}, wh_ratio: {wh_ratio}, pre_resolution: {pre_resolution}, min_resolution: {min_resolution}, norm_mode_kps: {norm_mode_kps}")
        return (single_images,
                single_masks,
                single_shapes,
                (dst_h, dst_w),
                wh_ratio,
                pre_resolution,
                min_shape,
                max_shape,
                norm_mode_kps)

    """ 步骤二：预处理图像 """
    def pre_process(self, image: torch.Tensor, shape: Tuple[int, int], pre_resolution: Optional[int] = None, pre_shape: Optional[Tuple[int, int]] = None) -> Tuple[torch.Tensor, int, int]:
        """
        检查预处理形状，返回预处理后的图像和形状。
        参数:
        image: 输入图像，形状为 (1, 3, h, w) 的张量。
        shape: 输入图像的原始形状，形状为 (h, w) 的元组。
        pre_resolution: 预处理图像的目标分辨率，用于直接按分辨率计算缩放后的形状。
        pre_shape: 预处理图像的形状，用于与输入图像的形状比较后确认预处理形状。
        返回:

        """
        if pre_resolution is None and pre_shape is None:
            raise ValueError("pre_resolution or pre_shape must be provided.")

        img_h, img_w = shape  # (h, w)

        # 如果提供了期待的预处理形状，则使用该形状，否则使用预处理分辨率计算形状
        pre_h, pre_w = OpsShape.by_res_ratio(pre_resolution, ref_shape=shape) if pre_shape is None else pre_shape
        if pre_h > img_h:
            logger.warning(f"VC.pre_process output: pre_h ({pre_h}) is larger than img_h ({img_h}), using img_h instead. pre_image shape: {image.shape}, pre_h: {pre_h}, pre_w: {pre_w}")
            return image, img_h, img_w
        else:
            pre_img = OpsResize.crop_topleft(image, pre_w, pre_h)
            logger.debug(f"VC.pre_process output: pre_image shape: {pre_img.shape}, pre_h: {pre_h}, pre_w: {pre_w}")
            return pre_img, pre_h, pre_w

    """ 步骤三：获取主体掩码相关数据 """
    def _get_sub_data(self, pre_img: torch.Tensor, seg_model, seg_func: Callable, mask: Optional[torch.Tensor]=None, raw_shape: Optional[Tuple[int, int]]=None,
                      pre_mask: Optional[torch.Tensor]=None, pre_mask_prefetched: bool=False) \
        -> Tuple[torch.Tensor, torch.Tensor, int, int, int]:
        """封装获取主体掩码逻辑

        旁路参数（B5 批量分发）：预取阶段已按 ``(pre_h, pre_w)`` 分组完成
        ``seg_func`` 调用并按原索引散回时，传入 ``pre_mask_prefetched=True``
        与散回的 ``pre_mask``（batch-1 形制 ``(1, pre_h, pre_w)``），本函数
        跳过 ``seg_func`` 调用，``sub_box/sub_w/sub_h/sub_area`` 派生逐字不动。
        注意：HEAD 行为保真——``raw_mask`` 匹配分支不赋值（优先分支实为死
        代码，审计 B1 裁定禁顺手修复），未命中旁路时行为与 HEAD 逐字一致。
        """
        # 校验当前图像的配套掩码
        raw_mask = None
        if mask is not None:
            mask_h, mask_w = mask.shape[1], mask.shape[2]
            img_h, img_w = raw_shape[0], raw_shape[1]
            if mask_h != img_h or mask_w != img_w:
                logger.warning(f"Mask shape {mask_h}x{mask_w} does not match image shape {img_h}x{img_w}")
                raw_mask = None

        # 已经传入的配套掩码时，调整成与预处理图像相同尺寸
        pre_h, pre_w = pre_img.shape[1], pre_img.shape[2]
        sub_mask = None if raw_mask is None else OpsResize.crop_center(raw_mask, pre_w, pre_h)

        # 没有配套的主体掩码时，使用模型分割
        if pre_mask_prefetched:
            sub_mask = pre_mask
        elif sub_mask is None:
            pre_img = pre_img if isinstance(pre_img, torch.Tensor) else OpsVisionFormat.image(pre_img, "bchw", "")
            _, sub_mask = seg_func(seg_model, pre_img)

        # 根据主体掩码获取主体边界框，及其宽高标量
        sub_box = OpsMask.nonzero_box(sub_mask)  # (1, 4) 形状 float32 型 tensor
        sub_w, sub_h = int((sub_box[:,2] - sub_box[:,0]).item()), int((sub_box[:,3] - sub_box[:,1]).item())  # 浮点数

        # 计算主体掩码的非零像素点数量，并转换为标量
        sub_area = torch.sum(sub_mask).item()

        logger.debug(f"VC._get_sub_data output: sub_mask shape: {sub_mask.shape}, sub_box: {sub_box}, sub_w: {sub_w}, sub_h: {sub_h}, sub_area: {sub_area}")
        return sub_mask, sub_box, sub_w, sub_h, sub_area

    def _predict_visual_center(self, pre_img: torch.Tensor, sub_mask: torch.Tensor, face_det_func: Optional[Callable] = None) -> torch.Tensor:
            sub_mass = None
            face_box = None
            norm_face_box = None
            face_kps = None
            if face_det_func is not None:
                result = face_det_func(pre_img, threshold=0.5, sort="confarea")
                logger.warning(f"VC._predict_visual_center: face_det_func result: {result}")
                if result:
                    face_box = result[0]["bbox"]
                    face_kps = result[0]["kps"]
                    face_box, face_kps = OpsType.unify_inputs(face_box, face_kps, dtype=torch.float32, ndim=1, device=pre_img.device)
            logger.debug(f"VC._predict_visual_center: face_box: {face_box}, face_kps: {face_kps}")
            sub_mass = get_face_center(face_kps) if face_box is not None else sub_mass
            
            if sub_mass is None and sub_mask is not None:
               sub_mass = OpsMask.mass_center(sub_mask, dtype=torch.float32) if torch.any(sub_mask) else sub_mass

            if face_box is not None:
                norm_face_box = OpsBox.norm(face_box, pre_img.shape[1:3], dtype=torch.float32)

            logger.debug(f"VC._predict_visual_center output: sub_mass: {sub_mass}, face_box: {face_box}, norm_face_box: {norm_face_box}")
            return sub_mass, norm_face_box

    @staticmethod
    def _binarize_score_for_edgefit(edges_score: torch.Tensor, edge_fit_threshold: float=None) -> torch.Tensor:
        """封装边缘评分计算逻辑"""
        # 强制将边缘评分张量转换为 2D
        if edges_score.ndim == 1:
            edges_score = edges_score[None, :]
        """ 务必提前转换好 左上右下 的顺序 """
        left, top, right, bottom = edges_score[:, 0], edges_score[:, 1], edges_score[:, 2], edges_score[:, 3]

        # 贴边分数截取小数点后3位，并转换为 torch 张量
        threshold = edge_fit_threshold if edge_fit_threshold is not None else torch.tensor([0.5])
        fit_score = torch.tensor(round(threshold, 3), dtype=edges_score.dtype, device=edges_score.device) \
                    if isinstance(threshold, float) else threshold

        # 垂直方向调整
        if top > fit_score or bottom > fit_score:
            if abs(top - bottom) < 0.1:
                top, bottom = 0, 0
            else:
                min(top, bottom).mul_(0)  # 把较小的值乘以0

        # 水平方向调整
        if right > fit_score or left > fit_score:
            if abs(right - left) < 0.1:
                right, left = 0, 0
            else:
                min(right, left).mul_(0)

        adj_edges_score = torch.zeros_like(edges_score)
        adj_edges_score[:, 0] = left
        adj_edges_score[:, 1] = top
        adj_edges_score[:, 2] = right
        adj_edges_score[:, 3] = bottom
        logger.debug(f"VC._binarize_score_for_edgefit: adj_edges_score: {adj_edges_score} from edges_score: {edges_score}, fit_score: {fit_score}")

        # 将 adj_edges_score 转换为 bool 类型
        binary_edges_score = adj_edges_score.bool()
        logger.info(f"VC._binarize_score_for_edgefit output: binary_edges_score: {binary_edges_score}")
        return binary_edges_score
    
    def _coord_pan_by_box_score(self, coord: torch.Tensor, box: Union[torch.Tensor, Tuple[int, ...]], score: torch.Tensor, edge_fit_threshold=None):
        """ 根据边线评分调整 coord，使 coord 与 box/shape 的对应边贴合 """
        # 强制把 coord 调整到 2D tensor
        cdim = coord.dim()
        if cdim == 1:
            coord_2d = coord[None, :]
        else:
            coord_2d = coord

        # 如果 box 是 tuple 类型，将其转换为 box 数据规范的 2D tensor
        if isinstance(box, tuple):
            # 检查是否符合 shape 的合法性（校验支持 d, h, w 和 h, w），合法则返回 shape 长度，否则会抛出异常
            _ = OpsShape.validate(box)
            # 如果符合 shape 的合法性，仅支持 h, w
            if cdim == 2:
                box = torch.tensor([0, 0, box[-2], box[-1]])  # 兼容 d, h, w 和 h, w
        # 强制把 box 转换为 2D tensor
        bdim = box.dim()
        if bdim == 1:
            box_2d = box[None, :]
        else:
            box_2d = box
        logger.debug(f"VC._coord_pan_by_box_score. box_2d: {box_2d}, coord_2d: {coord_2d}")

        # 计算 coord 与 box 各边的距离，并组装成 (1, 4) 2D tensor
        distance = torch.zeros_like(box_2d)
        distance[:, 0] = box_2d[:, 0] - coord_2d[:, 0]
        distance[:, 1] = box_2d[:, 1] - coord_2d[:, 1]
        distance[:, 2] = box_2d[:, 2] - coord_2d[:, 0]
        distance[:, 3] = box_2d[:, 3] - coord_2d[:, 1]

        # 如果 score 不是 bool 类型，调用 _binarize_score_for_edgefit 方法
        if score.dtype != torch.bool:
            score = self._binarize_score_for_edgefit(score, edge_fit_threshold)

        # 根据二值化边线评分调整距离有效性后，再拆解 (left, top, right, bottom) 为负向和正向 2个 (x, y) 的偏移值
        valid_distance = distance * score  # (1, 4) 确保都是 left, top, right, bottom 顺序
        logger.debug(f"VC._coord_pan_by_box_score. valid_distance: {valid_distance} from distance: {distance} * score: {score}")
        neg_offset = valid_distance[:, :2]  # (1, 2)
        pos_offset = valid_distance[:, 2:]  # (1, 2)

        # 根据偏移值调整 coord
        panned_coord = coord_2d + neg_offset + pos_offset
        if cdim == 1:
            panned_coord = panned_coord[0, :]  # (2,) 形状与 coord 对齐
        logger.debug(f"VC._coord_pan_by_box_score output. panned_coord: {panned_coord} from coord_2d: {coord_2d} + neg_offset: {neg_offset} + pos_offset: {pos_offset}")

        return panned_coord

    # 步骤 3 主方法
    def process_subject(self, pre_img, norm_mode_kps, seg_model, seg_func, mask, img_shape,
                            face_det_func, face_box_scale,
                            pre_mask=None, pre_mask_prefetched=False):
        """ 步骤 3：处理主体掩码、视觉重心

        旁路参数（B5 批量分发）：预取阶段已分组散回时传入 ``pre_mask`` /
        ``pre_mask_prefetched=True``，透传至 ``_get_sub_data`` 跳过 ``seg_func``；
        其余行为逐字不动。
        """
        # 获取或推理主体掩码，并计算主体非零边界框、尺寸、面积
        sub_mask, sub_box, sub_w, sub_h, sub_area = self._get_sub_data(
            pre_img, seg_model, seg_func, mask, img_shape,
            pre_mask=pre_mask, pre_mask_prefetched=pre_mask_prefetched,
        )

        # 预测视觉重心和人脸框
        sub_mass = None
        norm_face_box = None
        if face_det_func is not None:
            sub_mass, norm_face_box = self._predict_visual_center(pre_img, sub_mask, face_det_func)

            # 根据视觉重心和人脸框调整坐标
            logger.debug(f"scale_by_coord input. norm_face_box: {norm_face_box} face_box_scale: {face_box_scale}")
            norm_face_box = OpsBox.scale_by_coord(norm_face_box, face_box_scale)  # 以人脸框中心点为原点放大
            norm_face_box = OpsBox.into_shape_by_deform(norm_face_box, (1,1))  # 确保缩放后的人脸框在图像范围内
        else:
            sub_mass = OpsMask.mass_center(sub_mask)

        if sub_mass is None:
            sub_mass = torch.tensor([pre_img.shape[2]/2, pre_img.shape[1]/2],  # (w,h)
                        dtype=torch.float16, device=pre_img.device)

        # 计算归一化坐标
        pre_h, pre_w = pre_img.shape[1], pre_img.shape[2]
        norm_sub_mass = sub_mass.to(torch.float32) / torch.tensor([pre_w, pre_h], dtype=torch.float32)
        # norm_sub_box = OpsBox.norm(sub_box, (pre_h, pre_w))

        # 计算构图对齐点
        norm_align_coord, _ = find_nearest_and_farthest_coord(
            norm_mode_kps, norm_sub_mass, dtype=torch.float32
        )

        logger.debug(f"VC.process_subject output: sub_mask.shape: {sub_mask.shape}, sub_box: {sub_box}, sub_w: {sub_w}, sub_h: {sub_h}, sub_area: {sub_area}, sub_mass: {sub_mass}, norm_align_coord: {norm_align_coord}, norm_sub_mass: {norm_sub_mass}.")
        return sub_mask, sub_box, sub_w, sub_h, sub_area, sub_mass, norm_align_coord, norm_sub_mass, norm_face_box
    
    # 自动应用贴边策略时，根据边线评分调整 paste_box，使其与目标图像 shape 的对应边贴合（兼容任意 sdim）
    @classmethod
    def box_align_shape_by_edges_score(cls, box, shape, score, edge_fit_threshold=None, dtype=None):
        """根据边线评分调整 box，使 box 与 shape 的对应边贴合（兼容任意 sdim）"""
        logger.warning(f"Input box: {box}, shape: {shape}, score: {score}.")
        # 1. 参数校验与转换
        box, b_ndim, b_sdim = OpsBox.validate(box)
        ref_box = OpsShape.to_box(shape, dtype=box.dtype)  # 将 shape 转为全区域 box，例如 (0,0, w,h) 或 (0,0,0, d,w,h)
        ref_box, r_ndim, r_sdim = OpsBox.validate(ref_box)

        s_sdim = score.shape[-1] // 2
        dtype = dtype or box.dtype
        ndim = max(b_ndim, r_ndim, 2)  # 统一维度
        sdim = min(b_sdim, r_sdim, s_sdim)

        # 2. 二值化评分（处理阈值）
        if score.dtype != torch.bool:
            score = cls._binarize_score_for_edgefit(score, edge_fit_threshold)

        # 3. 统一输入框架、类型、维度
        logger.debug(f"Unify Before Box: {box}, ref_box: {ref_box}, score: {score}")
        box, ref_box, score = OpsType.unify_inputs(box, ref_box, score, dtype=torch.float32, ndim=ndim)
        logger.debug(f"Unified box: {box}, ref_box: {ref_box}, score: {score}")

        # 4. 获取运算核心，计算各轴对齐的平移向量（复用已有方法）
        ops_core = OpsBox.get_ops_core(box)
        left_shift, right_shift = ops_core._calc_axis_shift_vectors(box, ref_box, sdim)

        # 5. 分割左右边界评分
        left_scores = score[..., :sdim]    # 左边界评分 (如 x左、y左、z左)
        right_scores = score[..., sdim:2*sdim]  # 右边界评分 (如 x右、y右、z右)

        # 6. 加权平移量
        weighted_left = left_shift * left_scores
        weighted_right = right_shift * right_scores
        total_shift = weighted_left + weighted_right
        logger.debug(f"Left Shift: {left_shift}, Right Shift: {right_shift}, Total Shift: {total_shift}")

        # 7. 应用平移（复用 _apply_shift 方法）
        translated_box = ops_core._apply_shift(box, total_shift, sdim)

        logger.info(f"Aligned Box (sdim={sdim}): {translated_box}")
        return translated_box
    # 暂时用不到
    def norm_coord_pan_by_box_score_withinshape(self, shape: Tuple[int, int], norm_coord: torch.Tensor, box: torch.Tensor, edge_score: torch.Tensor, edge_fit_threshold: float=None) -> torch.Tensor:
        """ 根据边线评分调整 coord，并在需要贴边时调整对齐点以达到贴边效果 """
        logger.debug(f"VC.norm_coord_pan_by_box_score_withinshape INPUT shape: {shape}, norm_coord:{norm_coord}, box: {box}, edge_score: {edge_score}.")
        # 强制把 coord 调整到 2D tensor
        if norm_coord.dim() == 1:
            coord_2d = norm_coord[None, :]
        else:
            coord_2d = norm_coord

        # 如果 box 不是归一化的，则按 (h,w) 的 shape 元组归一化 box
        if coord_2d.max() > 1:
            norm_box = OpsBox.norm(coord_2d, shape[1], shape[0])
            logger.debug(f"VC.norm_coord_pan_by_box_score_withinshape: norm_box: {norm_box} from coord_2d: {coord_2d}, shape[1]: {shape[1]}, shape[0]: {shape[0]}.")
        else:
            norm_box = coord_2d
            logger.info(f"VC.norm_coord_pan_by_box_score_withinshape: norm_box: {norm_box} tantamount coord_2d.")

        # 调用 _box_move_by_score 方法，调整 box
        moved_box = self.box_align_shape_by_edges_score((1.0, 1.0), norm_box, edge_score, edge_fit_threshold)
        # 计算 moved_box 与 box 的差值，并拆分 (x,y,x,y) 形状的差值为 (x,y)
        box_diff = moved_box - box
        offset = box_diff[:,:2]  # 取前两个元素，即 (x,y)

        # 将 offset 应用到 coord 上
        norm_translated_coord = coord_2d + offset

        # 如果 coord 是 1D tensor，则将其转换回 1D
        if norm_coord.dim() == 1:
            norm_translated_coord = norm_translated_coord[0, :]
        return norm_translated_coord

    """ 步骤四：计算根据边线评分调整 box，并在需要贴边时调整对齐点以达到贴边效果 """
    # 计算达标景别需要的主体缩放比例。这个算法需要验证
    @classmethod
    def calc_match_data(cls,
        shot_scale: float,                   # 景别缩放比例
        scale_bias: float,                   # 缩放偏移
        strategy: str,                       # 终极策略（优先级最高）
        sub_mask: torch.Tensor,              # 主体掩码 (1, H, W)
        sub_box: torch.Tensor,               # 主体box (1, 4)
        sub_shape: tuple,                    # 主体box高宽形状 (H, W)
        sub_mass: torch.Tensor,              # 主体重心坐标 (1, 2)
        sub_area: int,                       # 主体掩码非零像素点数量，即主体面积
        norm_face_box: torch.Tensor,         # 归一化人脸box (1, 4)
        dst_shape: Tuple[int, int],          # 目标形状 (H, W)
        src_shape: Tuple[int, int],          # 源形状 (H, W)
        norm_align_coord: torch.Tensor,      # 归一化的对齐坐标 (1, 2)
        wh_ratio: float,                     # 目标形状的宽高比
        bias: float = 0.1,                   # 允许的偏移量，用于判定结果是否达标
        max_iter: int = 20,                  # 最大迭代次数
        edges: torch.Tensor = None,          # 边线评分 (1, 4)
        edge_fit_threshold: float =None,     # 边线评分阈值
        dtype: torch.dtype = torch.float32,  # 数据精度
        ) -> Tuple[float, Tuple[int, int], torch.Tensor]:  # 返回值：达标镜头缩放比，达标镜头形状，达标镜头边界框。
        # 备注：达标缩放比 > 1.0 时，要缩小形状和边界框对齐到目标形状；达标缩放比 < 1.0 时，要放大形状和边界框对齐到目标形状。
        logger.warning("VisionComposition: calc_match_data STARTUP.")
        logger.debug(f"calc_match_data input: shot_scale={shot_scale}, sub_mask.shape:{sub_mask.shape}, sub_box={sub_box}, sub_shape={sub_shape}, sub_mass={sub_mass}, sub_area={sub_area}, dst_shape={dst_shape}, norm_align_coord={norm_align_coord}, wh_ratio={wh_ratio}, bias={bias}, max_iter={max_iter}, dtype={dtype}")
        """混合精度优化入口函数"""
        # 1. 校验及准备参数数据
        if sub_mask.ndim != 3:  # 掩码必须是 (B,H,W) 形状的 3 维张量
            raise ValueError("Mask must be (B,H,W) tensor")
        if isinstance(shot_scale, str):  # 如果输入是字符串，则解析为缩放比例
            shot_scale = cls._parse_shot_scale(shot_scale)
        elif isinstance(shot_scale, float):  # 如果输入是浮点数，则截断在0~1之间
            if shot_scale < 0 or shot_scale > 1:
                raw_shot_scale = shot_scale
                shot_scale = min(max(shot_scale, 0), 1)
                logger.warning(f"Shot scale must be float in [0,1], raw_shot_scale:{raw_shot_scale} truncated to {shot_scale}")
        else:
            raise ValueError(f"Invalid Shot scale Type: {type(shot_scale)}, must be a float, int or str.")

        # 提取目标形状，计算目标坐标系中的对齐坐标
        dst_h, dst_w = dst_shape  # 最终输出的目标形状
        align_coord = OpsCoord.denorm(norm_align_coord, dst_shape)  # 构图对齐点在目标坐标系中的坐标

        src_h, src_w = src_shape[0], src_shape[1]  # 源图像的形状
        mask_h, mask_w = sub_mask.shape[1], sub_mask.shape[2]  # 源图预处理后的掩码的形状
        logger.debug(f"sub_shape: {sub_shape}, wh_ratio: {wh_ratio}")

        # 计算最小覆盖主体形状的相关数据
        cover_sub_h, cover_sub_w = OpsShape.cover_by_ratio(shape=sub_shape, aspect_ratio=wh_ratio)  # 计算覆盖主体掩码且和目标形状的宽高比完全一致的最小形状
        cover_align_coord = OpsCoord.denorm(norm_align_coord, (cover_sub_h, cover_sub_w))  # 构图对齐点在最小覆盖形状坐标系中的坐标
        cover_sub_scale = sub_area / (cover_sub_h * cover_sub_w)  # 计算覆盖形状的主体占比

        # 策略强制约束
        if "contain" in strategy:
            # 使用 cover_sub_scale 作为景别比例上限，以确保主体能够被目标形状完整覆盖
            shot_scale = min(shot_scale, cover_sub_scale)

        if "keep" in strategy:
            # 使用 sub_area / (mask_h * mask_w) ，即源图中主体画面占比作为目标景别，即仅调整目标输出形状，而不改变景别
            shot_scale = sub_area / (mask_h * mask_w)

        cover_dst_h = 0
        if "cover" in strategy:
            # 计算包含于掩码形状内与目标宽高比完全一致的最大形状
            contain_mask_h, contain_mask_w = OpsShape.contain_by_ratio(shape=(mask_h,mask_w), aspect_ratio=wh_ratio)
            contain_scale = sub_area / (contain_mask_h * contain_mask_w)  # 计算包含形状的主体占比
            # 使用 contain_scale 作为景别比例下限，但不超过构图最大景别。以确保目标形状能够被掩码形状完整覆盖
            shot_scale = min(max(shot_scale, contain_scale), max(cls.SHOT_SCALE_MAP.values()))
            # 覆盖目标形状的，与掩码宽高比相同的最小形状
            cover_dst_h, cover_dst_w = OpsShape.cover_by_reference(dst_shape, src_shape)
            max_mask_h, max_mask_w = min(src_h, cover_dst_h), min(src_w, cover_dst_w)  # 计算完景别匹配后，需要调整 match_shape 不能超过 match_max_shape

        if "depends" in strategy or "shot" in strategy:
            # 完全按 shot_scale 计算，不进行额外约束
            pass

        # ========== 直接计算分支 ==========
        # 主体可以完整放置在镜头内时，直接计算达标镜头缩放比
        if cover_sub_scale >= shot_scale:
            logger.info(f"calc_match_data: cover_sub_scale[{cover_sub_scale:.4f}] >= shot_scale[{shot_scale:.4f}, Allows complete Coverage of the Subject of the Mask. ]")
            # 计算覆盖主体镜头形状与目标输出形状的边长缩放比。
            dst_ratio = dst_h / cover_sub_h
            # 计算匹配景别镜头形状与覆盖主体镜头形状的边长缩放比。
            match_ratio = (shot_scale / cover_sub_scale) ** 0.5  # 因为 match_ratio 和 dst_ratio 都是边长缩放比，而 shot _scale 和 cover_sub_scale 都是面积比，所以需要开平方


            # ========== 计算匹配景别的镜头形状及其按构图点对齐主体重心后的边界框 ==========
            # 固定 mask 尺寸，计算完全符合 shot_scale 景别要求的镜头形状，及该形状坐标系下的对齐点坐标
            match_shot_h = int(round(cover_sub_h / match_ratio))
            match_shot_w = int(round(cover_sub_w / match_ratio))
            match_align_coord = OpsCoord.denorm(norm_align_coord, (match_shot_h, match_shot_w))
            logger.debug(f"calc_match_data: match_align_coord: {match_align_coord} from norm_align_coord: {norm_align_coord}, match_shot_h:{match_shot_h}, match_shot_w:{match_shot_w}")
            # 按目标输出 dst_shape 尺寸，计算匹配景别镜头需要的 mask 尺寸

            # 计算匹配景别镜头框与当前 sub_mask 基于匹配对齐点和 sub_mass 对齐的镜头框 shot_box （在 mask 坐标系下）
            shot_box = OpsShape.get_box_by_coord_align(
                (match_shot_h, match_shot_w), match_align_coord, sub_mass, dtype=torch.float32
            )  # 对齐后的 sub_mask.shape 形状内的 (match_shot_h, match_shot_w) 边界框
            logger.info(f"calc_match_data: shot_box: {shot_box} from match_align_coord: {match_align_coord}, sub_mass: {sub_mass}")

            # ========== 策略约束介入 ==========
            # 初始化 cover 策略下的目标形状为原图像形状
            # if "depends" in strategy or "shot" in strategy:
            if "cover" in strategy:  # 当前分支下的 cover 策略, shot_box 一定不会溢出 mask
                # 计算能被 src_shape 覆盖的最大 box
                max_shot_h, max_shot_w = OpsShape.contain_by_ratio((mask_h, mask_w), wh_ratio)
                contain_ratio = max_shot_h / match_shot_h
                if contain_ratio < 1:  # 如果当前景别镜头框不能被 mask 覆盖，则使用 cover 策略允许的最大镜头框形状，并重新计算 match_align_coord 和 shot_box
                    match_shot_h, match_shot_w = max_shot_h, max_shot_w
                    match_align_coord = OpsCoord.denorm(norm_align_coord, (match_shot_h, match_shot_w))
                    # 确保 shot_box 在 mask 坐标系有效范围内
                    shot_box = OpsShape.get_box_by_coord_align(
                        (match_shot_h, match_shot_w), match_align_coord, sub_mass, dtype=torch.float32
                    )
                    shot_box, shot_sub_box = OpsBox.into_shape_by_shift(shot_box, (mask_h, mask_w), dtype=torch.float32)  # shot_box 可能溢出 mask，所以只需要移位
                    logger.info(f"Strategy Cover by cover_ratio < 1, match_crop_box = shot_box: {shot_box} within mask_h:{mask_h}, mask_w:{mask_w}")
                else:  # 如果当前景别镜头框能被 mask 覆盖，则移入 mask 坐标系
                    shot_box = OpsBox.into_shape_by_shift(shot_box, (mask_h, mask_w), dtype=torch.float32)
                    logger.info(f"Strategy Cover by cover_ratio >= 1, match_crop_box = shot_box: {shot_box} within mask_h:{mask_h}, mask_w:{mask_w}")
                match_crop_box = shot_box
            elif "contain" in strategy:
                # 确保 sub_box 不溢出 shot_box
                shot_box  = OpsBox.cover_box_by_shift(shot_box, sub_box, sub_mass, dtype=torch.float32)  # shot_box 已经是对齐后的，所以只需要移位即可
                logger.debug(f"Strategy Contain, shot_box: {shot_box}")
                match_crop_box = OpsBox.into_shape_by_deform(shot_box.clone(), (mask_h, mask_w), dtype=torch.float32) # 取 shot_box 在 mask 坐标系的有效范围，即交集
                logger.info(f"Strategy Contain, match_crop_box: {match_crop_box} within mask_h:{mask_h}, mask_w:{mask_w}")
            else:  # "keep" in strategy or "depends" in strategy
                match_crop_box = OpsBox.into_shape_by_deform(shot_box.clone(), (mask_h, mask_w), dtype=torch.float32) # 取 shot_box 在 mask 坐标系的有效范围，即交集
                logger.info(f"Strategy by Keep or Depends, match_crop_box: {match_crop_box} within mask_h:{mask_h}, mask_w:{mask_w}")

            norm_crop_box = OpsBox.norm(match_crop_box, (mask_h, mask_w))
            logger.debug(f"calc_match_data: match_crop_box: {match_crop_box}, mask_w: {mask_w}, mask_h: {mask_h}, norm_crop_box: {norm_crop_box}")

            # 计算粘贴框，固定 dst_shape 及对齐点不变，缩放 sub_mask 及 sub_mass 坐标系
            norm_paste_box = OpsBox.norm_to_box(match_crop_box, shot_box)  # shot_box 就是对齐并根据策略缩放、位移后的镜头框，所以把 match_crop_box 投射到 shot_box 的局部坐标系即可
            logger.debug(f"norm_paste_box {norm_paste_box} from match_crop_box {match_crop_box} and shot_box {shot_box}")
            match_paste_box = OpsBox.denorm(norm_paste_box, dst_shape)
            logger.debug(f"match_paste_box {match_paste_box} from norm_paste_box {norm_paste_box} and dst_shape {dst_shape}")

            # norm_align_coord = OpsCoord.norm(match_align_coord, (match_shot_h, match_shot_w))
            match_scale = sub_area / (match_shot_h * match_shot_w)
            match_ratio = dst_h / match_shot_h
            match_mask_h = mask_h * match_ratio  # 乘以 match_ratio 缩放到 cover_shape 的坐标系，再乘以 dst_ratio 缩放到 dst_shape 的坐标系
            match_mask_w = mask_w * match_ratio
            logger.debug(f"calc_match_data: match_mask_h: {match_mask_h}, match_mask_w: {match_mask_w}, mask_h: {mask_h}, mask_w: {mask_w}, \
                         match_ratio: {match_ratio}, dst_ratio: {dst_ratio}")
            logger.warning(f"No Search shot_scale: {shot_scale:.4f} →  match_scale: {match_scale:.4f}, match_ratio: {match_ratio:.4f}, match_shape: {(match_mask_h, match_mask_w)}, match_crop_box: {match_crop_box}, norm_crop_box: {norm_crop_box}, match_paste_box: {match_paste_box}")

        # 主体无法完整放置在镜头内时，使用积分图计算匹配度
        else:
            # 使用 PyTorch 原生计算积分图
            integral_torch = sub_mask.squeeze(0).cumsum(1).cumsum(0)  # (H,W)
            logger.info(f"cover_sub_scale[{cover_sub_scale:.4f}] < shot_scale[{shot_scale:.4f}, Search Match Ratio for Crop the Mask Subject, Using the integral: {integral_torch.shape}.")
            
            # 异步数据传输
            mask_np = integral_torch.cpu().numpy().astype( np.float32, 
                copy=False
            )  # 指定单精度或半精度

            # 搜索区间初始化
            cover_dst_h, cover_dst_w = 0,0
            if "cover" in strategy:
                # 计算覆盖目标形状的最小掩码尺寸（保持 mask 宽高比）
                cover_dst_h, cover_dst_w = OpsShape.cover_by_reference(shape=dst_shape, ref_shape=src_shape)
                max_mask_h = min(src_h, cover_dst_h)
                max_mask_w = min(src_w, cover_dst_w)
            else:
                # 非 cover 策略时，允许最大尺寸为源尺寸
                max_mask_h, max_mask_w = src_h, src_w

            # 计算 s_low 和 s_high（强制 s_high=1）
            s_low = 0.05 if cover_dst_h == 0 else (max_mask_h / mask_h) ** 2
            s_high = 1.0  # 限制搜索范围，从 1.0 向下求解，且不能小于最小景别 0.05 或 cover 策略允许的最小值
            # 算法核心：固定 sub_mask 坐标系，计算等比缩放 cover 形状的比例和对应的 sub_mask 内的 src_box 和 match_cover 中的 dst_box。
            #调用 Numba 高速计算
            logger.info(f"bias: {scale_bias}, max_iter: {max_iter}, s_low: {s_low}, s_high: {s_high}, shot_scale: {shot_scale}, \n\
                        cover_align_coord: {cover_sub_h}, cover_sub_w: {cover_sub_w}, sub_mass: {sub_mass.shape}, mask_h: {mask_h}, mask_w: {mask_w}, dst_h: {dst_h}, dst_w: {dst_w}")
            match_scale, match_ratio, (match_mask_h, match_mask_w), match_crop_box, norm_crop_box, match_paste_box, = gold_segm_alg(
                bias=scale_bias,
                max_iter=max_iter,
                s_low=s_low,
                s_high=s_high,
                integral=mask_np,
                shot_scale=shot_scale,
                cover_align_coord=cover_align_coord.cpu().numpy().astype(np.float32),
                cover_sub_h=float(cover_sub_h),
                cover_sub_w=float(cover_sub_w),
                sub_mass=sub_mass.cpu().numpy().astype(np.float32),
                mask_h=mask_h,
                mask_w=mask_w,
                dst_h=dst_h,
                dst_w=dst_w,
            )

            match_align_coord = align_coord
            norm_align_coord = norm_align_coord

            # 转换结果中的数组为 PyTorch
            match_crop_box = torch.from_numpy(match_crop_box).to(sub_mask.device)
            norm_crop_box = torch.from_numpy(norm_crop_box).to(sub_mask.device)
            match_paste_box = torch.from_numpy(match_paste_box).to(sub_mask.device)
            logger.warning(f"Search finished shot_scale: {shot_scale:.4f} → match_scale: {match_scale:.4f}, match_ratio: {match_ratio:.4f}, match_shape: {(match_mask_h, match_mask_w)}, match_crop_box: {match_crop_box}, norm_crop_box: {norm_crop_box}, match_paste_box: {match_paste_box}")


        # 计算其他约束条件
        if "face" in strategy and norm_face_box is not None:
            # 转换坐标到mask坐标系
            logger.debug(f"face strategy: Inputed norm_crop_box: {norm_crop_box}, norm_face_box: {norm_face_box}, norm_align_coord: {norm_align_coord}")
            norm_crop_box = OpsBox.cover_box_by_shift(norm_crop_box, norm_face_box, dtype=torch.float32) # 应该应用 norm_sub_mass，但因为没有传入。所以默认使用box中心点做参照
            logger.debug(f"face strategy: Shifted norm_crop_box: {norm_crop_box}")
            match_crop_box = OpsBox.denorm(norm_crop_box, (mask_h, mask_w))
            logger.warning(f"With FACE strategy: Denormed match_crop_box: {match_crop_box} cover  from mask_shape: {(mask_h, mask_w)}")

        if edges is not None:
            # 移动粘贴框，根据 edge_score 使对应边贴合 dst_shape 的对应边
            edge_score = eval_edge_score(edges, sub_box)
            logger.debug(f"With EDGE strategy: edge_score: {edge_score}")
            match_paste_box = cls.box_align_shape_by_edges_score(match_paste_box, dst_shape, edge_score, edge_fit_threshold)

        match_shape = OpsShape.by_res_ratio(match_mask_h * match_mask_w, ref_shape=sub_mask.shape[1:3], unit=1)

        return (
            match_scale,
            match_ratio,                   # 当前与处理图像到达标景别需求需要缩放的比例，<=1 时说明已经尺寸充足，不需要缩放和重新预测主体，最终输出前 Resize 即可
            match_shape,  # 当前与处理图像到达标景别需求需要 Resize 或 重新预处理和预测主体的尺寸
            match_crop_box,                # 在当前 sub_mask 尺寸上裁剪的 box
            norm_crop_box,                 # 在当前 sub_mask 尺寸上裁剪的 box 的归一化值，以便后续缩放使用
            match_paste_box,               # 在目标尺寸上粘贴的 box
        )


def is_not_null(mask_bool):
    """
    判断掩码是否有任何 True 值。

    参数：
        mask_bool (np.ndarray | torch.Tensor): 布尔掩码。

    返回：
        bool: 如果掩码中有任何 True 值，则返回 True，否则返回 False。
    """
    if isinstance(mask_bool, np.ndarray):
        return mask_bool.any()
    elif isinstance(mask_bool, torch.Tensor):
        return mask_bool.any().item()
    else:
        raise TypeError("is_not_null 仅支持 np.ndarray 或 torch.Tensor")

def group_coords_by_quads(coords, ref_center=None):
    """
    根据给定的参考中心点或计算出的中心点，将坐标分为四个象限。

    参数：
        coords (np.ndarray | torch.Tensor): 形状为 (n, 2) 的坐标数组或张量。
        ref_center (np.ndarray | torch.Tensor, optional): 形状为 (1, 2) 或 (2,) 的参考中心点坐标数组或张量，默认为 None。

    返回：
        dict: 包含四个象限（'top', 'right', 'bottom', 'left', 'topright', 'topleft', 'bottomright', 'bottomleft'）的字典，
            每个键对应一个形状为 (m, 2) 的数组或张量，表示该象限内的坐标。如果某个分组没有坐标，则值为 None。
    """
    # 检查输入数据类型
    if not isinstance(coords, (np.ndarray, torch.Tensor)):
        raise ValueError(f"Unsupported datatype: {type(coords)}! coords must be one of 'np.ndarray', 'torch.Tensor'.")

    # 检查输入数据的形状
    if coords.ndim != 2 or coords.shape[-1] != 2 or coords.shape[0] < 1:
        raise ValueError(f"Unsupported data shape: {coords.shape}! coords must be a 2D array with shape (n, 2), and 'n' must be >= 1.")

    # 处理参考中心点
    if ref_center is None:
        # 如果没有提供参考中心点，则计算所有坐标的中心点
        if isinstance(coords, np.ndarray):
            center = np.mean(coords, axis=0)
        elif isinstance(coords, torch.Tensor):
            center = torch.mean(coords, dim=0)
        else:
            raise TypeError("group_coords_by_quads 仅支持 np.ndarray 或 torch.Tensor")
    else:
        # 确保 ref_center 是一维数组 (2,)
        if not isinstance(ref_center, (np.ndarray, torch.Tensor)):
            raise ValueError(f"Unsupported datatype: {type(ref_center)}! ref_center must be one of 'np.ndarray', 'torch.Tensor'.")
        if ref_center.shape != (2,) and ref_center.shape != (1, 2):
            raise ValueError(f"Unsupported shape: {ref_center.shape}! ref_center must be a 1D array with shape (2,) or a 2D array with shape (1, 2).")
        center = ref_center.reshape(-1)  # 展平为一维数组

    mid_x, mid_y = center

    # 创建布尔掩码用于分组
    top_mask = coords[:, 1] >= mid_y
    right_mask = coords[:, 0] >= mid_x
    bottom_mask = coords[:, 1] <= mid_y
    left_mask = coords[:, 0] <= mid_x

    # 检查基础象限是否有数据
    has_top = is_not_null(top_mask)
    has_right = is_not_null(right_mask)
    has_bottom = is_not_null(bottom_mask)
    has_left = is_not_null(left_mask)

    # 检查复合象限是否有数据
    has_topright = is_not_null(top_mask & right_mask) if has_top and has_right else None
    has_topleft = is_not_null(top_mask & left_mask) if has_top and has_left else None
    has_bottomright = is_not_null(bottom_mask & right_mask) if has_bottom and has_right else None
    has_bottomleft = is_not_null(bottom_mask & left_mask) if has_bottom and has_left else None

    # 分组
    groups = {
        "top": coords[top_mask] if has_top else None,
        "right": coords[right_mask] if has_right else None,
        "bottom": coords[bottom_mask] if has_bottom else None,
        "left": coords[left_mask] if has_left else None,
        "topright": coords[top_mask & right_mask] if has_topright else None,
        "topleft": coords[top_mask & left_mask] if has_topleft else None,
        "bottomright": coords[bottom_mask & right_mask] if has_bottomright else None,
        "bottomleft": coords[bottom_mask & left_mask] if has_bottomleft else None,
    }

    return groups


import warnings
def _find_nearest_farthest_core(keypoints: np.ndarray,
                              ref_coord: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """向量化核心计算（DEP-LIST：原 numba prange 双重循环降级）。

    广播距离矩阵 + argmin/argmax：两者均返回首次出现位置，与原代码
    严格 ``<`` / ``>`` 首遇胜出的平局语义一致；平方距离避免开方。
    """
    # diff[b, n, 2] = keypoints[n] - ref_coord[b]，dtype 与原逐元素减法一致
    diff = keypoints[np.newaxis, :, :] - ref_coord[:, np.newaxis, :]
    dists = diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1]
    nearest_idx = np.argmin(dists, axis=1)
    farthest_idx = np.argmax(dists, axis=1)
    nearest_coords = np.empty_like(ref_coord)
    farthest_coords = np.empty_like(ref_coord)
    nearest_coords[:] = keypoints[nearest_idx]
    farthest_coords[:] = keypoints[farthest_idx]
    return (nearest_coords, farthest_coords)

def find_nearest_and_farthest_coord(
        dst_coord: Union[np.ndarray, torch.Tensor],
        ref_coord: Union[np.ndarray, torch.Tensor],
        dtype: Optional[type]=None
    ) -> Tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]]:
    """
    多框架兼容的最近/最远点查找方法
    支持输入类型：np.ndarray, torch.Tensor
    返回类型与输入框架保持一致

    参数：
        dst_coord: 构图关键点坐标，形状 (n, 2)
        ref_coord: 参考坐标，形状 (b, 2)

    返回：
        nearest_coords: 最近点坐标，形状 (b, 2)
        farthest_coords: 最远点坐标，形状 (b, 2)
    """
    # 类型和形状校验
    if dst_coord.ndim != 2 or dst_coord.shape[1] != 2:
        raise ValueError("dst_coord must be shape (n, 2)")
    if ref_coord.ndim != 2 or ref_coord.shape[1] != 2:
        raise ValueError("ref_coord must be shape (b, 2)")

    kp_np = OpsType.convert(dst_coord, dtype=np.float32) if not isinstance(dst_coord, np.float32) else dst_coord
    ref_np = OpsType.convert(ref_coord, dtype=np.float32) if not isinstance(dst_coord, np.float32) else ref_coord
    
    # 执行核心计算
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 忽略Numba的并行化警告
        nearest_np, farthest_np = _find_nearest_farthest_core(kp_np, ref_np)
    
    if dtype is None:
        return nearest_np, farthest_np
    
    return OpsType.convert(nearest_np, dtype=dtype), OpsType.convert(farthest_np, dtype=dtype)

def filter_kps_by_alignment(composition_keypoints, ref_coord=None, align="auto", farthest=True):
    """
    根据 align 模式及参考坐标，从一组构图关键点中筛选出最适合的坐标点。

    参数：
        composition_keypoints (np.ndarray | torch.Tensor): 形状为 (n, 2) 的关键点坐标数组或张量。
        ref_coord (np.ndarray | torch.Tensor, optional): 形状为 (b, 2) 的参考坐标数组或张量。
        align (str, optional): 对齐模式，取值范围为 ["auto", "top", "right", "bottom", "left", "topright", "topleft", "bottomright", "bottomleft"]。默认为 "auto"。
        farthest (bool | int, optional): 是否选择最远点。True 或 1 表示选择最远点，False 或 0 表示选择最近点，默认为 True。

    返回：
        selected_coords (np.ndarray | torch.Tensor): 筛选出的坐标点，形状为 (b, 2)。
    """
    # 使用 OpsType.convert 将输入数据转换为 NumPy 数组
    orig_dtype = composition_keypoints.dtype
    keypoints = OpsType.convert(composition_keypoints, np.ndarray)

    if len(composition_keypoints) == 0:
        logger.warning(f"composition_keypoints is null.")
        return composition_keypoints

    if keypoints.ndim != 2 or keypoints.shape[1] != 2:
        raise ValueError("composition_keypoints must be a 2D array with shape (n, 2).")

    valid_modes = ["auto", "top", "right", "bottom", "left", "topleft", "topright", "bottomright", "bottomleft"]

    if align is None:
        align = "auto"
    elif align not in valid_modes:
        logger.warning(f"[{align}] is not a valid alignment mode. Using 'auto' mode instead.")
        align = "auto"

    if align == "auto":
        group_keypoints = keypoints
    else:
        groups = group_coords_by_quads(keypoints, ref_center=None)
        group_keypoints = groups[align]

    if group_keypoints is None:
        raise ValueError(f"Current align: {align}, group_keypoints is null. Please check your input data.")
    elif len(group_keypoints) == 1:
        selected_coords = group_keypoints
    elif ref_coord is None:
        raise ValueError("group_keypoints contains more than one point, but ref_coord is not provided.")
    else:
        ref_coords = OpsType.convert(ref_coord, np.ndarray)
        nearest_coords, farthest_coords = find_nearest_and_farthest_coord(group_keypoints, ref_coords)
        selected_coords = farthest_coords if farthest else nearest_coords

    filtered_coords = OpsType.convert(selected_coords, dtype=orig_dtype)
    logger.debug(f"filter_kps_by_alignment, Filtered coords: {filtered_coords}")

    return filtered_coords

def calculate_edge_distances(coords, boxes):
    """
    向量化计算点到矩形四边的绝对距离
    
    参数：
    coords : np.ndarray (N, 2) 坐标点数组
    boxes  : np.ndarray (N, 4) 矩形框数组，格式(left, top, right, bottom)
    
    返回：
    distances : np.ndarray (N, 4) 四边距离数组，顺序[left, right, top, bottom]
    """
    if not isinstance(coords, (np.ndarray, torch.Tensor)) or not isinstance(boxes, (np.ndarray, torch.Tensor)):
        raise ValueError("Unsupported coords or boxes type. Please provide a numpy or torch array.")
    # 分解坐标和矩形参数
    x = coords[:, 0]
    y = coords[:, 1]
    l = boxes[:, 0]
    t = boxes[:, 1]
    r = boxes[:, 2]
    b = boxes[:, 3]

    # 计算各边距离
    if isinstance(boxes, torch.Tensor):
        distances = boxes.clone()
    elif isinstance(boxes, np.ndarray):
        distances = np.zeros_like(boxes)
    else:
        raise TypeError("calculate_edge_distances 仅支持 np.ndarray 或 torch.Tensor")
    distances[:, 0] = (y - t) # 上边距离
    distances[:, 1] = (r - x) # 右边距离
    distances[:, 2] = (b - y) # 下边距离
    distances[:, 3] = (x - l) # 左边距离
    return distances

# 构图中，评估重心偏移和边线的方法
def eval_mass_score(nonzero_mass_center, nonzero_box, device="cpu"):
    """
    计算非零区域重心在上右下左四个方向上的与非零区域中心的偏移值归一化评分。

    参数:
        nonzero_mass_center (tensor): 非零区域重心坐标，形状为 (B, 2)，dtype 为 float32。
        nonzero_box (tensor or None): 非零区域边界框坐标，形状为 (B, 4)，dtype 为 float32。
        device (str): 设备类型，默认为"cpu"。

    返回:
        score (tensor): 包含上右下左方向的偏移量评分结果张量，形状为 (B, 4)，dtype 为 float32。
    """
    if nonzero_box is None:
        raise ValueError("nonzero_box cannot be None when calling eval_mass_score.")

    box_x1, box_y1, box_x2, box_y2 = [nonzero_box[:, i] for i in range(4)]
    box_width, box_height = box_x2 - box_x1, box_y2 - box_y1
    box_center_x, box_center_y = (box_x1 + box_x2) / 2, (box_y1 + box_y2) / 2

    # 计算非零区域重心与非零区域边界框中心点的上右下左各方向上的偏移量，并归一化
    offset_x, offset_y = nonzero_mass_center[:, 0] - box_center_x, nonzero_mass_center[:, 1] - box_center_y
    offsets = torch.stack([
        torch.where(offset_y < 0, torch.abs(offset_y) / (box_height / 2), torch.tensor(0.0, device=device)),   # 上
        torch.where(offset_x >= 0, offset_x / (box_width / 2), torch.tensor(0.0, device=device)),              # 右
        torch.where(offset_y >= 0, offset_y / (box_height / 2), torch.tensor(0.0, device=device)),             # 下
        torch.where(offset_x < 0, torch.abs(offset_x) / (box_width / 2), torch.tensor(0.0, device=device))     # 左
    ], dim=1)

    logger.debug(f"mass_offsets: {offsets}")
    return offsets

def eval_edge_score(edges, nonzero_box=None, device="cpu"):
    """
    计算上右下左4条边的线段的评分，包括有效性评分、长度和斜率评分以及偏移值评分。

    参数:
        edges (tensor): 边线信息，形状为 (B, 4, 4)，dtype 为 float32。第一个 4 代表上、右、下、左顺序排列的4条边，
                        第二个 4 代表的是 (x1, y1, x2, y2) 线段的起点和终点。
        nonzero_box (tensor or None): 非零区域边界框坐标，形状为 (B, 4)，dtype 为 float32。
                                    如果为 None，则通过 edges 的 xy 四至计算 box。
        device (str): 设备类型，默认为"cpu"。

    返回:
        score (tensor): 包含上右下左方向的最终评分结果张量，形状为 (B, 4)，dtype 为 float32。
    """
    if edges is None:
        raise ValueError("edges cannot be None when calling eval_edge_score.")

    B = edges.shape[0]
    
    # 如果 nonzero_box 为 None，则通过 edges 的 xy 四至计算 box
    if nonzero_box is None:
        # 计算所有边线的最小和最大 x 和 y 值
        all_points = edges.view(B, -1, 2)  # 将 (B, 4, 4) 转换为 (B, 8, 2)
        min_x, _ = torch.min(all_points[:, :, 0], dim=1)
        min_y, _ = torch.min(all_points[:, :, 1], dim=1)
        max_x, _ = torch.max(all_points[:, :, 0], dim=1)
        max_y, _ = torch.max(all_points[:, :, 1], dim=1)
        nonzero_box = torch.stack([min_x, min_y, max_x, max_y], dim=1)

    # 获取边界框的尺寸
    box_x1, box_y1, box_x2, box_y2 = [nonzero_box[:, i] for i in range(4)]
    box_width, box_height = box_x2 - box_x1, box_y2 - box_y1
    logger.debug(f"box_width: {box_width}, box_height: {box_height}")

    # 循环获取每个 batch 的 edge 信息，并堆叠
    old_segment_info = get_segment_info(edges.view(-1, edges.shape[-1])).view(B, -1, 7)
    logger.debug(f"old_segment_info: {old_segment_info}")
    segment_info = torch.stack([get_segment_info(e) for e in edges], dim=0)
    logger.debug(f"segment_info: {segment_info}")

    # 提取 segment_info 中的最后三个值：长度、斜率和水平方向信息
    length, slope, is_horizontal = segment_info[..., 4], segment_info[..., 5], segment_info[..., 6]
    logger.debug(f"length: {length}, slope: {slope}, is_horizontal: {is_horizontal}")

    # 归一化长度分数
    lengths = torch.stack([
        length[:, 0] / box_width,  # 上边线长度 / box 宽度
        length[:, 1] / box_height,   # 右边线长度 / box 高度
        length[:, 2] / box_width,  # 下边线长度 / box 宽度
        length[:, 3] / box_height    # 左边线长度 / box 高度
    ], dim=1)

    # 斜率分数。如果某个 batch 的 slope ** 2 <= 0.9, 则该 batch 的 valid_scores 归 0
    slopes = torch.where(slope ** 2 <= 0.9, 0, 1)
    logger.debug(f"slopes[{slopes}] = {torch.where(slope ** 2 <= 0.9, 0, 1)}")

    # 计算上右下左各条边的有效性评分
    valid_scores = torch.stack([
        torch.where(is_horizontal[:, 0] == 0, 0, 1),  # 上
        torch.where(is_horizontal[:, 1] == 1, 0, 1),  # 右
        torch.where(is_horizontal[:, 2] == 0, 0, 1),  # 下
        torch.where(is_horizontal[:, 3] == 1, 0, 1)   # 左
    ], dim=1)

    # 计算每条边线中点作为偏移评分
    midpoints = torch.stack([
        (edges[:, 0, 1] + edges[:, 0, 3]) / 2,  # 上边线中点 y 坐标
        (edges[:, 1, 0] + edges[:, 1, 2]) / 2,  # 右边线中点 x 坐标
        (edges[:, 2, 1] + edges[:, 2, 3]) / 2,  # 下边线中点 y 坐标
        (edges[:, 3, 0] + edges[:, 3, 2]) / 2   # 左边线中点 x 坐标
    ], dim=1)

    # 计算偏移量并归一化，再用1减去得到偏移评分，偏移越大评分越低。
    offset_scores = 1 - torch.stack([
        torch.abs(midpoints[:, 0] - box_y1) / (box_height / 2),  # 上边线与顶边的偏移
        torch.abs(midpoints[:, 1] - box_x2) / (box_width / 2),   # 右边线与右边的偏移
        torch.abs(midpoints[:, 2] - box_y2) / (box_height / 2),  # 下边线与底边的偏移
        torch.abs(midpoints[:, 3] - box_x1) / (box_width / 2)    # 左边线与左边的偏移
    ], dim=1)

    # 计算最终评分
    final_scores = (lengths * slopes * offset_scores) * valid_scores  # 计算最终评分，数据类型为 float32 的 tensor
    logger.debug(f"final_scores[{final_scores}] = (lengths[{lengths}] * slopes[{slopes}] * offset_scores[{offset_scores}]) * valid_scores[{valid_scores}]")
    # 调整输出顺序为左、上、右、下（对应原索引3,0,1,2）
    final_scores = final_scores[:, [3, 0, 1, 2]]
    logger.debug(f"Reordered final_scores: {final_scores}")
    return final_scores