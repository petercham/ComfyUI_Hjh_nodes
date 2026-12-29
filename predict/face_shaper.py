from typing import List, Optional, Tuple, Union

import torch
import numpy as np
import cv2
from scipy.interpolate import RBFInterpolator
import math


from ..utils.common_utils import OpsType, box_from_landmark, box_to_xywh, box_scale, box_from_xywh
from ..utils.logger import logger


AILGN_FEATURE_TYPE = ["landmarks_all","landmarks","jaw_all","jaw","width_all","width","height_all","height"]
'''
def align_feature(target_image, target_box, target_landmark, source_landmark, align_type="width_all"):
    """
    对目标图像中 batch 维度的第一张图像进行液化变形，使其人脸地标与源人脸地标的形状特征对齐。

    参数:
    target_image (torch.Tensor): 目标图像，形状为 (b, h, w, c)，其中 b 是批次大小，h 是高度，w 是宽度，c 是通道数。
    target_box (torch.Tensor): 目标人脸框，形状为 (n1, 4)，每个框包含 (x1, y1, x2, y2)。
    target_landmark (torch.Tensor): 目标人脸的关键点坐标，形状为 (n1, m, 2) 或 (n1, m, 3)。
    source_landmark (torch.Tensor): 来源人脸的关键点坐标，形状为 (n2, m, 2) 或 (n2, m, 3)。
    align_type (str): 对齐类型，可以是 "landmarks_all"、"landmarks"、"jaw_all"、"jaw"、"width_all"、"width"、"height_all"、"height"。

    注意：
    - 输入参数中的 n1 和 n2 分别表示目标图像和来源图像中的人脸数量，不一定相等。

    返回:
    aligned_image (torch.Tensor): 经过液化变形后的目标图像。
    """

    device = target_image.device
    _, h, w, _ = target_image.shape
    n1 = target_box.shape[0]
    n2 = source_landmark.shape[0]

    # 处理人脸数量不匹配的情况
    if n2 == 1:
        # 如果源人脸数量为1，复制为与目标相同的数量，且不超过5个
        count = min(n1, 5)
        source_landmark = source_landmark.repeat(count, 1, 1)
    else:
        # 截取较短的长度，且不超过5个
        count = min(n1, n2, 5)
        target_box = target_box[:count]
        target_landmark = target_landmark[:count]
        source_landmark = source_landmark[:count]

    crop_boxes = []
    for t in target_box:
        c_box, s_len = box_to_square(t.unsqueeze(0), (target_image.shape[1], target_image.shape[2]), 1.5)  # 将 tgt_box 转换为正方形的裁剪框，并计算边长标量
        crop_boxes.append(c_box)
    crop_box = torch.cat(crop_boxes, dim=0)  # (n,4) 形状的裁剪框

    # 将输入数据转换为 numpy 数组
    aligned_image = target_image[0].clone().cpu().numpy()  # 只处理第一张图像
    crop_box = crop_box.clone().cpu().numpy().astype(int)
    tgt_landmark = target_landmark.clone().cpu().numpy()
    src_landmark = source_landmark.clone().cpu().numpy()

    # 提取所有切片和变换后的 landmark
    slices = []
    transformed_landmarks = []
    for i in range(count):
        x1, y1, x2, y2 = crop_box[i]
        # 确保切片范围在图像范围内
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        cropped_slice = aligned_image[y1:y2, x1:x2]
        slices.append(cropped_slice)

        # 调整 landmarks 的坐标
        target_landmarks = tgt_landmark[i][:, :2] - [x1, y1]
        source_landmarks = src_landmark[i][:, :2] - [x1, y1]
        transformed_landmarks.append((target_landmarks, source_landmarks))

    # 单独循环变形
    for i in range(count-1,-1,-1):
        cropped_slice = slices[i]
        target_landmarks, source_landmarks = transformed_landmarks[i]
        cropped_slice = slices[i]
        target_landmarks, source_landmarks = transformed_landmarks[i]

        matched_slice = match_shape(cropped_slice, target_landmarks, source_landmarks, align_type)

        x1, y1, x2, y2 = crop_box[i]
        aligned_image[y1:y2, x1:x2] = matched_slice

    # 将结果转换回 torch 张量并恢复批次维度
    aligned_image = torch.from_numpy(aligned_image).to(device).unsqueeze(0)

    return aligned_image
'''

def align_feature(
        target_image: Union[torch.Tensor, np.ndarray], 
        target_box: Union[torch.Tensor, np.ndarray], 
        target_landmark: Union[torch.Tensor, np.ndarray], 
        source_landmark: Union[torch.Tensor, np.ndarray], 
        align_type: str = "width_all", 
        ratio: float = 1.6,
        dtype: Optional[Union[type, torch.dtype, np.dtype]] = None
    ) -> Union[torch.Tensor, np.ndarray]:
    """
    对目标图像进行液化变形，使人脸地标与源人脸地标的形状特征对齐。
    
    参数:
    target_image: 目标图像 (b, h, w, c)
    target_box: 目标人脸框 (n1, 4)
    target_landmark: 目标人脸关键点 (n1, m, 2/3)
    source_landmark: 来源人脸关键点 (n2, m, 2/3)
    align_type: 对齐类型
    ratio: 缩放比例
    dtype: 输出数据类型
    
    返回:
    对齐后的图像
    """
    # 记录原始数据类型
    orig_dtype = target_image.dtype if isinstance(target_image, (np.ndarray, torch.Tensor)) else None
    dtype = orig_dtype if dtype is None else dtype

    if dtype is None:
        logger.warning("dtype is None, use target_image dtype")
        return target_image

    # 统一转换为 NumPy 数组处理
    target_image_np = OpsType.convert(target_image, np.ndarray)
    target_box_np = OpsType.convert(target_box, np.ndarray)
    target_landmark_np = OpsType.convert(target_landmark, np.ndarray)
    source_landmark_np = OpsType.convert(source_landmark, np.ndarray)
    
    # 获取图像尺寸
    b, h, w, c = target_image_np.shape
    if b > 1:
        logger.warning(f"警告: 只处理批次中的第一张图像，当前批次大小: {b}")
    
    # 处理人脸数量
    n1 = target_box_np.shape[0]
    n2 = source_landmark_np.shape[0]
    
    if n2 == 1:
        count = min(n1, 5)
        source_landmark_np = np.tile(source_landmark_np, (count, 1, 1))
    else:
        count = min(n1, n2, 5)
        target_box_np = target_box_np[:count]
        target_landmark_np = target_landmark_np[:count]
        source_landmark_np = source_landmark_np[:count]
    
    # 计算组合边界框
    combined_landmarks = np.concatenate([target_landmark_np, source_landmark_np], axis=0)
    
    # 提取地标的坐标点（仅xy坐标）
    flat_landmarks = combined_landmarks[:, :, :2].reshape(-1, 2)
    
    # 计算边界框
    min_vals = np.min(flat_landmarks, axis=0)
    max_vals = np.max(flat_landmarks, axis=0)
    combined_bounding_box = np.array([min_vals[0], min_vals[1], max_vals[0], max_vals[1]])
    
    # 转换为 xywh 形式
    x1, y1, x2, y2 = combined_bounding_box
    w_box = x2 - x1
    h_box = y2 - y1
    combined_box_xywh = np.array([x1, y1, w_box, h_box])
    
    # 缩放边界框
    new_w = w_box * ratio
    new_h = h_box * ratio
    new_x = x1 - (new_w - w_box) / 2
    new_y = y1 - (new_h - h_box) / 2
    scaled_box_xywh = np.array([new_x, new_y, new_w, new_h])
    
    # 转换回 xyxy 形式
    scaled_bounding_box = np.array([
        scaled_box_xywh[0],
        scaled_box_xywh[1],
        scaled_box_xywh[0] + scaled_box_xywh[2],
        scaled_box_xywh[1] + scaled_box_xywh[3]
    ])
    
    crop_box = scaled_bounding_box.astype(int)
    
    # 处理第一张图像
    aligned_image_np = target_image_np[0].copy()
    
    # 提取所有切片和变换后的 landmark
    slices = []
    transformed_landmarks = []
    
    for i in range(count):
        x1, y1, x2, y2 = crop_box
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        # 仅当裁剪区域有效时处理
        if x2 > x1 and y2 > y1:
            cropped_slice = aligned_image_np[y1:y2, x1:x2]
            slices.append(cropped_slice)
            
            # 调整landmark坐标
            target_lm = target_landmark_np[i][:, :2] - [x1, y1]
            source_lm = source_landmark_np[i][:, :2] - [x1, y1]
            transformed_landmarks.append((target_lm, source_lm))
        else:
            slices.append(None)
            transformed_landmarks.append((None, None))
    
    # 单独循环变形
    for i in range(count-1, -1, -1):
        if slices[i] is not None and transformed_landmarks[i][0] is not None and transformed_landmarks[i][1] is not None:
            cropped_slice = slices[i]
            target_landmarks, source_landmarks = transformed_landmarks[i]
            
            # 仅当地标数量匹配时才变形
            if len(target_landmarks) == len(source_landmarks):
                matched_slice = match_shape(
                    cropped_slice, 
                    target_landmarks, 
                    source_landmarks, 
                    align_type
                )
            else:
                matched_slice = cropped_slice
                
            # 仅当匹配后的切片尺寸有效时替换
            if matched_slice.shape[0] > 0 and matched_slice.shape[1] > 0:
                x1, y1, x2, y2 = crop_box
                y1, y2 = max(0, y1), min(h, y2)
                x1, x2 = max(0, x1), min(w, x2)
                
                # 确保切片尺寸匹配
                slice_h, slice_w = matched_slice.shape[:2]
                roi_h, roi_w = y2 - y1, x2 - x1
                
                if slice_h == roi_h and slice_w == roi_w:
                    aligned_image_np[y1:y2, x1:x2] = matched_slice
    
    # 恢复批次维度
    aligned_image_np = aligned_image_np[np.newaxis, ...]
    
    # 转换为指定类型
    return OpsType.convert(aligned_image_np, dtype)


def match_shape(target_image, target_landmarks, source_landmarks, align_type="width_all"):
    """
    对目标图像进行液化变形，使其与源图像的形状特征对齐。
    
    修复了坐标系统问题，确保图像方向正确。
    """
    # 提取地标点 - 保持原有逻辑
    landmark_tgt = target_landmarks[0:65][:, :2]
    landmark_src = source_landmarks[0:65][:, :2]
    
    # 计算眼睛中心点 - 保持原有逻辑
    l_eye_tgt = np.mean(landmark_tgt[36:42], axis=0)
    r_eye_tgt = np.mean(landmark_tgt[42:48], axis=0)
    l_eye_src = np.mean(landmark_src[36:42], axis=0)
    r_eye_src = np.mean(landmark_src[42:48], axis=0)
    
    # 计算下巴中心点 - 保持原有逻辑
    jaw_tgt = landmark_tgt[0:17]
    jaw_src = landmark_src[0:17]
    center_jaw_tgt = np.mean(jaw_tgt, axis=0)
    center_jaw_src = np.mean(jaw_src, axis=0)

    # 计算边界和比例 - 保持原有逻辑
    min_x_src = np.min(landmark_src[:, 0])
    max_x_src = np.max(landmark_src[:, 0])
    min_y_src = np.min(landmark_src[:, 1])
    max_y_src = np.max(landmark_src[:, 1])
    ratio_src = (max_x_src - min_x_src) / (max_y_src - min_y_src)
    middlePoint_src = [(max_x_src + min_x_src) / 2, (max_y_src + min_y_src) / 2]

    min_x_tgt = np.min(landmark_tgt[:, 0])
    max_x_tgt = np.max(landmark_tgt[:, 0])
    min_y_tgt = np.min(landmark_tgt[:, 1])
    max_y_tgt = np.max(landmark_tgt[:, 1])
    ratio_tgt = (max_x_tgt - min_x_tgt) / (max_y_tgt - min_y_tgt)
    middlePoint_tgt = [(max_x_tgt + min_x_tgt) / 2, (max_y_tgt + min_y_tgt) / 2]

    h, w = target_image.shape[:2]
    
    # 优化1: 使用 meshgrid 替代双重循环生成网格点，可通过增减点数来控制细节程度
    x_points = np.linspace(0, w, 16)
    y_points = np.linspace(0, h, 16)
    xx, yy = np.meshgrid(x_points, y_points)
    src_points = np.column_stack([xx.ravel(), yy.ravel()])
    
    # 优化2: 保留边缘 1/8 区域的像素点，使用向量化操作替代条件筛选
    # mask = ((src_points[:, 0] <= w/8) | 
    #         (src_points[:, 0] >= 7*w/8) |
    #         (src_points[:, 1] >= 7*h/8) | 
    #         (src_points[:, 1] <= h/8))
    # src_points = src_points[mask]
    num_per_edge = 5  # 每条边5个点（不含角点），总20个
    edge_points = _edge_control_points(w, h, num_per_edge)
    src_points = edge_points  # 边缘控制点作为初始源点
    dst_points = src_points.copy()

    # 根据不同对齐类型处理 - 保持原有逻辑
    if align_type == "landmarks_all":
        MiddleOfEyes1 = (l_eye_tgt + r_eye_tgt) / 2
        MiddleOfEyes2 = (l_eye_src + r_eye_src) / 2
        distance1 = np.linalg.norm(l_eye_tgt - r_eye_tgt)
        distance2 = np.linalg.norm(l_eye_src - r_eye_src)
        factor = distance1 / distance2
        
        # 优化3: 使用向量化操作替代循环
        target_points = (landmark_src - MiddleOfEyes2) * factor + MiddleOfEyes1
        jawLineTarget = (landmark_src[108:144] - center_jaw_src) * factor + center_jaw_tgt
        target_points[108:144] = jawLineTarget

        dst_points = np.vstack([dst_points, landmark_tgt])
        src_points = np.vstack([src_points, target_points])

    elif align_type == "landmarks":
        dst_points = np.vstack([dst_points, jaw_tgt])
        target_points = (jaw_src - center_jaw_src) + center_jaw_tgt
        src_points = np.vstack([src_points, target_points])

    elif align_type == "width_all":
        dst_points = np.vstack([dst_points, landmark_tgt])
        target_points = landmark_tgt.copy()
        target_points[:, 1] = (target_points[:, 1] - middlePoint_tgt[1]) * ratio_tgt / ratio_src + middlePoint_tgt[1]
        src_points = np.vstack([src_points, target_points])
    
    elif align_type == "width":
        dst_points = np.vstack([dst_points, jaw_tgt])
        target_points = jaw_tgt.copy()
        target_points[:, 1] = (target_points[:, 1] - middlePoint_tgt[1]) * ratio_tgt / ratio_src + middlePoint_tgt[1]
        src_points = np.vstack([src_points, target_points])
    
    elif align_type == "height_all":
        dst_points = np.vstack([dst_points, landmark_tgt])
        target_points = landmark_tgt.copy()
        target_points[:, 0] = (target_points[:, 0] - middlePoint_tgt[0]) * ratio_src / ratio_tgt + middlePoint_tgt[0]
        src_points = np.vstack([src_points, target_points])
    
    elif align_type == "height":
        dst_points = np.vstack([dst_points, jaw_tgt])
        target_points = jaw_tgt.copy()
        target_points[:, 0] = (target_points[:, 0] - middlePoint_tgt[0]) * ratio_src / ratio_tgt + middlePoint_tgt[0]
        src_points = np.vstack([src_points, target_points])

    elif align_type == "jaw_all":
        distance1 = np.linalg.norm(jaw_tgt[0] - jaw_tgt[-1])
        distance2 = np.linalg.norm(jaw_src[0] - jaw_src[-1])
        factor = distance1 / distance2
        dst_points = np.vstack([dst_points, landmark_tgt])
        target_points = (landmark_src - jaw_src[0]) * factor + jaw_tgt[0]
        src_points = np.vstack([src_points, target_points])

    elif align_type == "jaw":
        distance1 = np.linalg.norm(jaw_tgt[0] - jaw_tgt[-1])
        distance2 = np.linalg.norm(jaw_src[0] - jaw_src[-1])
        factor = distance1 / distance2
        dst_points = np.vstack([dst_points, jaw_tgt])
        target_points = (jaw_src - jaw_src[0]) * factor + jaw_tgt[0]
        src_points = np.vstack([src_points, target_points])

    # 优化4: 使用更高效的 RBFInterpolator 初始化 kernel="linear"
    # rbfx = RBFInterpolator(src_points, dst_points[:, 0], kernel="thin_plate_spline")
    # rbfy = RBFInterpolator(src_points, dst_points[:, 1], kernel="thin_plate_spline")
    rbfx = RBFInterpolator(src_points, dst_points[:, 0], kernel="linear")
    rbfy = RBFInterpolator(src_points, dst_points[:, 1], kernel="linear")

    # 优化5: 使用meshgrid生成网格点
    # 注意: 这里使用(x,y)顺序
    x_coords, y_coords = np.mgrid[0:w, 0:h]
    points = np.column_stack([x_coords.ravel(), y_coords.ravel()])
    
    # 优化6: 批量计算映射
    map_x = rbfx(points).reshape(w, h).astype(np.float32)
    map_y = rbfy(points).reshape(w, h).astype(np.float32)
    
    # 修复7: 转置映射矩阵以匹配图像尺寸
    map_x = map_x.T
    map_y = map_y.T
    
    # 应用变形 - 保持原有逻辑
    warped_image = cv2.remap(target_image, map_x, map_y, cv2.INTER_LINEAR)
    return warped_image

# 优化：在四条边上均匀分布控制点（总数量约24个，远少于原网格）
def _edge_control_points(w, h, num_per_edge=5):
    """在图像四条边上均匀生成控制点（排除重复的角点）"""
    # 上边（y=0）：x从0到w，排除左右角点（已包含在左右边）
    top_edge = np.linspace([w/8, 0], [7*w/8, 0], num_per_edge, endpoint=False)
    # 下边（y=h）：x从0到w，排除左右角点
    bottom_edge = np.linspace([w/8, h], [7*w/8, h], num_per_edge, endpoint=False)
    # 左边（x=0）：y从h/8到7h/8，排除上下角点
    left_edge = np.linspace([0, h/8], [0, 7*h/8], num_per_edge, endpoint=False)
    # 右边（x=w）：y从h/8到7h/8，排除上下角点
    right_edge = np.linspace([w, h/8], [w, 7*h/8], num_per_edge, endpoint=False)
    # 合并所有边缘点（总数量=4×num_per_edge，num_per_edge=5时共20个）
    edge_points = np.vstack([top_edge, bottom_edge, left_edge, right_edge])
    return edge_points

# 生成边缘控制点（替代原mask筛选逻辑）

'''原始方法，速度较慢
def match_shape(target_image, target_landmarks, source_landmarks, align_type="width_all"):
    """
    对目标图像进行液化变形，使其与源图像的形状特征对齐。

    参数:
    target_image (numpy.ndarray): 目标图像，形状为 (H, W, C)，其中 H 是高度，W 是宽度，C 是通道数。
    target_landmarks (numpy.ndarray): 目标图像的关键点坐标，形状为 (N, 2)，其中 N 是关键点的数量。
    source_landmarks (numpy.ndarray): 源图像的关键点坐标，形状为 (N, 2)，其中 N 是关键点的数量。
    align_type (str): 对齐类型，可选值包括：
        - "width_all": 保持人物脸部边界框中心点不变，水平方向上缩放，使边界框的比例变得跟目标人物的边界框比例一致。
        - "width": 仅对下巴部分进行水平方向上的缩放。
        - "height_all": 保持人物脸部边界框中心点不变，垂直方向上缩放，使边界框的比例变得跟目标人物的边界框比例一致。
        - "height": 仅对下巴部分进行垂直方向上的缩放。
        - "landmarks_all": 以双眼中心为基准点，按双眼距离计算缩放系数，使变形前后眼睛位置不变。
        - "landmarks": 仅对下巴部分进行基于关键点的变形。
        - "jaw_all": 基于下巴的长度进行整体变形。
        - "jaw": 仅对下巴部分进行基于下巴长度的变形。

    返回:
    warped_image (numpy.ndarray): 经过液化变形后的目标图像。
    """
    landmark_tgt = target_landmarks
    landmark_src = source_landmarks
    landmark_tgt = landmark_tgt[0:65][:, :2]
    landmark_src = landmark_src[0:65][:, :2]
    
    l_eye_tgt=np.mean( landmark_tgt[36:42],axis=0)
    r_eye_tgt=np.mean( landmark_tgt[42:48],axis=0)
    l_eye_src=np.mean( landmark_src[36:42],axis=0)
    r_eye_src=np.mean( landmark_src[42:48],axis=0)
    jaw_tgt=landmark_tgt[0:17]
    jaw_src=landmark_src[0:17]
    center_jaw_tgt=np.mean( jaw_tgt,axis=0)
    center_jaw_src=np.mean( jaw_src,axis=0)

    landmark_src=np.array(landmark_src)
    min_x_src = np.min(landmark_src[:, 0])
    max_x_src = np.max(landmark_src[:, 0])
    min_y_src = np.min(landmark_src[:, 1])
    max_y_src = np.max(landmark_src[:, 1])

    ratio_src = (max_x_src - min_x_src) / (max_y_src - min_y_src)
    middlePoint_src = [ (max_x_src + min_x_src) / 2, (max_y_src + min_y_src) / 2]
    # logger.debug(f"match_shape: max_x_src:{max_x_src}, min_x_src:{min_x_src}, max_y_src:{max_y_src}, min_y_src:{min_y_src}, middlePoint_src:{middlePoint_src}")

    landmark_tgt=np.array(landmark_tgt)
    min_x_tgt = np.min(landmark_tgt[:, 0])
    max_x_tgt = np.max(landmark_tgt[:, 0])
    min_y_tgt = np.min(landmark_tgt[:, 1])
    max_y_tgt = np.max(landmark_tgt[:, 1])

    ratio_tgt = (max_x_tgt - min_x_tgt) / (max_y_tgt - min_y_tgt)
    middlePoint_tgt = [ (max_x_tgt + min_x_tgt) / 2, (max_y_tgt + min_y_tgt) / 2]
    # logger.debug(f"match_shape: max_x_src:{max_x_src}, min_x_src:{min_x_src}, max_y_src:{max_y_src}, min_y_src:{min_y_src}, middlePoint_src:{middlePoint_src}")

    h,w = target_image.shape[:2]
    # scope_w = int(max(max_x_src, max_x_tgt) - min(min_x_src, min_x_tgt)) // 16 * 32
    # scope_h = int(max(max_y_src, max_y_tgt) - min(min_y_src, min_y_tgt)) // 16 * 32
    # start_x = int(middlePoint_src[0] - scope_w/2)
    # end_x = start_x + scope_w
    # start_y = int(middlePoint_src[1] - scope_h/3)
    # end_y = start_y + scope_h

    src_points = np.array([[x, y]
        for x in np.linspace(0, w, 16)
        for y in np.linspace(0, h, 16)
    #     for x in np.linspace(start_x, end_x, 16)
    #     for y in np.linspace(start_y, end_y, 16)
    ])
    # src_points = src_points[(src_points[:, 0] <= scope_w / 8) |
    #                         (src_points[:, 0] >= 7*scope_w / 8) |
    #                         (src_points[:, 1] >= scope_h / 8) |
    #                         (src_points[:, 1] <= 7*scope_h / 8)]
    src_points = src_points[(src_points[:, 0] <= w/8) | (src_points[:, 0] >= 7*w/8) |  (src_points[:, 1] >= 7*h/8)| (src_points[:, 1] <= h/8)]            
    dst_points = src_points.copy()

    if align_type == "landmarks_all":
        MiddleOfEyes1 = (l_eye_tgt+r_eye_tgt)/2
        MiddleOfEyes2 = (l_eye_src+r_eye_src)/2
        distance1 =  ((l_eye_tgt[0] - r_eye_tgt[0]) ** 2 + (l_eye_tgt[1] - r_eye_tgt[1]) ** 2) ** 0.5
        distance2 =  ((l_eye_src[0] - r_eye_src[0]) ** 2 + (l_eye_src[1] - r_eye_src[1]) ** 2) ** 0.5
        factor = distance1 / distance2
        MiddleOfEyes2 = np.array(MiddleOfEyes2)
        target_points = (landmark_src - MiddleOfEyes2) * factor + MiddleOfEyes1

        center_jaw_src = np.array(center_jaw_src)
        jawLineTarget = (landmark_src[108:144] - center_jaw_src) * factor + center_jaw_tgt
        target_points[108:144] = jawLineTarget

        dst_points = np.append(dst_points,landmark_tgt,axis=0)
        src_points = np.append(src_points,target_points,axis=0)

    elif align_type == "landmarks":
        dst_points = np.append(dst_points,jaw_tgt,axis=0)
        target_points=(jaw_src-center_jaw_src)+center_jaw_tgt
        src_points = np.append(src_points,target_points,axis=0)

    elif align_type == "width_all":
        dst_points = np.append(dst_points,landmark_tgt,axis=0)                  
        target_points = landmark_tgt.copy()
        target_points[:, 1] = (target_points[:, 1] - middlePoint_tgt[1]) * ratio_tgt / ratio_src + middlePoint_tgt[1]
        src_points = np.append(src_points,target_points,axis=0)
    
    elif align_type == "width":
        dst_points = np.append(dst_points,jaw_tgt,axis=0)
        jaw_tgt=np.array(jaw_tgt)
        target_points = jaw_tgt.copy()
        target_points[:, 1] = (target_points[:, 1] - middlePoint_tgt[1]) * ratio_tgt / ratio_src + middlePoint_tgt[1]
        src_points = np.append(src_points,target_points,axis=0)
    
    elif align_type=="height_all":
        dst_points = np.append(dst_points,landmark_tgt,axis=0)              
        target_points = landmark_tgt.copy() 
        target_points[:, 0] = (target_points[:, 0] - middlePoint_tgt[0]) * ratio_src / ratio_tgt + middlePoint_tgt[0]
        src_points = np.append(src_points,target_points,axis=0)
    
    elif align_type=="height":
        dst_points = np.append(dst_points,jaw_tgt,axis=0)
        jaw_tgt=np.array(jaw_tgt)
        target_points = jaw_tgt.copy()
        target_points[:, 0] = (target_points[:, 0] - middlePoint_tgt[0]) * ratio_src / ratio_tgt + middlePoint_tgt[0]
        src_points = np.append(src_points,target_points,axis=0)

    elif align_type == "jaw_all":
        lenOfJaw=len(jaw_tgt)
        distance1=  ((jaw_tgt[0][0] - jaw_tgt[lenOfJaw-1][0]) ** 2 + (jaw_tgt[0][1] - jaw_tgt[lenOfJaw-1][1]) ** 2) ** 0.5
        distance2=  ((jaw_src[0][0] - jaw_src[lenOfJaw-1][0]) ** 2 + (jaw_src[0][1] - jaw_src[lenOfJaw-1][1]) ** 2) ** 0.5
        factor = distance1 / distance2
        dst_points = np.append(dst_points,landmark_tgt,axis=0)
        target_points=(landmark_src-jaw_src[0])*factor+jaw_tgt[0]
        src_points = np.append(src_points,target_points,axis=0)

    elif align_type == "jaw":
        lenOfJaw=len(jaw_tgt)
        distance1=  ((jaw_tgt[0][0] - jaw_tgt[lenOfJaw-1][0]) ** 2 + (jaw_tgt[0][1] - jaw_tgt[lenOfJaw-1][1]) ** 2) ** 0.5
        distance2=  ((jaw_src[0][0] - jaw_src[lenOfJaw-1][0]) ** 2 + (jaw_src[0][1] - jaw_src[lenOfJaw-1][1]) ** 2) ** 0.5
        factor = distance1 / distance2
        dst_points = np.append(dst_points,jaw_tgt,axis=0)
        target_points=(jaw_src-jaw_src[0])*factor+jaw_tgt[0]
        src_points = np.append(src_points,target_points,axis=0)

    src_points[:, [0, 1]] = src_points[:, [1, 0]]
    dst_points[:, [0, 1]] = dst_points[:, [1, 0]]

    rbfy = RBFInterpolator(src_points,dst_points[:,1],kernel="thin_plate_spline")
    rbfx = RBFInterpolator(src_points,dst_points[:,0],kernel="thin_plate_spline")

    img_grid = np.mgrid[0:h, 0:w]
    # img_grid = np.mgrid[start_y:end_y, start_x:end_x]

    flatten=img_grid.reshape(2, -1).T

    map_y = rbfy(flatten).reshape(h,w).astype(np.float32)
    map_x = rbfx(flatten).reshape(h,w).astype(np.float32)
    # map_y = rbfy(flatten).reshape(scope_h,scope_w).astype(np.float32)
    # map_x = rbfx(flatten).reshape(scope_h,scope_w).astype(np.float32)
    # 创建一个全图的映射，只有指定区域需要变形
    # full_map_x = np.zeros((h, w), dtype=np.float32)
    # full_map_y = np.zeros((h, w), dtype=np.float32)
    # full_map_x[start_y:end_y, start_x:end_x] = map_x
    # full_map_y[start_y:end_y, start_x:end_x] = map_y

    warped_image = cv2.remap(target_image, map_y, map_x, cv2.INTER_LINEAR)
    return warped_image
    '''