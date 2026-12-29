import numpy as np
import cv2

from .common_utils import FormatMask, box_from_mask
from ..utils.logger import logger


import numpy as np
import torch

def segment_to_direction_vector(segments):
    """
    将线段转换为方向向量（为计算余弦相似度做准备）。
    
    参数:
    segments (numpy.ndarray): 形状为 (n, m) 的线段数组，其中 n 是线段的数量，
                              每个线段由至少包含 x1, y1, x2, y2 的 m 个元素组成。
                              
    返回:
    numpy.ndarray: 形状为 (n, 2) 的方向向量数组。
    """
    if not isinstance(segments, np.ndarray) or segments.shape[1] < 4:
        raise ValueError("segments 必须是形状为 (n, m) 的二维数组，且 m >= 4")
    
    # 取出线段的起点和终点坐标
    start_points = segments[:, :2]
    end_points = segments[:, 2:4]

    # 计算方向向量
    direction_vectors = end_points - start_points
    
    return direction_vectors

def normalize_points(points, box=None):
    """
    归一化凸包点，使它们围绕原点居中并且缩放至单位方差。
    
    参数:
        points (np.ndarray | torch.Tensor): 形状为 (N, 2) 的float32型numpy数组或torch张量，表示凸包的点集。
        box (np.ndarray | torch.Tensor, optional): 形状为 (N, 4) 或 (4,) 的float32型numpy数组或torch张量，表示边界框。
            如果为 None，则根据所有点的最大最小x,y组成的box坐标系进行归一化。
        
    返回:
        n_points (np.ndarray | torch.Tensor): 归一化后的点集，形状为 (N, 2), 数据格式与输入相同。
    """
    if not isinstance(points, (np.ndarray, torch.Tensor)):
        raise ValueError("points must be a numpy array or torch tensor")
    if len(points.shape) != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape (N, 2)")

    # 处理空输入
    if isinstance(points, np.ndarray) and points.size == 0:
        return points
    elif isinstance(points, (torch.Tensor)) and points.numel() == 0:
        return points
    
    if box is not None:
        if not isinstance(box, (np.ndarray, torch.Tensor)):
            raise ValueError("box must be a numpy array or torch tensor")
        if box.shape[-1] != 4:
            raise ValueError("box must have shape (N, 4) or (4,)")
        
        box = box.reshape(-1, 4)
        box_x1, box_y1, box_x2, box_y2 = box[0]
    else:
        if isinstance(points, np.ndarray):
            box_x1, box_y1 = np.min(points, axis=0)
            box_x2, box_y2 = np.max(points, axis=0)
        elif isinstance(points, torch.Tensor):
            box_x1, box_y1 = torch.min(points, dim=0).values
            box_x2, box_y2 = torch.max(points, dim=0).values

    # 确保方框的尺寸不为零，以避免除以零
    width = max(1e-8, box_x2 - box_x1)
    height = max(1e-8, box_y2 - box_y1)

    if isinstance(points, np.ndarray):
        normalized_x = (points[:, 0] - box_x1) / width
        normalized_y = (points[:, 1] - box_y1) / height
        return np.stack([normalized_x, normalized_y], axis=1)
    elif isinstance(points, torch.Tensor):
        normalized_x = (points[:, 0] - box_x1) / width
        normalized_y = (points[:, 1] - box_y1) / height
        return torch.stack([normalized_x, normalized_y], dim=1)


def rotation_matrix_2d(angle=45, backend=np.ndarray):
    """
    创建一个旋转矩阵，默认角度为45度。
    
    参数:
        angle (float): 旋转的角度，默认值为45度。
        backend (type): 使用的后端类型，可以是 numpy 数组或 torch 张量类型。
        
    返回:
        np.ndarray | torch.Tensor: 2x2 的旋转矩阵，数据格式与指定的后端相同。
    """
    theta = np.radians(angle)
    c, s = np.cos(theta), np.sin(theta)

    if backend is np.ndarray:
        return np.array([[c, -s], [s, c]], dtype=np.float32)
    elif backend is torch.Tensor:
        return torch.tensor([[c, -s], [s, c]], dtype=torch.float32)
    else:
        raise ValueError("backend must be one of numpy ndarray or torch tensor")

def rotate_points_2d(points, angle=45, origin=None):
    """
    按指定原点旋转点集。
    
    参数:
        points (np.ndarray | torch.Tensor): 形状为 (N, 2) 的 float32 型 numpy 或 torch 张量，表示坐标点集。
        angle (float): 旋转的角度，默认值为45度。
        origin (np.ndarray | torch.Tensor, optional): 旋转原点，可以是 (2,) 或 (n, 2) 形状。
        
    返回:
        np.ndarray | torch.Tensor: 旋转后的点集，数据格式与输入的 points 相同。
    """
    if not isinstance(points, (np.ndarray, torch.Tensor)):
        raise ValueError("points must be a numpy array or torch tensor")
    if len(points.shape) != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape (N, 2)")

    # Handle empty input
    if isinstance(points, np.ndarray) and points.size == 0:
        return points
    elif isinstance(points, (torch.Tensor)) and points.numel() == 0:
        return points

    if origin is not None:
        if not isinstance(origin, (np.ndarray, torch.Tensor)):
            raise ValueError("origin must be a numpy array or torch tensor")
        if origin.shape[-1] != 2:
            raise ValueError("origin must have shape (2,) or (N, 2)")
        # Ensure origin has the same leading dimensions as points for broadcasting
        origin = origin.reshape(-1, 2)
        if origin.shape[0] != points.shape[0] and origin.shape[0] != 1:
            raise ValueError("origin must match the number of points or be a single point")

    # Ensure rotation matrix matches the data type of points
    rotation_matrix = rotation_matrix_2d(angle, type(points))

    if isinstance(points, np.ndarray):
        translated_points = points - origin if origin is not None else points.copy()
        rotated_points = np.dot(translated_points, rotation_matrix.T)
        return rotated_points + origin if origin is not None else rotated_points
    elif isinstance(points, torch.Tensor):
        translated_points = points - origin if origin is not None else points.clone()
        rotated_points = torch.matmul(translated_points, rotation_matrix.T)
        return rotated_points + origin if origin is not None else rotated_points
    else:
        raise ValueError("points must be a numpy array or torch tensor")


def classify_points_by_quadrant(points, center=None):
    """
    根据中心点划分四个象限，并归类所有坐标点。
    
    参数:
        points (np.ndarray | torch.Tensor): 形状为 (N, 2) 或 (N, 4) 的 float32 型 numpy 或 torch 张量，表示坐标点集或线段集。
        center (np.ndarray | torch.Tensor, optional): 形状为 (2,) 的 float32 型 numpy 或 torch 张量，中心点坐标。
        
    返回:
        dict: 每个象限对应的点列表，象限按数学的传统顺序排列，使用序号0到3。
    """
    if not isinstance(points, (np.ndarray, torch.Tensor)):
        raise ValueError("points must be a numpy array or torch tensor")
    if len(points.shape) != 2 or points.shape[1] not in [2, 4]:
        raise ValueError("points must have shape (N, 2) or (N, 4)")

    # 处理空输入
    if isinstance(points, np.ndarray) and points.size == 0:
        return {i: points for i in range(4)}
    elif isinstance(points, (torch.Tensor)) and points.numel() == 0:
        return {i: points for i in range(4)}

    if center is None:
        if isinstance(points, np.ndarray):
            cx, cy = np.mean(points[:, :2], axis=0)
        elif isinstance(points, torch.Tensor):
            cx, cy = torch.mean(points[:, :2], dim=0)
    else:
        if not isinstance(center, (np.ndarray, torch.Tensor)):
            raise ValueError("center must be a numpy array or torch tensor")
        if center.shape[-1] != 2:
            raise ValueError("center must have shape (2,)")
        cx, cy = center.reshape(-1)

    # 计算一次相对位置
    if isinstance(points, np.ndarray):
        x, y = points[:, 0], points[:, 1]
    elif isinstance(points, torch.Tensor):
        x, y = points[:, 0], points[:, 1]

    top_right_mask = (x >= cx) & (y >= cy)
    top_left_mask = (x < cx) & (y >= cy)
    bottom_left_mask = (x < cx) & (y < cy)
    bottom_right_mask = (x >= cx) & (y < cy)

    quadrants = {
        0: points[top_right_mask],
        1: points[top_left_mask],
        2: points[bottom_left_mask],
        3: points[bottom_right_mask]
    }

    if points.shape[1] == 4:
        # 对于线段，检查两个端点并合并结果
        x1, y1, x2, y2 = points[:, 0], points[:, 1], points[:, 2], points[:, 3]
        top_right_mask_2 = (x2 >= cx) & (y2 >= cy)
        top_left_mask_2 = (x2 < cx) & (y2 >= cy)
        bottom_left_mask_2 = (x2 < cx) & (y2 < cy)
        bottom_right_mask_2 = (x2 >= cx) & (y2 < cy)

        # 合并跨象限线段的掩码
        quadrants[0] = points[top_right_mask | top_right_mask_2]
        quadrants[1] = points[top_left_mask | top_left_mask_2]
        quadrants[2] = points[bottom_left_mask | bottom_left_mask_2]
        quadrants[3] = points[bottom_right_mask | bottom_right_mask_2]

    # 确保返回的类型与输入类型一致
    for key in quadrants:
        if isinstance(points, torch.Tensor):
            quadrants[key] = quadrants[key].clone()

    return quadrants

def get_convex_hull_segs(convex_points):
    """
    确保凸包顶点是闭合的，并组织为线段。
    
    参数:
        convex_points (np.ndarray): 形状为 (N, 2) 的浮点数数组，表示凸包的点集。
        
    返回:
        np.ndarray: 形状为 (N, 4) 的 float32 数组，包含每个线段的两个端点坐标。
    """
    # 确保 convex_points 是闭合的，即第一个点和最后一个点相同
    if not np.allclose(convex_points[0], convex_points[-1]):
        convex_points = np.vstack((convex_points, convex_points[0]))
        logger.warning("Hull points were not closed. Closing them now.")
    
    # 组织为线段
    segs = np.column_stack((convex_points[:-1], convex_points[1:]))
    return segs.reshape(-1, 4).astype(np.float32)

def get_segment_info(segments):
    """
    向量化计算所有线段的长度、斜率评分以及是否为横向线段。

    参数:
        segments: 形状为 (N, 4) 的浮点数数组或张量，表示线段的起点和终点坐标。

    返回:
        与输入类型相同的张量，形状为 (N, 7)，包含每个线段的两个端点坐标、长度、斜率评分和是否为横向线段。
    """

    # 确定数据类型并检查输入形状
    if not isinstance(segments, (np.ndarray, torch.Tensor)):
        raise ValueError("Unsupported tensor type")
    if segments.shape[-1] < 4:
        raise ValueError(f"segments must have shape (N, M), and M >=4, but got {segments.shape}")

    if isinstance(segments, np.ndarray):
        return _get_segment_info_np(segments)
    elif isinstance(segments, torch.Tensor):
        return _get_segment_info_torch(segments)
    else:
        raise TypeError("Unsupported tensor type")

def _get_segment_info_np(segments):
    x1, y1, x2, y2 = segments.T
    delta_x = x2 - x1
    delta_y = y2 - y1

    lengths = np.sqrt(delta_x**2 + delta_y**2)
    slopes = np.where(delta_x != 0, delta_y / delta_x, np.nan)  # 避免除零错误

    is_horizontal = np.zeros_like(lengths, dtype=np.float32)
    slope_scores = np.full_like(lengths, fill_value=np.nan, dtype=np.float32)  # 初始化为NaN以标记未处理

    mask_vertical = np.isnan(slopes)
    slope_scores[mask_vertical] = 1.0
    is_horizontal[mask_vertical] = 0.0

    mask_zero_slope = ~mask_vertical & (np.abs(slopes) == 0)
    slope_scores[mask_zero_slope] = 1.0
    is_horizontal[mask_zero_slope] = 1.0

    mask_remaining = ~(mask_vertical | mask_zero_slope)
    is_horizontal[mask_remaining] = np.where(np.abs(slopes[mask_remaining]) <= 1, 1.0, 0.0)

    remaining_slopes = slopes[mask_remaining]
    slope_scores[mask_remaining] = np.where(
        np.abs(remaining_slopes) > 1,
        1 - np.abs(1 / remaining_slopes),
        1 - np.abs(remaining_slopes)
    )

    result = np.column_stack((segments, lengths, slope_scores, is_horizontal)).astype(np.float32)
    assert result.shape[1] == 7, "result should have shape (N, 7)"
    return result

def _get_segment_info_torch(segments):
    x1, y1, x2, y2 = [segments[:, i] for i in range(4)]
    delta_x = x2 - x1
    delta_y = y2 - y1

    lengths = torch.sqrt(delta_x**2 + delta_y**2)
    slopes = torch.where(delta_x != 0, delta_y / delta_x, torch.tensor(float('nan')).to(segments.device))

    is_horizontal = torch.zeros_like(lengths, dtype=torch.float32)
    slope_scores = torch.full_like(lengths, fill_value=float('nan'), dtype=torch.float32)

    mask_vertical = torch.isnan(slopes)
    slope_scores[mask_vertical] = 1.0
    is_horizontal[mask_vertical] = 0.0

    mask_zero_slope = ~mask_vertical & (torch.abs(slopes) == 0)
    slope_scores[mask_zero_slope] = 1.0
    is_horizontal[mask_zero_slope] = 1.0

    mask_remaining = ~(mask_vertical | mask_zero_slope)
    is_horizontal[mask_remaining] = torch.where(torch.abs(slopes[mask_remaining]) <= 1, 1.0, 0.0)

    remaining_slopes = slopes[mask_remaining]
    slope_scores[mask_remaining] = torch.where(
        torch.abs(remaining_slopes) > 1,
        1 - torch.abs(1 / remaining_slopes),
        1 - torch.abs(remaining_slopes)
    )

    result = torch.stack((segments[:, 0], segments[:, 1], segments[:, 2], segments[:, 3], lengths, slope_scores, is_horizontal), dim=1)
    assert result.shape[1] == 7, "result should have shape (N, 7)"
    return result


def group_by_endpoint_region(convex_segs_info, image_shape=None):
    """
    根据边界框的对角线交叉分区筛选并返回上右下左区域的线段集。
    
    参数:
        convex_segs_info (np.ndarray): 形状为 (N, M) 的浮点数数组，表示凸包线段的信息，其中 M >= 4。
        image_shape (tuple, optional): 包含图像高度和宽度的元组，默认为 None。
            如果为 None，则根据线段端点的最大/最小值计算分区边界。
        
    返回:
        tuple: 包含四个列表，分别表示上、右、下、左区域的线段集。
    """
    if not isinstance(convex_segs_info, np.ndarray):
        raise ValueError("convex_segs_info must be a numpy array")
    if convex_segs_info.shape[1] < 4:
        raise ValueError("convex_segs_info must have at least 4 columns for coordinates")

    x1, y1, x2, y2 = convex_segs_info[:, :4].T

    # 获取所有端点的x和y坐标
    all_x = np.concatenate([x1, x2])
    all_y = np.concatenate([y1, y2])

    # 根据是否提供 image_shape 来选择分区边界
    if image_shape is not None:
        if not isinstance(image_shape, (list, tuple)) or len(image_shape) != 2:
            raise ValueError("image_shape must be a list or tuple of length 2")
        min_x, max_x = 0, image_shape[1]
        min_y, max_y = 0, image_shape[0]
    else:
        min_x, max_x = np.min(all_x), np.max(all_x)
        min_y, max_y = np.min(all_y), np.max(all_y)

    # 计算边界框的中心点
    center_x = (min_x + max_x) / 2
    center_y = (min_y + max_y) / 2

    # 初始化区域列表
    region_lists = {'top': [], 'right': [], 'bottom': [], 'left': []}

    def classify_point(x, y, cx, cy):
        if y < cy and x >= cx:
            return 'top'
        elif y >= cy and x > cx:
            return 'right'
        elif y > cy and x <= cx:
            return 'bottom'
        elif y <= cy and x < cx:
            return 'left'

    def classify_segment(x1, y1, x2, y2, cx, cy):
        point1_region = classify_point(x1, y1, cx, cy)
        point2_region = classify_point(x2, y2, cx, cy)

        if point1_region == point2_region:
            return point1_region
        else:
            # 检查是否跨过中心点
            if (x1 - cx) * (x2 - cx) <= 0 and (y1 - cy) * (y2 - cy) <= 0:
                return point1_region  # 线段穿过中心点，根据起始点分类
            else:
                # 线段不穿过中心点，按多数点所在象限分类
                points_in_regions = {
                    'top': int((y1 < cy and x1 >= cx) + (y2 < cy and x2 >= cx)),
                    'right': int((y1 >= cy and x1 > cx) + (y2 >= cy and x2 > cx)),
                    'bottom': int((y1 > cy and x1 <= cx) + (y2 > cy and x2 <= cx)),
                    'left': int((y1 <= cy and x1 < cx) + (y2 <= cy and x2 < cx))
                }
                # 返回拥有最多点的区域
                return max(points_in_regions, key=points_in_regions.get)

    for seg in convex_segs_info:
        x1, y1, x2, y2 = seg[:4]
        region = classify_segment(x1, y1, x2, y2, center_x, center_y)
        region_lists[region].append(seg)

    # 将每个区域的线段转换为numpy数组
    top_segs = np.array(region_lists['top'], dtype=convex_segs_info.dtype)
    right_segs = np.array(region_lists['right'], dtype=convex_segs_info.dtype)
    bottom_segs = np.array(region_lists['bottom'], dtype=convex_segs_info.dtype)
    left_segs = np.array(region_lists['left'], dtype=convex_segs_info.dtype)

    return top_segs, right_segs, bottom_segs, left_segs


def draw_contours(image, contours):
    """
    在图像上绘制轮廓。
    
    参数:
        image (numpy.ndarray): 形状为 (H, W, C) 的图像数组，类型为 uint8。
        contours (list of numpy.ndarray): 轮廓列表，每个轮廓是一个形状为 (N, 1, 2) 的数组。
    """
    import matplotlib.pyplot as plt
    
    image_with_contours = image.copy()
    cv2.drawContours(image_with_contours, contours, -1, (0, 255, 0), 2)
    plt.figure(figsize=(10, 5))
    plt.imshow(cv2.cvtColor(image_with_contours, cv2.COLOR_BGR2RGB))
    plt.title('Image with Contours')
    plt.show()

from ..vision_algorithm.similarity import vector_similarity, method_func
def edge_from_convex_points(convex_points, method="cosine", shape=None):
    """
    从凸包点计算每个方向的最佳边线。
    
    参数:
        convex_points (numpy.ndarray or None): 凸包点，如果无凸包则为 None。
        method (str): 使用的方法，默认为'cosine'。
        shape (tuple): mask的形状，默认为None。
        
    返回:
        dict: 每个方向的最佳边线。
    """
    if convex_points is None or convex_points.size == 0:
        logger.warning("No convex hull points found. Returning empty edges.")
        return {side: [np.nan] * 4 for side in ['top', 'right', 'bottom', 'left']}

    convex_segments = get_convex_hull_segs(convex_points)
    min_x, max_x = np.min(convex_points[:, 0]), np.max(convex_points[:, 0])
    min_y, max_y = np.min(convex_points[:, 1]), np.max(convex_points[:, 1])

    boundaries = {
        'top': np.array([min_x, min_y, max_x, min_y]),
        'right': np.array([max_x, min_y, max_x, max_y]),
        'bottom': np.array([max_x, max_y, min_x, max_y]),
        'left': np.array([min_x, max_y, min_x, min_y])
    }

    best_edges = {}
    if method in ["cosine", "logcosh"]:
        convex_segments_directions = segment_to_direction_vector(convex_segments.copy())
        boundaries_directions = {side: segment_to_direction_vector(boundary_line[np.newaxis, :])[0] for side, boundary_line in boundaries.items()}

        for side, boundary_line_dir in boundaries_directions.items():
            similarities = vector_similarity(convex_segments_directions, boundary_line_dir, method, shape=shape)
            if similarities.size > 0:
                best_idx = np.argmax(similarities)
                best_edges[side] = convex_segments[best_idx]
            else:
                best_edges[side] = [np.nan] * 4
    else:
        for side, boundary_line in boundaries.items():
            similarities = vector_similarity(convex_segments, boundary_line, method, shape=shape)
            if similarities.size > 0:
                best_idx = np.argmax(similarities)
                best_edges[side] = convex_segments[best_idx]
            else:
                best_edges[side] = [np.nan] * 4

    return best_edges

def cos_sim_convex_edges(convex_points, shape):
    """
    计算所有凸包线段与上右下左边框线的余弦相似度。
    
    参数:
        convex_points (numpy.ndarray): 凸包点。
        shape (tuple): mask的形状。
        
    返回:
        dict: 每个方向的凸包线段余弦相似度列表。
    """
    convex_segs = get_convex_hull_segs(convex_points)
    min_x, max_x = np.min(convex_points[:, 0]), np.max(convex_points[:, 0])
    min_y, max_y = np.min(convex_points[:, 1]), np.max(convex_points[:, 1])

    boundaries = {
        'top': np.array([min_x, min_y, max_x, min_y]),
        'right': np.array([max_x, min_y, max_x, max_y]),
        'bottom': np.array([max_x, max_y, min_x, max_y]),
        'left': np.array([min_x, max_y, min_x, min_y])
    }

    sim_scores = {}
    sim_lengths = {}
    convex_segs_directions = segment_to_direction_vector(convex_segs.copy()) # 将凸包线段转换为方向向量
    for side, boundary_line in boundaries.items():
        boundary_line_dir = segment_to_direction_vector(boundary_line[np.newaxis, :])[0] # 将边框线段转换为方向向量
        sims = vector_similarity(convex_segs_directions, boundary_line_dir, method="cosine", shape=shape)
        sim_scores[side] = sims
        for idx, sim in enumerate(sims):
            convex_seg_length = np.linalg.norm(np.array(convex_segs[idx][2:]) - np.array(convex_segs[idx][:2])) # 计算线段长度
            side_edge_length = np.linalg.norm(boundary_line)
            sim_lengths[side] = convex_seg_length * sim / side_edge_length

    return sim_scores, sim_lengths