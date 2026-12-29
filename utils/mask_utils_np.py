import numpy as np

def calc_mask_gravity_np(mask, threshold=1e-5):
    """
    计算掩模的重心。
    
    参数:
        mask (numpy.ndarray): 形状为 (B, H, W) 的掩码数组，类型为 float。
        threshold (float): 阈值，小于该值的掩码值将被视为0。
    
    返回:
        numpy.ndarray: 形状为 (B, 2) 的重心坐标数组，每行包含 x 和 y 坐标。
    """
    # 添加调试信息
    print(f"Input mask shape: {mask.shape}")
    print(f"Input mask min value: {mask.min()}, max value: {mask.max()}")

    batch_size, height, width = mask.shape
    
    # 创建网格坐标矩阵
    y_grid, x_grid = np.ogrid[:height, :width]
    y_grid = y_grid[np.newaxis, :, :]  # 扩展到与mask相同的batch维度
    x_grid = x_grid[np.newaxis, :, :]
    
    # 对掩码进行阈值处理，将小于阈值的值视为0
    thresholded_mask = mask.copy()
    thresholded_mask[thresholded_mask < threshold] = 0
    
    # 获取非零元素的索引和值
    non_zero_values = thresholded_mask
    total_weight = non_zero_values.sum(axis=(1, 2), keepdims=True)
    
    # 检查是否有全零掩码
    valid_masks = total_weight > 0
    invalid_masks = ~valid_masks.squeeze()

    # 计算非零元素的加权和
    weighted_sum_x = (x_grid * thresholded_mask).sum(axis=(1, 2))
    weighted_sum_y = (y_grid * thresholded_mask).sum(axis=(1, 2))

    # 初始化中心坐标张量
    center_tensor = np.zeros((batch_size, 2), dtype=np.float32)

    # 对于有效掩码，计算重心坐标
    if np.any(valid_masks):
        center_tensor[valid_masks.squeeze(), 0] = weighted_sum_x[valid_masks.squeeze()] / total_weight[valid_masks.squeeze()]
        center_tensor[valid_masks.squeeze(), 1] = weighted_sum_y[valid_masks.squeeze()] / total_weight[valid_masks.squeeze()]

    # 对于无效掩码（全零），设置重心为掩码的中心位置
    if np.any(invalid_masks):
        center_tensor[invalid_masks] = [width / 2, height / 2]

    # 添加调试信息
    for b in range(batch_size):
        print(f"Batch {b} total weight: {total_weight[b]}")
        print(f"Batch {b} center: {center_tensor[b]}")

    print(f"Final center tensor shape: {center_tensor.shape}")
    return center_tensor


import cv2

def layout_offset_score(target_masks, reference_mask):
    """
    计算每个批次的最大积，指导合成图像时背景mask的缩放和贴入位置。
    
    参数:
    target_masks (numpy.ndarray): 原始的bg_mask，形状为 (b, h, w)，数据类型为 uint8 或 float32。
    reference_mask (numpy.ndarray): 由invert_fg_mask的最大封闭区域得到的mask，形状为 (1, h, w) 或 (h, w)，数据类型为 uint8 或 float32。
    
    返回:
    max_products (numpy.ndarray): 归一化后的view_area与view_ratio的乘积，形状为 (b,)。
    """
    # 确保 reference_mask 是 (h, w) 形状，如果有多batch只取第一个 batch
    if len(reference_mask.shape) > 2:
        reference_mask = reference_mask[0]  # 取第一个 batch 并去掉 h, w 以后的维度

    # 兼容 uint8 和 float 型数据
    if reference_mask.dtype != np.uint8:
        # 确保 float 数据在 0~1 之间并转换为 [0, 255] 范围的 uint8 类型
        reference_mask = np.clip(reference_mask, 0.0, 1.0)
        reference_mask = (reference_mask * 255).astype(np.uint8)
    invert_fg_mask = np.where(reference_mask > 0, 0, 255).astype(np.uint8)  # 反转前景掩码

    # 查找最大封闭区域并创建新的参考掩码
    contours, _ = cv2.findContours(invert_fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 如果没有找到有效的封闭区域，返回全零结果
    if not contours:
        return np.zeros(target_masks.shape[0])

    # 找到面积最大的轮廓
    max_contour = max(contours, key=cv2.contourArea)

    # 创建一个新的掩码来保存最大封闭区域
    max_contour_mask = np.zeros_like(invert_fg_mask)
    cv2.drawContours(max_contour_mask, [max_contour], -1, color=255, thickness=cv2.FILLED)

    # 将最大封闭区域的掩码调整为 (1, h, w) 形状
    max_contour_mask = np.expand_dims(max_contour_mask, axis=0)

    # 将最大封闭区域的掩码广播到 target_masks 的 batch 维度
    broadcasted_max_contour_mask = np.repeat(max_contour_mask, target_masks.shape[0], axis=0)

    # 计算 max_bg_area
    max_bg_area = np.count_nonzero(broadcasted_max_contour_mask == 0, axis=(1, 2))

    # 计算 view_area 和 view_ratio
    view_area = np.sum((target_masks > 0) & (broadcasted_max_contour_mask > 0), axis=(1, 2))
    full_area = np.sum(target_masks > 0, axis=(1, 2))

    # 处理特殊情况：full_area 或 max_bg_area 为 0
    view_ratio = np.divide(view_area, full_area, out=np.zeros_like(view_area), where=full_area != 0)
    normalized_view_area = np.divide(view_area, max_bg_area, out=np.zeros_like(view_area), where=max_bg_area != 0)

    # 计算最大积
    max_products = normalized_view_area * view_ratio

    return max_products


from skimage.measure import label, regionprops
def retain_largest_true_region_np(mask_bool):
        """
        保留 NumPy 掩码中最大的连通非零区域。

        参数:
            mask_bool (np.ndarray): 布尔类型的掩码。

        返回:
            np.ndarray: 与输入形状一致的布尔掩码，仅保留最大的连通非零区域。
        """

        # 标记连通区域
        labeled_mask = label(mask_bool)
        regions = regionprops(labeled_mask)

        # 查找最大的连通区域
        if regions:
            largest_region = max(regions, key=lambda x: x.area)
            largest_mask = labeled_mask == largest_region.label
        else:
            largest_mask = np.zeros_like(mask_bool, dtype=bool)

        return largest_mask

def find_best_scale_and_place(target_mask, reference_mask, threshold=4e-3, iterations=10, step=5):
    """
    根据target_mask和reference_mask计算最佳缩放比例和放置位置。

    参数:
    target_mask (numpy.ndarray): 输入的目标掩码，形状为 (b, h, w)，其中b是batch大小，h和w分别是高度和宽度。
    reference_mask (numpy.ndarray): 输入的参考掩码，形状为 (1, h, w)，用于确定对齐和缩放的基准。
    iterations (int): 迭代次数，表示尝试不同缩放比例的次数。
    step (float): 每次迭代缩放比例的变化步长。

    返回:
    offset_place_box (tuple): 最佳缩放后的目标掩码在原始目标掩码中的放置框，格式为 (x, y, width, height)。
    best_height_scale (float): 最佳缩放高比例。
    best_width_scale (float): 最佳缩放宽比例。
    """
    # 确保 reference_mask 是 (h, w) 形状，如果有多batch只取第一个 batch
    if len(reference_mask.shape) > 2:
        reference_mask = reference_mask[0]  # 取第一个 batch 并去掉 h, w 以后的维度

    b, h, w = target_mask.shape

    # 步骤2：找到两个mask的非零区域t_nonzero和r_nonzero
    t_nonzero = np.nonzero(target_mask)

    # 应用阈值创建二值化的reference_mask
    if reference_mask.dtype == np.uint8:
        threshold = int(255 * threshold)

    binary_ref_mask = np.where(reference_mask > threshold, 255, 0).astype(np.uint8)
    r_nonzero = np.nonzero(binary_ref_mask)

    # 步骤3：反转r_nonzero，找到反转后的非零区域中的最大封闭区r_place
    invert_ref_mask = cv2.bitwise_not(binary_ref_mask)
    contours, _ = cv2.findContours(invert_ref_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_contour = max(contours, key=cv2.contourArea) if contours else None
    r_place = np.zeros_like(binary_ref_mask)
    if max_contour is not None:
        cv2.drawContours(r_place, [max_contour], -1, color=255, thickness=cv2.FILLED)

    # 步骤4：求解t_nonzero和r_place的均值坐标t_mean_point和r_mean_point，基于灰度信息加权
    t_coords = np.column_stack(t_nonzero)
    t_weights = target_mask[t_nonzero]
    t_mean_point = np.average(t_coords, axis=0, weights=t_weights).astype(int)

    r_coords = np.column_stack(r_nonzero)
    r_weights = binary_ref_mask[r_nonzero]
    r_mean_point = np.average(r_coords, axis=0, weights=r_weights).astype(int)

    # 步骤5：将t_mean_point对齐r_mean_point
    offset = r_mean_point - t_mean_point

    # 步骤6：计算使t_nonzero被r_place完整包含的最大缩放比max_contain_scale；
    # 和使t_nonzero完整包含r_place的最小缩放比min_cover_scale
    max_contain_scale = calculate_max_contain_scale(t_nonzero, r_place)
    min_cover_scale = calculate_min_cover_scale(t_nonzero, r_place)

    # 步骤7：在max_contain_scale与min_cover_scale和1的较小值之间，按指定迭代次数和步长执行循环检测，
    # 求解并返回最佳缩放比。
    best_scale = 1.0
    best_score = 0.0
    for i in range(iterations):
        scale = max_contain_scale + i * step
        if scale > min(min_cover_scale, 1.0): 
            break

        scaled_t_nonzero = apply_scaling(t_nonzero, scale, offset)
        score = layout_offset_score(scaled_t_nonzero, r_place)

        if score > best_score:
            best_score = score
            best_scale = scale

    # 步骤8：应用最佳缩放比，缩放target_mask，并按对齐后的t_mean_point置入原始target_mask的box
    final_scaled_t_nonzero = apply_scaling(t_nonzero, best_scale, offset)
    offset_place_box = box_offset_mask(final_scaled_t_nonzero, reference_mask.shape[1:])

    return offset_place_box, best_scale, best_scale

