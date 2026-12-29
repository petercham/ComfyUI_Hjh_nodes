import torch

# 按照图像大小调整卷积核大小
def kernel_size_from_shape(shape):
    """
    根据mask的形状计算合适的kernel size
    :param shape: (height, width) 形状
    :return: 计算后的kernel size
    """
    h, w = shape
    shortest = min(h, w)
    if shortest <= 1:
        return 0  # 跳过羽化
    kernel_size = int(shortest / 2)
    if kernel_size % 2 == 0:
        kernel_size += 1
    if kernel_size < 3:
        return 0  # 跳过羽化
    return kernel_size

# 根据非零元素计算卷积核大小
def kernel_size_from_nonzero(source):
    """
    根据源数据的非零元素界定h, w，并计算合适的kernel size
    :param source: 输入的源数据
    :return: 计算后的kernel size
    """
    non_zero_indices = torch.nonzero(source)
    if non_zero_indices.numel() == 0:
        return 0  # 没有非零元素，跳过羽化
    
    min_y, min_x = non_zero_indices.min(dim=0).values[:2]
    max_y, max_x = non_zero_indices.max(dim=0).values[:2]
    
    h = max_y - min_y + 1
    w = max_x - min_x + 1
    
    return kernel_size_from_shape((h, w))