import numpy as np

from ..utils.logger import logger

"""
基础算法使用Numpy库，底层操作内存有连续性，所以可以将复杂的算法拆分为多个简单步骤，提高代码的可读性，而不牺牲性能。
以下所有方法的参数规格:
A (numpy.ndarray): 形状为 (n, m) 的向量组。
B (numpy.ndarray): 形状为 (m,) 的指定向量。
"""
def cosine_similarity(A, B):
    """
    计算余弦相似度。

    返回:
    numpy.ndarray: 形状为 (n,) 的余弦相似度数组，范围在 [-1, 1]。
    """
    dot_product = np.dot(A, B)  # 计算A和B的点积
    norm_A = np.linalg.norm(A, axis=1)  # 计算A的每一行的范数
    norm_B = np.linalg.norm(B)  # 计算B的范数
    return dot_product / (norm_A * norm_B)  # 计算余弦相似度

def logcosh_diff(A, B):
    """
    计算对数双曲余弦误差（LogCosh）。

    返回:
    numpy.ndarray: 形状为 (n,) 的 LogCosh 数组，范围在 [0, inf]。
    """
    cosh = np.cosh(A - B)  # 计算A和B的每一行的双曲余弦
    lg = np.log(cosh)  # 计算A和B的每一行的双曲余弦的对数误差，即 LogCosh
    return np.mean(lg, axis=1)  # 计算A和B的每一行的 LogCosh 的均值，使结果平均化，因为平滑且对称的误差度量方法更适合回归问题，忽略噪声。

def euclidean_distance(A, B):
    """
    计算欧几里得距离。

    返回:
    numpy.ndarray: 形状为 (n,) 的欧几里得距离数组，范围在 [0, inf]。
    """
    return np.linalg.norm(A - B, axis=1)  # 计算A和B的每一行的欧几里得距离

def manhattan_distance(A, B):
    """
    计算曼哈顿距离。

    返回:
    numpy.ndarray: 形状为 (n,) 的曼哈顿距离数组，范围在 [0, inf]。
    """
    return np.sum(np.abs(A - B), axis=1)  # 计算A和B的每一行的曼哈顿距离

def max_diff(A, B):
    """
    计算最大差异（MaxDiff）。

    返回:
    numpy.ndarray: 形状为 (n,) 的 MaxDiff 数组，范围在 [0, inf]。
    """
    maxdiff = np.max(np.abs(A - B), axis=1)  # 计算A和B的每一行的 MaxDiff
    return maxdiff

def mae_diff(A, B):
    """
    计算平均绝对误差（MAE）。

    返回:
    numpy.ndarray: 形状为 (n,) 的 MAE 数组，范围在 [0, inf]。
    """
    mae = np.mean(np.abs(A - B), axis=1)  # 计算A和B的每一行的 MAE
    return mae

def mse_diff(A, B):
    """
    计算均方误差（MSE）。

    返回:
    numpy.ndarray: 形状为 (n,) 的归一化 MSE 数组，范围在 [0, inf]。
    """
    mse = np.mean((A - B) ** 2, axis=1)  # 计算A和B的每一行的 MSE
    return mse

def rmse_diff(A, B):
    """
    计算均方根误差（RMSE）。

    返回:
    numpy.ndarray: 形状为 (n,) 的 RMSE 数组，范围在 [0, inf]。
    """
    rmse = np.sqrt(np.mean((A - B) ** 2, axis=1))  # 计算A和B的每一行的 RMSE
    return rmse

def mape_diff(A, B):
    """
    计算平均绝对百分比误差（MAPE）。

    返回:
    numpy.ndarray: 形状为 (n,) 的 MAPE 数组，范围在 [0, inf]。
    """
    mape = np.mean(np.abs((A - B) / B), axis=1)  # 计算A和B的每一行的 MAPE
    return mape

def msle_diff(A, B):
    """
    计算均方对数误差（MSLE）。

    返回:
    numpy.ndarray: 形状为 (n,) 的 MSLE 数组，范围在 [0, inf]。
    """
    msle = np.mean((np.log1p(A) - np.log1p(B)) ** 2, axis=1)  # 计算A和B的每一行的 MSLE
    return msle

def rmsle_diff(A, B):
    """
    计算均方根对数误差（RMSLE）。

    返回:
    numpy.ndarray: 形状为 (n,) 的 RMSLE 数组，范围在 [0, inf]。
    """
    rmsle = np.sqrt(np.mean((np.log1p(A) - np.log1p(B)) ** 2, axis=1))  # 计算A和B的每一行的 RMSLE
    return rmsle

def similarity_from_normalize_distance(distances, method="euclidean", shape=None):
    """
    将距离或误差转换为相似度评分，其中误差为 0 时得分为 1，最大可能误差得分接近 0。
    
    参数:
    distances (numpy.ndarray): 形状为 (n,) 的距离或误差数组。
    method (str): 所使用的距离或误差计算方法。
    shape (tuple or None): 图像的高度和宽度 (H, W)，用于计算默认的最大距离。
    
    返回:
    numpy.ndarray: 形状为 (n,) 的归一化相似度数组。
    """
    if np.allclose(distances, 0):  # 如果所有距离都是 0，则返回全 1 数组
        return np.ones_like(distances)
    
    if shape is not None:
        H, W = shape
        if "euc" in method:
            max_distance = np.sqrt(W**2 + H**2)
        elif "man" in method:
            max_distance = 2 * (W + H)
        elif "max" in method:
            max_distance = 1  # Max 的最大值为 1（假设值范围为 [0, 1]）
        elif method in ["mae", "mse"]:
            max_distance = np.max([W, H])
        elif method == "rmse":
            max_distance = np.sqrt((W**2 + H**2) / 2)
        elif method in ["msle", "rmsle"]:
            max_distance = np.log1p(np.max([W, H]))
        elif "logcosh" in method:
            max_distance = np.sqrt(W**2 + H**2)  # LogCosh 的最大值近似为对角线距离
        elif "mape" in method:
            max_distance = 100  # MAPE 的最大值为 100%
        else:
            raise ValueError(f"不支持的归一化方法 {method}")
    
    if max_distance == 0:
        return np.ones_like(distances)  # 如果所有误差相等，假设它们完全相同
    
    return 1 - distances / max_distance

def vector_similarity(vectors, reference, method="cos", **kwargs):
    """
    计算向量组与指定向量之间的相似度。

    参数:
    vectors (numpy.ndarray): 形状为 (n, m) 的向量组，或形状为 (m,) 的单个向量。
    reference (numpy.ndarray): 形状为 (m,) 的指定参照向量。
    method (str): 相似度计算方法，可选值为 'cos', 'euc', 'man', 'max', 'mae', 'mse', 'rmse', 'mape', 'msle', 'rmsle', 'logcosh'。
    **kwargs: 其他参数，根据 method 的不同，可以传递不同的参数。

    返回:
    numpy.ndarray: 形状为 (n,) 的相似度数组。
    """
    # 输入参数合法性检查
    if not isinstance(vectors, np.ndarray):
        raise ValueError("vectors 必须是 numpy.ndarray 类型")
    if not isinstance(reference, np.ndarray) or reference.ndim != 1:
        raise ValueError("reference 必须是形状为 (m,) 的一维数组")

    # 处理 vectors 的形状
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    elif vectors.ndim > 2:
        raise ValueError("vectors 的维度必须为 1 或 2")

    # 处理 reference 的长度
    if reference.shape[0] < vectors.shape[1]:
        vectors = vectors[:, :reference.shape[0]]
    elif reference.shape[0] > vectors.shape[1]:
        raise ValueError("reference 的长度不能大于 vectors 的列数")
    
    shape = kwargs.get('shape')

    # 根据 method 选择相似度计算函数
    method = method.lower()
    if method not in method_func:
        raise ValueError(f"不支持的相似度计算方法: {method}")

    similarity_func = method_func[method]

    try:
        # 计算相似度或距离
        similarities = similarity_func(vectors, reference)
        logger.debug(f"相似度、差异度、距离方法 {method}，计算结果: {similarities}")

        # 如果 method 需要归一化，则调用 similarity_from_normalize_distance 方法
        if method not in no_normalize:
            similarities = similarity_from_normalize_distance(similarities, method, shape)
        
        return similarities
    except ZeroDivisionError as e:
        raise ValueError("相似度计算过程中出现除零错误") from e


# 相似度或距离、差异方法字典
method_func = {
    "cos": cosine_similarity,
    "euc": euclidean_distance,
    "man": manhattan_distance,
    "max": max_diff,
    "mae": mae_diff,
    "mse": mse_diff,
    "rmse": rmse_diff,
    "mape": mape_diff,
    "msle": msle_diff,
    "rmsle": rmsle_diff,
    "logcosh": logcosh_diff,
}

# 需要归一化的方法列表
no_normalize = [
    "cos",
]