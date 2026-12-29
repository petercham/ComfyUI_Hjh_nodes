import torch
import numpy as np
import math
from .face_landmark_map import FEATURES_5, FEATURES_68, FEATURES_106

# ==================== 辅助函数 ====================
def _to_tensor(data):
    """将输入数据转换为PyTorch张量"""
    if isinstance(data, torch.Tensor):
        return data.clone().detach()
    elif isinstance(data, np.ndarray):
        return torch.from_numpy(data.astype(np.float32))
    else:
        return torch.tensor(data, dtype=torch.float32)

def _to_original_type(data, original):
    """将计算结果转换回原始类型"""
    if original is None or isinstance(original, np.ndarray):
        if torch.is_tensor(data):
            return data.numpy() if data.requires_grad else data.detach().numpy()
        return data
    return data

def _get_tensor_ops():
    """获取张量运算接口（兼容PyTorch和NumPy）"""
    return {
        'mean': torch.mean,
        'norm': torch.norm,
        'matmul': torch.matmul,
        'atan2': torch.atan2,
        'cos': torch.cos,
        'sin': torch.sin,
        'stack': torch.stack,
        'eye': lambda *args, **kwargs: torch.eye(*args, **kwargs, dtype=torch.float32),
        'pad': torch.nn.functional.pad,
        'pi': torch.tensor(math.pi)
    }

# ==================== 核心功能 ====================
def draw_feature(image, landmark):
    """在图像上绘制关键点"""
    # 实现保持不变...
    pass

def get_feature_dict(n_points):
    """根据关键点数选择特征字典"""
    if n_points == 5:
        return FEATURES_5
    elif n_points == 68:
        return FEATURES_68
    elif n_points == 106:
        return FEATURES_106
    else:
        raise ValueError(f"不支持 {n_points} 个关键点，仅支持 5、68 或 106 点")

def extract_features(landmark, feature_dict=None):
    """提取关键点特征"""
    if feature_dict is None:
        feature_dict = get_feature_dict(landmark.shape[0])
    
    left_eye_idx = feature_dict['left_eye']
    right_eye_idx = feature_dict['right_eye']
    nose_tip_idx = feature_dict['nose_tip']
    
    left_eye = torch.mean(landmark[left_eye_idx], dim=0, keepdim=True)
    right_eye = torch.mean(landmark[right_eye_idx], dim=0, keepdim=True)
    nose_tip = landmark[nose_tip_idx]
    
    return left_eye, right_eye, nose_tip

def get_face_center(landmark, feature_dict=None):
    """计算人脸中心点"""
    left_eye, right_eye, nose_tip = extract_features(landmark, feature_dict)
    face_center = (left_eye + right_eye + nose_tip) / 3
    return face_center.squeeze(0)

# ==================== 对齐功能 ====================
def align_translate(target_landmark, source_landmark):
    """平移对齐"""
    # 转换输入并记录原始类型
    orig_target = target_landmark
    orig_source = source_landmark
    target = _to_tensor(target_landmark)
    source = _to_tensor(source_landmark)
    
    # 校验输入
    if target.dim() != 2 or source.dim() != 2:
        raise ValueError("关键点必须是2D数组 (n_points, 2/3)")
    if target.shape[1] not in [2, 3] or source.shape[1] not in [2, 3]:
        raise ValueError("关键点维度必须是2或3")
    
    # 获取特征字典
    tgt_dict = get_feature_dict(target.shape[0])
    src_dict = get_feature_dict(source.shape[0])
    
    # 计算平移向量
    tgt_center = get_face_center(target, tgt_dict)
    src_center = get_face_center(source, src_dict)
    translation_vector = tgt_center - src_center
    
    # 应用平移
    aligned = source + translation_vector
    
    # 转换回原始类型
    return _to_original_type(aligned, orig_source)

def align_scale(target_landmark, source_landmark):
    """缩放对齐"""
    # 转换输入并记录原始类型
    orig_target = target_landmark
    orig_source = source_landmark
    target = _to_tensor(target_landmark)
    source = _to_tensor(source_landmark)
    
    # 校验输入
    if target.dim() != 2 or source.dim() != 2:
        raise ValueError("关键点必须是2D数组 (n_points, 2/3)")
    if target.shape[1] not in [2, 3] or source.shape[1] not in [2, 3]:
        raise ValueError("关键点维度必须是2或3")
    
    # 获取特征字典
    tgt_dict = get_feature_dict(target.shape[0])
    src_dict = get_feature_dict(source.shape[0])
    
    # 提取特征
    tgt_left_eye, tgt_right_eye, tgt_nose_tip = extract_features(target, tgt_dict)
    src_left_eye, src_right_eye, src_nose_tip = extract_features(source, src_dict)
    
    # 计算眼部距离
    tgt_eyes_distance = torch.norm(tgt_right_eye - tgt_left_eye)
    src_eyes_distance = torch.norm(src_right_eye - src_left_eye)
    
    # 计算鼻尖到眼睛中心的距离
    tgt_eyes_center = (tgt_left_eye + tgt_right_eye) / 2
    src_eyes_center = (src_left_eye + src_right_eye) / 2
    tgt_nose_dist = torch.norm(tgt_nose_tip - tgt_eyes_center)
    src_nose_dist = torch.norm(src_nose_tip - src_eyes_center)
    
    # 计算缩放因子
    scale_eye = tgt_eyes_distance / src_eyes_distance
    scale_nose = tgt_nose_dist / src_nose_dist
    scale_factor = (scale_eye + scale_nose) / 2
    
    # 计算源中心点
    src_center = get_face_center(source, src_dict)
    
    # 应用缩放
    aligned = (source - src_center) * scale_factor + src_center
    
    # 转换回原始类型
    return _to_original_type(aligned, orig_source)

def align_rotate(target_landmark, source_landmark, target_pose=None, source_pose=None):
    """旋转对齐"""
    # 转换输入并记录原始类型
    orig_target = target_landmark
    orig_source = source_landmark
    target = _to_tensor(target_landmark)
    source = _to_tensor(source_landmark)
    
    # 校验输入
    if target.dim() != 2 or source.dim() != 2:
        raise ValueError("关键点必须是2D数组 (n_points, 2/3)")
    if target.shape[1] not in [2, 3] or source.shape[1] not in [2, 3]:
        raise ValueError("关键点维度必须是2或3")
    
    # 获取或计算姿态
    tgt_pose = get_pose(target) if target_pose is None else _to_tensor(target_pose)
    src_pose = get_pose(source) if source_pose is None else _to_tensor(source_pose)
    
    # 计算姿态差异并转换为弧度
    pose_diff = tgt_pose - src_pose
    pitch_diff = -pose_diff[0] * (math.pi / 180.0)
    yaw_diff = -pose_diff[1] * (math.pi / 180.0)
    roll_diff = pose_diff[2] * (math.pi / 180.0)
    
    # 获取旋转矩阵
    R = _rotation_matrix_3d(pitch_diff, yaw_diff, roll_diff, tgt_pose, src_pose)
    
    # 计算源中心点
    n_source = source.shape[0]
    src_dict = get_feature_dict(n_source)
    src_center = get_face_center(source, src_dict)
    
    # 应用旋转
    if target.shape[1] == 2:
        # 2D 旋转
        centered = source - src_center
        padded = torch.nn.functional.pad(centered, (0, 1), value=1)  # 添加z坐标
        rotated = torch.mm(padded, R.t())
        aligned = rotated[:, :2] + src_center
    else:
        # 3D 旋转
        centered = source - src_center
        rotated = torch.mm(centered, R.t())
        aligned = rotated + src_center
    
    # 转换回原始类型
    return _to_original_type(aligned, orig_source)

def _rotation_matrix_3d(rx, ry, rz, tgt_pose, src_pose):
    """创建3D旋转矩阵"""
    # 确保输入为标量
    rx, ry, rz = float(rx), float(ry), float(rz)
    
    # 构建基本旋转矩阵
    cos_rx, sin_rx = math.cos(rx), math.sin(rx)
    cos_ry, sin_ry = math.cos(ry), math.sin(ry)
    cos_rz, sin_rz = math.cos(rz), math.sin(rz)
    
    # 创建旋转矩阵
    Rx = torch.tensor([
        [1, 0, 0],
        [0, cos_rx, -sin_rx],
        [0, sin_rx, cos_rx]
    ], dtype=torch.float32)
    
    Ry = torch.tensor([
        [cos_ry, 0, sin_ry],
        [0, 1, 0],
        [-sin_ry, 0, cos_ry]
    ], dtype=torch.float32)
    
    Rz = torch.tensor([
        [cos_rz, -sin_rz, 0],
        [sin_rz, cos_rz, 0],
        [0, 0, 1]
    ], dtype=torch.float32)
    
    # 确定旋转顺序 (根据姿态大小)
    tgt_sum = torch.sum(torch.abs(tgt_pose))
    src_sum = torch.sum(torch.abs(src_pose))
    
    if tgt_sum > src_sum:
        R = Rz @ Ry @ Rx  # Z, Y, X 顺序
    else:
        R = Rx @ Ry @ Rz  # X, Y, Z 顺序
    
    return R

def get_pose(landmark):
    """计算关键点姿态"""
    # 确保输入为张量
    lm = landmark if torch.is_tensor(landmark) else _to_tensor(landmark)
    
    # 获取特征字典
    n = lm.shape[0]
    feature_dict = get_feature_dict(n)
    
    # 提取特征点
    left_eye, right_eye, nose_tip = extract_features(lm, feature_dict)
    
    # 计算眼部向量
    eyes_vector = right_eye - left_eye
    horizontal_vector = eyes_vector[0, :2]  # 仅考虑x,y
    
    # 计算鼻尖到眼中心的向量
    eyes_center = (left_eye + right_eye) / 2
    nose_vector = nose_tip - eyes_center
    
    # 计算滚转角 (围绕z轴)
    roll = torch.atan2(horizontal_vector[1], horizontal_vector[0])
    
    # 计算偏航角和俯仰角
    yaw = torch.atan2(nose_vector[0, 0], torch.norm(eyes_vector))
    pitch = torch.atan2(nose_vector[0, 1], torch.norm(eyes_vector))
    
    # 转换为角度 (度)
    pose = torch.tensor([
        pitch.item() * (180.0 / math.pi),
        yaw.item() * (180.0 / math.pi),
        roll.item() * (180.0 / math.pi)
    ])
    
    return pose

def align_landmark(target_landmark, source_landmark, target_pose=None, source_pose=None):
    """完整对齐流程"""
    # 记录原始类型
    orig_target = target_landmark
    orig_source = source_landmark
    
    # 执行对齐步骤
    rotated = align_rotate(target_landmark, source_landmark, target_pose, source_pose)
    scaled = align_scale(target_landmark, rotated)
    translated = align_translate(target_landmark, scaled)
    
    # 转换回原始类型
    return (
        _to_original_type(scaled, orig_source),
        _to_original_type(translated, orig_source),
        _to_original_type(translated, orig_source)
    )

# ==================== 批量处理优化 ====================
def batch_align_landmark(target_landmarks, source_landmarks, target_poses=None, source_poses=None):
    """
    批量对齐关键点 (优化性能)
    
    参数:
        target_landmarks: 目标关键点列表/数组 (batch_size, n_points, 2/3)
        source_landmarks: 源关键点列表/数组 (batch_size, n_points, 2/3)
        target_poses: 目标姿态列表/数组 (batch_size, 3) 或 None
        source_poses: 源姿态列表/数组 (batch_size, 3) 或 None
    
    返回:
        tuple: (scaled_landmarks, translated_landmarks, aligned_landmarks)
    """
    # 转换为PyTorch张量
    targets = _to_tensor(target_landmarks)
    sources = _to_tensor(source_landmarks)
    
    # 处理姿态参数
    t_poses = None
    s_poses = None
    
    if target_poses is not None:
        t_poses = _to_tensor(target_poses)
    if source_poses is not None:
        s_poses = _to_tensor(source_poses)
    
    # 批量处理容器
    batch_size = targets.shape[0]
    scaled = torch.zeros_like(sources)
    translated = torch.zeros_like(sources)
    aligned = torch.zeros_like(sources)
    
    # 批量处理
    for i in range(batch_size):
        tgt_lm = targets[i]
        src_lm = sources[i]
        
        t_pose = t_poses[i] if t_poses is not None else None
        s_pose = s_poses[i] if s_poses is not None else None
        
        # 执行对齐
        rot_lm = align_rotate(tgt_lm, src_lm, t_pose, s_pose)
        sca_lm = align_scale(tgt_lm, rot_lm)
        tra_lm = align_translate(tgt_lm, sca_lm)
        
        scaled[i] = sca_lm
        translated[i] = tra_lm
        aligned[i] = tra_lm
    
    # 转换回原始类型
    orig_type = type(source_landmarks[0]) if isinstance(source_landmarks, list) else type(source_landmarks)
    
    return (
        _to_original_type(scaled, orig_type),
        _to_original_type(translated, orig_type),
        _to_original_type(aligned, orig_type)
    )