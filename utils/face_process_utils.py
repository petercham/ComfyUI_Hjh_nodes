import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from skimage import transform, measure
from .image_utils import np_to_mask

#HJH's Utils
'''
FACIAL_LANDMARKS_68_IDXS = {
    "mouth": (48, 68),
    "right_eyebrow": (17, 22),
    "left_eyebrow": (22, 27),
    "right_eye": (36, 42),
    "left_eye": (42, 48),
    "nose": (27, 36),
    "jaw": (0, 17)
}
'''
        
# import pydevd_pycharm
# pydevd_pycharm.settrace('49.7.62.197', port=10090, stdoutToServer=True, stderrToServer=True)

def safe_get_box_mask_keypoints(image, retinaface_result, face_seg, mask_type, crop_ratio=None):
    '''
    输入:
        image                   输入图像
        retinaface_result       RetinaFace 检测的结果
        crop_ratio              面部裁剪和扩展的比例，默认为1表示不扩展
        face_seg                面部分割模型
        mask_type               面部分割的方法类型，可以是 "skin" 表示皮肤分割，也可以是其他类型表示轮廓分割
    
    输出:
        retinaface_boxs         扩展后的框相对于原图的位置
        retinaface_keypoints    关键点相对于原图的位置
        retinaface_mask_pils    分割结果的 PIL 图像对象
        retinaface_mask_nps     分割结果的 NumPy 数组形式
    '''
    # 默认的裁剪比例
    crop_ratio = crop_ratio if crop_ratio is not None else 1
    
    # 获取图像的高度、宽度和通道数
    h, w, c = np.shape(image)
    
    # 如果检测到了人脸框
    if len(retinaface_result['boxes']) != 0:
        retinaface_boxs = []      # 存储扩展后的框
        retinaface_keypoints = [] # 存储关键点
        retinaface_mask_pils = [] # 存储分割结果的 PIL 图像
        retinaface_masks = []     # 存储分割结果的 NumPy 数组
        
        # 遍历所有检测到的人脸框
        for index in range(len(retinaface_result['boxes'])):
            # 获取 RetinaFace 的框并进行扩展
            retinaface_box = np.array(retinaface_result['boxes'][index])
            
            # 计算脸部的宽度和高度
            face_width = retinaface_box[2] - retinaface_box[0]
            face_height = retinaface_box[3] - retinaface_box[1]
            
            # 扩展框的四个边界
            retinaface_box[0] = np.clip(retinaface_box[0] - face_width * (crop_ratio - 1) / 2, 0, w - 1)
            retinaface_box[1] = np.clip(retinaface_box[1] - face_height * (crop_ratio - 1) / 2, 0, h - 1)
            retinaface_box[2] = np.clip(retinaface_box[2] + face_width * (crop_ratio - 1) / 2, 0, w - 1)
            retinaface_box[3] = np.clip(retinaface_box[3] + face_height * (crop_ratio - 1) / 2, 0, h - 1)
            
            # 将框转换为整数类型
            retinaface_box = np.array(retinaface_box, np.int32)
            
            # 将扩展后的框加入列表
            retinaface_boxs.append(retinaface_box)
            
            # 检测关键点
            retinaface_keypoint = np.reshape(retinaface_result['keypoints'][index], [5, 2])
            retinaface_keypoint = np.array(retinaface_keypoint, np.float32)
            retinaface_keypoints.append(retinaface_keypoint)
            
            # 分割部分
            retinaface_crop = image.crop(retinaface_box)
            retinaface_mask = np.zeros_like(np.array(image, np.uint8))
            
            # 如果mask_type为"skin"，则进行皮肤分割
            if mask_type == "skin":
                retinaface_sub_mask = face_seg(retinaface_crop)
                retinaface_mask[retinaface_box[1]:retinaface_box[3], retinaface_box[0]:retinaface_box[2]] = np.expand_dims(retinaface_sub_mask, -1)
            else:
                # 否则填充白色（255）作为轮廓分割
                retinaface_mask[retinaface_box[1]:retinaface_box[3], retinaface_box[0]:retinaface_box[2]] = 255
            
            # 将分割结果加入列表
            retinaface_masks.append(retinaface_mask)
            retinaface_mask_pil = Image.fromarray(np.uint8(retinaface_mask))
            retinaface_mask_pils.append(retinaface_mask_pil)
        
        # 按照框的左边界排序
        retinaface_boxs = np.array(retinaface_boxs)
        argindex = np.argsort(retinaface_boxs[:, 0])
        retinaface_boxs = [retinaface_boxs[index] for index in argindex]
        retinaface_keypoints = [retinaface_keypoints[index] for index in argindex]
        retinaface_mask_pils = [retinaface_mask_pils[index] for index in argindex]
        retinaface_mask_nps = [retinaface_masks[index] for index in argindex]
        
        return retinaface_boxs, retinaface_keypoints, retinaface_mask_pils, retinaface_mask_nps
    
    else:
        # 如果没有检测到人脸
        retinaface_box = np.array([])
        retinaface_keypoints = np.array([])
        retinaface_mask = np.zeros_like(np.array(image, np.uint8))
        retinaface_mask_pil = Image.fromarray(np.uint8(retinaface_mask))
        
        return retinaface_box, retinaface_keypoints, retinaface_mask_pil, retinaface_mask

def crop_and_paste(source_image, source_image_mask, target_image, source_five_point, target_five_point, source_box):
    """
    应用脸部替换，通过裁剪和粘贴将一个脸部粘贴到另一个图像上。

    参数:
        source_image (PIL.Image): 包含要粘贴的脸部的源图像。
        source_image_mask (PIL.Image): 代表源图像中脸部的遮罩。
        target_image (PIL.Image): 要粘贴脸部的目标图像。
        source_five_point (numpy.ndarray): 源图像中脸部的五个关键点。
        target_five_point (numpy.ndarray): 目标图像中对应脸部的五个关键点。
        source_box (list): 源图像中脸部周围的边界框坐标。

    返回:
        PIL.Image: 粘贴脸部后的结果图像。

    说明:
        该函数接受一个源图像、其对应的遮罩、目标图像、关键点和源图像中脸部周围的边界框。然后，它对齐并将源图像中的脸部粘贴到目标图像中相应的位置，考虑了关键点和边界框的影响。
    """
    # 调整源图像的关键点以适应裁剪区域
    source_five_point = np.reshape(source_five_point, [5, 2]) - np.array(source_box[:2])
    target_five_point = np.reshape(target_five_point, [5, 2])

    # 从源图像中裁剪脸部区域
    crop_source_image = source_image.crop(np.int32(source_box))
    # 从源图像的遮罩中裁剪脸部区域
    crop_source_image_mask = source_image_mask.crop(np.int32(source_box))
    source_five_point, target_five_point = np.array(source_five_point), np.array(target_five_point)

    # 创建相似变换
    tform = transform.SimilarityTransform()
    # 估计转换矩阵 M
    tform.estimate(source_five_point, target_five_point)
    M = tform.params[0:2, :]

    # 使用仿射变换将裁剪后的源图像变形到目标图像的大小
    warped = cv2.warpAffine(np.array(crop_source_image), M, np.shape(target_image)[:2][::-1], borderValue=0.0)
    # 使用仿射变换将裁剪后的源图像遮罩变形到目标图像的大小
    warped_mask = cv2.warpAffine(np.array(crop_source_image_mask), M, np.shape(target_image)[:2][::-1], borderValue=0.0)

    # 创建遮罩，用于融合源图像和目标图像
    mask = np.float32(warped_mask == 0)
    # 融合处理后的脸部图像和原始目标图像
    output = mask * np.float32(target_image) + (1 - mask) * np.float32(warped)
    return output

def call_face_crop(retinaface_detection, image, crop_ratio=None, prefix="tmp"):
    '''
    使用 RetinaFace 进行人脸检测，并提取人脸框、关键点、以及脸部遮罩。

    参数:
        retinaface_detection (callable): RetinaFace 检测函数或对象，用于人脸检测。
        image (PIL.Image): 输入图像。
        crop_ratio (float): 面部裁剪和扩展的比例，默认为 1，表示不扩展。
        prefix (str): 文件前缀，用于临时文件名等，此处未实际使用。

    返回:
        tuple: 包含扩展后的脸部框、关键点、脸部遮罩的 PIL 图像和 NumPy 数组形式。
               - retinaface_box (list): 扩展后的脸部框。
               - retinaface_keypoints (list): 关键点。
               - retinaface_mask_pil (list): 分割结果的 PIL 图像对象。
               - retinaface_mask_nps (list): 分割结果的 NumPy 数组形式。
    '''
    # 默认的裁剪比例
    crop_ratio = crop_ratio if crop_ratio is not None else 1

    # 使用 RetinaFace 进行人脸检测
    retinaface_result = retinaface_detection(image)

    # 提取脸部框、关键点和脸部遮罩
    # 注意这里的 face_seg 参数为 None，表示不使用面部分割
    # mask_type 设置为 "crop"，表示进行脸部框的裁剪而非分割
    retinaface_box, retinaface_keypoints, retinaface_mask_pil, retinaface_mask_nps = safe_get_box_mask_keypoints(image, retinaface_result, None, "crop", crop_ratio)

    return retinaface_box, retinaface_keypoints, retinaface_mask_pil, retinaface_mask_nps

def color_transfer(sc, dc):
    """
    将源图像的颜色分布转移到参考图像的颜色分布上。

    参数:
        sc (numpy.ndarray): 待转移颜色分布的输入图像。
        dc (numpy.ndarray): 参考图像。

    返回:
        numpy.ndarray: 转移后的颜色分布在输入图像 `sc` 上的效果。
    """

    def get_mean_and_std(img):
        # 计算图像的均值和标准差
        x_mean, x_std = cv2.meanStdDev(img)
        # 将均值和标准差拉平并保留两位小数
        x_mean = np.hstack(np.around(x_mean, 2))
        x_std = np.hstack(np.around(x_std, 2))
        return x_mean, x_std

    # 将输入图像转换为 LAB 颜色空间
    sc = cv2.cvtColor(sc, cv2.COLOR_BGR2LAB)
    # 计算输入图像的均值和标准差
    s_mean, s_std = get_mean_and_std(sc)
    
    # 将参考图像转换为 LAB 颜色空间
    dc = cv2.cvtColor(dc, cv2.COLOR_BGR2LAB)
    # 计算参考图像的均值和标准差
    t_mean, t_std = get_mean_and_std(dc)
    
    # 计算颜色转移后的图像
    img_n = ((sc - s_mean) * (t_std / s_std)) + t_mean
    
    # 确保像素值在 [0, 255] 之间
    np.putmask(img_n, img_n > 255, 255)
    np.putmask(img_n, img_n < 0, 0)
    
    # 将图像转换回 BGR 颜色空间
    dst = cv2.cvtColor(cv2.convertScaleAbs(img_n), cv2.COLOR_LAB2BGR)
    
    return dst

def conv3x3(in_planes, out_planes, stride=1):
    """
    创建一个带有填充的 3x3 卷积层。

    参数:
        in_planes (int): 输入通道数。
        out_planes (int): 输出通道数。
        stride (int): 步长，默认为1。

    返回:
        nn.Conv2d: 3x3 卷积层实例。
    """
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)

class BasicBlock(nn.Module):
    """
    ResNet 中的基本残差块。
    
    参数:
        in_chan (int): 输入通道数。
        out_chan (int): 输出通道数。
        stride (int): 步长，默认为1。
    """
    
    def __init__(self, in_chan, out_chan, stride=1):
        super(BasicBlock, self).__init__()
        
        # 定义第一个卷积层
        self.conv1 = conv3x3(in_chan, out_chan, stride)
        # 定义第一个批量归一化层
        self.bn1 = nn.BatchNorm2d(out_chan)
        
        # 定义第二个卷积层
        self.conv2 = conv3x3(out_chan, out_chan)
        # 定义第二个批量归一化层
        self.bn2 = nn.BatchNorm2d(out_chan)
        
        # 定义 ReLU 激活函数
        self.relu = nn.ReLU(inplace=True)
        
        # 如果输入和输出通道数不一致或者步长不是1，则需要下采样
        if in_chan != out_chan or stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_chan, out_chan,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_chan),
            )
        else:
            self.downsample = None

    def forward(self, x):
        """
        前向传播函数。

        参数:
            x (torch.Tensor): 输入张量。

        返回:
            torch.Tensor: 输出张量。
        """
        # 主分支
        residual = self.conv1(x)
        residual = F.relu(self.bn1(residual))
        residual = self.conv2(residual)
        residual = self.bn2(residual)

        # 快捷连接分支
        shortcut = x
        if self.downsample is not None:
            shortcut = self.downsample(x)

        # 残差相加
        out = shortcut + residual
        out = self.relu(out)
        return out

def create_layer_basic(in_chan, out_chan, bnum, stride=1):
    """
    创建一个由多个基本残差块组成的层。

    参数:
        in_chan (int): 输入通道数。
        out_chan (int): 输出通道数。
        bnum (int): 层中包含的基本块数量。
        stride (int): 第一个基本块的步长，默认为1。

    返回:
        nn.Sequential: 包含多个基本残差块的层。
    """
    layers = [BasicBlock(in_chan, out_chan, stride=stride)]
    for i in range(bnum - 1):
        layers.append(BasicBlock(out_chan, out_chan, stride=1))
    return nn.Sequential(*layers)

class Resnet18(nn.Module):
    """
    实现 ResNet-18 模型结构。
    """
    
    def __init__(self):
        super(Resnet18, self).__init__()
        
        # 第一层卷积
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        # 第一个批量归一化层
        self.bn1 = nn.BatchNorm2d(64)
        # 最大池化层
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # 创建 ResNet 的四个层，每个层由多个基本残差块组成
        self.layer1 = create_layer_basic(64, 64, bnum=2, stride=1)
        self.layer2 = create_layer_basic(64, 128, bnum=2, stride=2)
        self.layer3 = create_layer_basic(128, 256, bnum=2, stride=2)
        self.layer4 = create_layer_basic(256, 512, bnum=2, stride=2)

    def forward(self, x):
        """
        前向传播函数。

        参数:
            x (torch.Tensor): 输入张量。

        返回:
            tuple: 包含三个特征图的元组，分别对应 1/8, 1/16, 1/32 的下采样率。
        """
        # 初始卷积层
        x = self.conv1(x)
        # 通过批量归一化层后激活
        x = F.relu(self.bn1(x))
        # 最大池化
        x = self.maxpool(x)

        # 通过 ResNet 的四个层
        x = self.layer1(x)
        feat8 = self.layer2(x)  # 1/8 下采样率的特征图
        feat16 = self.layer3(feat8)  # 1/16 下采样率的特征图
        feat32 = self.layer4(feat16)  # 1/32 下采样率的特征图
        return feat8, feat16, feat32

    def get_params(self):
        """
        获取模型参数，区分权重参数和非权重参数（如偏置和批量归一化参数）。

        返回:
            tuple: 包含两个列表，第一个列表是权重参数，第二个列表是非权重参数。
        """
        wd_params, nowd_params = [], []
        for name, module in self.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                wd_params.append(module.weight)
                if not module.bias is None:
                    nowd_params.append(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nowd_params += list(module.parameters())
        return wd_params, nowd_params

class ConvBNReLU(nn.Module):
    """
    定义了一个带有批量归一化和ReLU激活函数的卷积模块。

    参数:
        in_chan (int): 输入通道数。
        out_chan (int): 输出通道数。
        ks (int): 卷积核大小，默认为3。
        stride (int): 步长，默认为1。
        padding (int): 填充大小，默认为1。
    """
    
    def __init__(self, in_chan, out_chan, ks=3, stride=1, padding=1, *args, **kwargs):
        super(ConvBNReLU, self).__init__()
        
        # 创建卷积层
        self.conv = nn.Conv2d(in_chan,
                              out_chan,
                              kernel_size=ks,
                              stride=stride,
                              padding=padding,
                              bias=False)
        # 创建批量归一化层
        self.bn = nn.BatchNorm2d(out_chan)
        # 初始化权重
        self.init_weight()

    def forward(self, x):
        """
        前向传播函数。

        参数:
            x (torch.Tensor): 输入张量。

        返回:
            torch.Tensor: 经过卷积、批量归一化和ReLU激活后的输出张量。
        """
        # 先执行卷积操作
        x = self.conv(x)
        # 执行批量归一化操作
        x = F.relu(self.bn(x))
        return x

    def init_weight(self):
        """
        初始化网络中的权重。
        """
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                # 使用Kaiming初始化方法初始化卷积层权重
                nn.init.kaiming_normal_(ly.weight, a=1)
                # 如果卷积层有偏置项，则将其初始化为0
                if not ly.bias is None:
                    nn.init.constant_(ly.bias, 0)

class BiSeNetOutput(nn.Module):
    """
    定义了 BiSeNet 模型的输出模块，用于分类任务。

    参数:
        in_chan (int): 输入通道数。
        mid_chan (int): 中间层的通道数。
        n_classes (int): 输出类别数。
    """
    
    def __init__(self, in_chan, mid_chan, n_classes, *args, **kwargs):
        super(BiSeNetOutput, self).__init__()
        
        # 创建一个带有批量归一化和 ReLU 激活的卷积层
        self.conv = ConvBNReLU(in_chan, mid_chan, ks=3, stride=1, padding=1)
        # 创建一个 1x1 卷积层用于减少通道数至类别数
        self.conv_out = nn.Conv2d(mid_chan, n_classes, kernel_size=1, bias=False)
        # 初始化权重
        self.init_weight()

    def forward(self, x):
        """
        前向传播函数。

        参数:
            x (torch.Tensor): 输入张量。

        返回:
            torch.Tensor: 经过中间卷积层和输出卷积层后的张量。
        """
        # 先通过中间卷积层
        x = self.conv(x)
        # 再通过输出卷积层
        x = self.conv_out(x)
        return x

    def init_weight(self):
        """
        初始化网络中的权重。
        """
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                # 使用Kaiming初始化方法初始化卷积层权重
                nn.init.kaiming_normal_(ly.weight, a=1)
                # 如果卷积层有偏置项，则将其初始化为0
                if not ly.bias is None:
                    nn.init.constant_(ly.bias, 0)

    def get_params(self):
        """
        获取模型参数，区分权重参数和非权重参数（如偏置和批量归一化参数）。

        返回:
            tuple: 包含两个列表，第一个列表是权重参数，第二个列表是非权重参数。
        """
        wd_params, nowd_params = [], []
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d):
                wd_params.append(module.weight)
                if not module.bias is None:
                    nowd_params.append(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nowd_params += list(module.parameters())
        return wd_params, nowd_params

class AttentionRefinementModule(nn.Module):
    """
    定义了注意力细化模块（Attention Refinement Module，ARM），用于增强特征图中的有用信息。

    参数:
        in_chan (int): 输入通道数。
        out_chan (int): 输出通道数。
    """
    
    def __init__(self, in_chan, out_chan, *args, **kwargs):
        super(AttentionRefinementModule, self).__init__()
        
        # 创建一个带有批量归一化和 ReLU 激活的卷积层
        self.conv = ConvBNReLU(in_chan, out_chan, ks=3, stride=1, padding=1)
        # 创建一个 1x1 卷积层用于生成注意力图
        self.conv_atten = nn.Conv2d(out_chan, out_chan, kernel_size=1, bias=False)
        # 创建一个批量归一化层用于注意力图
        self.bn_atten = nn.BatchNorm2d(out_chan)
        # 创建一个 Sigmoid 激活函数用于生成最终的注意力图
        self.sigmoid_atten = nn.Sigmoid()
        # 初始化权重
        self.init_weight()

    def forward(self, x):
        """
        前向传播函数。

        参数:
            x (torch.Tensor): 输入张量。

        返回:
            torch.Tensor: 经过注意力细化后的特征图。
        """
        # 通过带有批量归一化和 ReLU 激活的卷积层
        feat = self.conv(x)
        # 计算全局平均池化得到的空间注意力图
        atten = F.avg_pool2d(feat, feat.size()[2:])
        # 通过 1x1 卷积层细化注意力图
        atten = self.conv_atten(atten)
        # 通过批量归一化层进一步处理注意力图
        atten = self.bn_atten(atten)
        # 通过 Sigmoid 函数生成最终的注意力图
        atten = self.sigmoid_atten(atten)
        # 将生成的注意力图与原特征图相乘，突出有用信息
        out = torch.mul(feat, atten)
        return out

    def init_weight(self):
        """
        初始化网络中的权重。
        """
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                # 使用 Kaiming 初始化方法初始化卷积层权重
                nn.init.kaiming_normal_(ly.weight, a=1)
                # 如果卷积层有偏置项，则将其初始化为 0
                if not ly.bias is None:
                    nn.init.constant_(ly.bias, 0)

class ContextPath(nn.Module):
    """
    定义了一个用于提取多尺度上下文信息的路径模块。

    参数:
        无参数，所有参数在内部类中定义。

    返回:
        tuple: 包含三个不同分辨率的特征图。
    """
    
    def __init__(self, *args, **kwargs):
        super(ContextPath, self).__init__()
        
        # 使用 ResNet-18 作为基础特征提取器
        self.resnet = Resnet18()
        
        # 定义两个注意力细化模块，用于细化不同分辨率的特征图
        self.arm16 = AttentionRefinementModule(256, 128)
        self.arm32 = AttentionRefinementModule(512, 128)
        
        # 定义两个带有批量归一化和 ReLU 激活的卷积层，用于进一步处理细化后的特征图
        self.conv_head32 = ConvBNReLU(128, 128, ks=3, stride=1, padding=1)
        self.conv_head16 = ConvBNReLU(128, 128, ks=3, stride=1, padding=1)
        
        # 定义一个 1x1 卷积层用于全局平均池化的特征图
        self.conv_avg = ConvBNReLU(512, 128, ks=1, stride=1, padding=0)
        
        # 初始化权重
        self.init_weight()

    def forward(self, x):
        """
        前向传播函数。

        参数:
            x (torch.Tensor): 输入张量。

        返回:
            tuple: 包含三个不同分辨率的特征图，分别为原始输入的 1/8, 1/8, 和 1/16 的分辨率。
        """
        # 获取输入张量的高度和宽度
        H0, W0 = x.size()[2:]
        
        # 通过 ResNet 提取多尺度特征图
        feat8, feat16, feat32 = self.resnet(x)
        
        # 获取各个特征图的高度和宽度
        H8, W8 = feat8.size()[2:]
        H16, W16 = feat16.size()[2:]
        H32, W32 = feat32.size()[2:]
        
        # 计算全局平均池化
        avg = F.avg_pool2d(feat32, feat32.size()[2:])
        # 通过 1x1 卷积层细化全局平均池化后的特征图
        avg = self.conv_avg(avg)
        # 上采样回到 1/32 的分辨率
        avg_up = F.interpolate(avg, (H32, W32), mode='nearest')
        
        # 应用注意力细化模块细化 1/32 特征图
        feat32_arm = self.arm32(feat32)
        # 将细化后的特征图与上采样的全局平均池化特征图相加
        feat32_sum = feat32_arm + avg_up
        # 上采样回到 1/16 的分辨率
        feat32_up = F.interpolate(feat32_sum, (H16, W16), mode='nearest')
        # 通过卷积层进一步处理
        feat32_up = self.conv_head32(feat32_up)
        
        # 应用注意力细化模块细化 1/16 特征图
        feat16_arm = self.arm16(feat16)
        # 将细化后的特征图与上采样的 1/32 特征图相加
        feat16_sum = feat16_arm + feat32_up
        # 上采样回到 1/8 的分辨率
        feat16_up = F.interpolate(feat16_sum, (H8, W8), mode='nearest')
        # 通过卷积层进一步处理
        feat16_up = self.conv_head16(feat16_up)
        
        # 返回三个不同分辨率的特征图
        return feat8, feat16_up, feat32_up  # x8, x8, x16

    def init_weight(self):
        """
        初始化网络中的权重。
        """
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                # 使用 Kaiming 初始化方法初始化卷积层权重
                nn.init.kaiming_normal_(ly.weight, a=1)
                # 如果卷积层有偏置项，则将其初始化为 0
                if not ly.bias is None:
                    nn.init.constant_(ly.bias, 0)

    def get_params(self):
        """
        获取模型参数，区分权重参数和非权重参数（如偏置和批量归一化参数）。

        返回:
            tuple: 包含两个列表，第一个列表是权重参数，第二个列表是非权重参数。
        """
        wd_params, nowd_params = [], []
        for name, module in self.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                wd_params.append(module.weight)
                if not module.bias is None:
                    nowd_params.append(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nowd_params += list(module.parameters())
        return wd_params, nowd_params

### This is not used, since I replace this with the resnet feature with the same size
class SpatialPath(nn.Module):
    def __init__(self, *args, **kwargs):
        super(SpatialPath, self).__init__()
        self.conv1 = ConvBNReLU(3, 64, ks=7, stride=2, padding=3)
        self.conv2 = ConvBNReLU(64, 64, ks=3, stride=2, padding=1)
        self.conv3 = ConvBNReLU(64, 64, ks=3, stride=2, padding=1)
        self.conv_out = ConvBNReLU(64, 128, ks=1, stride=1, padding=0)
        self.init_weight()

    def forward(self, x):
        feat = self.conv1(x)
        feat = self.conv2(feat)
        feat = self.conv3(feat)
        feat = self.conv_out(feat)
        return feat

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)

    def get_params(self):
        wd_params, nowd_params = [], []
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d):
                wd_params.append(module.weight)
                if not module.bias is None:
                    nowd_params.append(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nowd_params += list(module.parameters())
        return wd_params, nowd_params

class FeatureFusionModule(nn.Module):
    def __init__(self, in_chan, out_chan, *args, **kwargs):
        super(FeatureFusionModule, self).__init__()
        self.convblk = ConvBNReLU(in_chan, out_chan, ks=1, stride=1, padding=0)
        self.conv1 = nn.Conv2d(out_chan,
                               out_chan // 4,
                               kernel_size=1,
                               stride=1,
                               padding=0,
                               bias=False)
        self.conv2 = nn.Conv2d(out_chan // 4,
                               out_chan,
                               kernel_size=1,
                               stride=1,
                               padding=0,
                               bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        self.init_weight()

    def forward(self, fsp, fcp):
        fcat = torch.cat([fsp, fcp], dim=1)
        feat = self.convblk(fcat)
        atten = F.avg_pool2d(feat, feat.size()[2:])
        atten = self.conv1(atten)
        atten = self.relu(atten)
        atten = self.conv2(atten)
        atten = self.sigmoid(atten)
        feat_atten = torch.mul(feat, atten)
        feat_out = feat_atten + feat
        return feat_out

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)

    def get_params(self):
        wd_params, nowd_params = [], []
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d):
                wd_params.append(module.weight)
                if not module.bias is None:
                    nowd_params.append(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nowd_params += list(module.parameters())
        return wd_params, nowd_params

class BiSeNet(nn.Module):
    def __init__(self, n_classes, *args, **kwargs):
        super(BiSeNet, self).__init__()
        self.cp = ContextPath()
        ## here self.sp is deleted
        self.ffm = FeatureFusionModule(256, 256)
        self.conv_out = BiSeNetOutput(256, 256, n_classes)
        self.conv_out16 = BiSeNetOutput(128, 64, n_classes)
        self.conv_out32 = BiSeNetOutput(128, 64, n_classes)
        self.init_weight()

    def forward(self, x):
        H, W = x.size()[2:]
        feat_res8, feat_cp8, feat_cp16 = self.cp(x)  # here return res3b1 feature
        feat_sp = feat_res8  # use res3b1 feature to replace spatial path feature
        feat_fuse = self.ffm(feat_sp, feat_cp8)

        feat_out = self.conv_out(feat_fuse)
        feat_out16 = self.conv_out16(feat_cp8)
        feat_out32 = self.conv_out32(feat_cp16)

        feat_out = F.interpolate(feat_out, (H, W), mode='bilinear', align_corners=True)
        feat_out16 = F.interpolate(feat_out16, (H, W), mode='bilinear', align_corners=True)
        feat_out32 = F.interpolate(feat_out32, (H, W), mode='bilinear', align_corners=True)
        return feat_out, feat_out16, feat_out32

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)

    def get_params(self):
        wd_params, nowd_params, lr_mul_wd_params, lr_mul_nowd_params = [], [], [], []
        for name, child in self.named_children():
            child_wd_params, child_nowd_params = child.get_params()
            if isinstance(child, FeatureFusionModule) or isinstance(child, BiSeNetOutput):
                lr_mul_wd_params += child_wd_params
                lr_mul_nowd_params += child_nowd_params
            else:
                wd_params += child_wd_params
                nowd_params += child_nowd_params
        return wd_params, nowd_params, lr_mul_wd_params, lr_mul_nowd_params

class Face_Skin(object):
    '''
    Inputs:
        image   input image.
    Outputs:
        mask    output mask.
    '''

    def __init__(self, model_path) -> None:
        n_classes = 19
        self.model = BiSeNet(n_classes=n_classes)
        self.model.load_state_dict(torch.load(model_path, map_location='cpu'))
        self.model.eval()

        self.cuda = torch.cuda.is_available()
        if self.cuda:
            self.model.cuda()

        # transform for input image
        self.trans = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    # index => label
    # 1:'skin', 2:'left_brow', 3:'right_brow', 4:'left_eye', 5:'right_eye', 6:'eye_g', 7:'left_ear', 8:'right_ear',
    # 9:'ear_r', 10:'nose', 11:'mouth', 12:'upper_lip', 13:'low_lip', 14:'neck', 15:'neck_l', 16:'cloth',
    # 17:'hair', 18:'hat'
    def __call__(self, image, retinaface_detection, needs_index=[[12, 13]]):
        # needs_index 12, 13 means seg the lip
        with torch.no_grad():
            total_mask = np.zeros_like(np.uint8(image))

            # detect image
            retinaface_boxes, _, _, _ = call_face_crop(retinaface_detection, image, 1.5, prefix="tmp")
            retinaface_box = retinaface_boxes[0]

            # sub_face for seg skin
            sub_image = image.crop(retinaface_box)

            image_h, image_w, c = np.shape(np.uint8(sub_image))
            PIL_img = Image.fromarray(np.uint8(sub_image))
            PIL_img = PIL_img.resize((512, 512), Image.BILINEAR)

            torch_img = self.trans(PIL_img)
            torch_img = torch.unsqueeze(torch_img, 0)
            if self.cuda:
                torch_img = torch_img.cuda()
            out = self.model(torch_img)[0]
            model_mask = out.squeeze(0).cpu().numpy().argmax(0)

            masks = []
            for _needs_index in needs_index:
                total_mask = np.zeros_like(np.uint8(image))
                sub_mask = np.zeros_like(model_mask)
                for index in _needs_index:
                    sub_mask += np.uint8(model_mask == index)

                sub_mask = np.clip(sub_mask, 0, 1) * 255
                sub_mask = np.tile(np.expand_dims(cv2.resize(np.uint8(sub_mask), (image_w, image_h)), -1), [1, 1, 3])
                total_mask[retinaface_box[1]:retinaface_box[3], retinaface_box[0]:retinaface_box[2], :] = sub_mask
                masks.append(Image.fromarray(np.uint8(total_mask)))

            return masks