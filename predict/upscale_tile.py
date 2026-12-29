# PU-3 施工票头（审计关口 CONDITIONAL §7 六条必改点，逐条落实）：
# 1. 验收分层：结构/mock 级必交付（fake session），runtime 对拍
#    max abs diff == 0 显式 BLOCKED（见 tests/test_predictor_base_l2_upscale.py）。
# 2. get() 兼容方案钉死：实例 get(frame) -> self._predict(frame) 返裸图，
#    节点路径（image_nodes.py:1547）不走基类 get()（基类返回列表会击穿
#    RETURN_TYPES=("IMAGE",)）；_process_predict 保留为薄别名委托 _predict；
#    最小 predict_config 按审计 §3.2 形制补齐。
# 3. 口径保真红线：MODEL_INFO 逐字保留（全 scale=4 含 x8/x2、is_fp16 仅
#    4xNomos8kSCHAT-L）；numpy 整数输入失败为迁移前既存缺陷（ops_type.py:204），
#    本票不修，测试锁定 torch BHWC float32 节点路径。
# 4. 行号订正：消费点为 image_nodes.py:1547（非票面漂移的 :1993）。
# 5. 禁区零触碰：predictor.py / image_nodes.py / model_nodes.py /
#    __init__.py / utils/** / 其余 predict 文件；不新增 registry 条目。
# 6. _load 委托与 super().__init__() 顺序照 bg_remove.py:100-119 先例：
#    先 super().__init__()，再 self.session = self._load(...)，
#    _load 委托既有 classmethod load()，未知模型 KeyError 口径不变。
import os

import torch
import numpy as np
import onnxruntime

from ..utils.common_utils import FormatImage, OpsResize, to_np
from ..utils.logger import logger
from .predictor import PredictorBase

MODEL_INFO = {
    "real_esrgan_x4":{
        "size":(256, 16, 8),
        "scale":4,
    },
    "real_esrgan_x4_fp16":{
        'size': (256, 16, 8),
        'scale': 4,
    },
    "real_esrgan_x8":{
        "size":(256, 16, 8),
        "scale":4,
    },
    "real_esrgan_x8_fp16":{
        'size': (256, 16, 8),
        'scale': 4,
    },
    "real_esrgan_x2":{
        "size":(256, 16, 8),
        "scale":4,
    },
    "real_esrgan_x2_fp16":{
        'size': (256, 16, 8),
        'scale': 4,
    },
    "real_hatgan_x4":{
        'size': (256, 16, 8),
        'scale': 4,
    },
    "4xNomos8kSCHAT-L":{
        "size":(256, 16, 8),
        "scale":4,
        "is_fp16":True,
    },
    "lsdir_x4":{
        'size': (128, 8, 4),
        'scale': 4,
    },
    "nomos8k_sc_x4":{
        'size': (128, 8, 4),
        'scale': 4,
    },
    "clear_reality_x4":{
        'size': (128, 8, 4),
        'scale': 4,
    },
    "span_kendata_x4":{
        'size': (128, 8, 4),
        'scale': 4,
    },
    "ultra_sharp_x4":{
        'size': (128, 8, 4),
        'scale': 4,
    }
}

import numpy as np

def slice_tile(image, shape):
    n, c, h, w = image.shape
    tile_height, tile_width = shape
    tiles = []
    indices = []
    
    for i in range(0, h, tile_height):
        for j in range(0, w, tile_width):
            tile = image[:, :, i:i+tile_height, j:j+tile_width]
            tiles.append(tile)
            indices.append((i // tile_height, j // tile_width))
    logger.debug(f"slice_tile tiles[0].shape: {tiles[0].shape}, indices: {indices}")
    return tiles, indices

def stitch_tile(tiles, indices):
    # 获取第一个切片的形状以确定通道数和批次大小
    n, c, _, _ = tiles[0].shape
    
    # 计算放大后的图像的最终形状
    num_rows = max(index[0] for index in indices) + 1
    num_cols = max(index[1] for index in indices) + 1
    
    # 计算每个切片的宽高
    tile_height = tiles[0].shape[2]
    tile_width = tiles[0].shape[3]
    
    # 计算拼接后的图像的形状生成空图像    
    stitched_image = np.zeros((n, c, num_rows * tile_height, num_cols * tile_width), dtype=tiles[0].dtype)
    
    for tile, (i, j) in zip(tiles, indices):
        stitched_image[:, :, i*tile_height:(i+1)*tile_height, j*tile_width:(j+1)*tile_width] = tile
    
    return stitched_image

# 等效预 Facefusion 换脸中的 FrameEnhancer
class UpscaleByOnnx(PredictorBase):
    # PU-3：超分型走 direct 直通——跳过 _format_source 与多尺度扫描，
    # 原始 source 位置参数直进 _predict，自有 pad 到 tile 整倍数→分块→
    # 拼接→裁回→还原 orig 类型/dtype 的保真逻辑保持唯一入口。
    predict_mode = "direct"
    predict_config = {
        "source": {
            "type": "image",
            "format": "bhwc",  # 节点 IMAGE 契约（direct 模式不经 _format_source，
            # _predict 内按 orig_* 自行记录与还原）
            "dtype": None,
        },
        "default_parameters": {},
        "result_type": None,
        "result_attributes": None,  # 整图输出非结构型，不建访问器
        "result_keys": None,
    }
    PARAM_MAP = {}
    RESULT_MAP = {}  # 整图直通，不补映射

    def __init__(self, model_path,provider, device):
        super().__init__()
        self.model_name = os.path.basename(model_path)
        self.model_name = os.path.splitext(self.model_name)[0]
        logger.debug(f"model_name: {self.model_name}")
        self.session = self._load(model_path,provider, device)
        # 模型必要参数
        model_info = MODEL_INFO[self.model_name]
        self.shape = (model_info["size"][0], model_info["size"][0])
        self.scale = model_info["scale"]
        self.is_fp16 = model_info.get("is_fp16", False)

    def _load(self, model_path, provider='CUDAExecutionProvider', device=0):
        """PU-3：基类加载钩子，委托既有 classmethod load() 构建 ORT 会话。

        报错口径不变：InferenceSession 的原始异常直通，不新增包装。
        """
        return type(self).load(model_path, provider, device)

    def _predict(self, image):
        # 预处理图像
        # 检查输入图像的格式和类型
        orig_class, orig_dtype = FormatImage.check_data(image)
        orig_shape_type, (orig_height, orig_width) = FormatImage.check_shape(image)
        logger.debug(f"UpscaleByOnnx self.shape: {self.shape}, self.scale: {self.scale}, self.is_fp16: {self.is_fp16}")
        logger.debug(f"UpscaleByOnnx._predict orig_class: {orig_class}, orig_dtype: {orig_dtype},orig_height: {orig_height}, orig_width: {orig_width}")

        if self.is_fp16:
            pre_dtype = np.float16
            image = FormatImage.to_torch(image, "bchw", dtype=torch.float16)
        else:
            pre_dtype = np.float32
            image = FormatImage.to_torch(image, "bchw", dtype=torch.float32)

        pre_w = ((orig_width + self.shape[1] - 1) // self.shape[1]) * self.shape[1]  # 向上取整宽度到模型 size
        pre_h = ((orig_height + self.shape[0] - 1) // self.shape[0]) * self.shape[0]  # 向上取整宽度到模型 size
        pre_image = OpsResize.align_topleft(image, pre_w, pre_h)  # 填充图像到模型 size 的整倍数
        pre_image = to_np(pre_image, pre_dtype)  # 转换为 numpy 数组，注意这个方法并不关注数据值的有效范围

        tiles, indices = slice_tile(pre_image, self.shape)  # 按模型 size 切片并创建行列索引

        # 执行预测
        results = []
        for i in range(len(tiles)):
            result = self.get_result(tiles[i])
            results.extend(result)

        # 后处理图像（恢复形状）
        stitch_image = stitch_tile(results, indices)
        upscaled_width, upscaled_height = orig_width * self.scale, orig_height * self.scale
        logger.debug(f"stitch_image shape: {stitch_image.shape}, upscaled_width: {upscaled_width}, upscaled_height: {upscaled_height}")
        stitch_image = OpsResize.align_topleft(stitch_image, upscaled_width, upscaled_height)  # 截取原图大小的模型放大倍数

        if orig_class == torch.Tensor:
            upscaled_image = FormatImage.to_torch(stitch_image, orig_shape_type, orig_dtype)
        elif orig_class == np.ndarray:
            upscaled_image = FormatImage.to_np(stitch_image, orig_shape_type, orig_dtype)
        else:
            logger.debug("Warning: Unsupported data type. Returning Numpy array.")
            upscaled_image = FormatImage.to_np(stitch_image, orig_shape_type, orig_dtype)

        return upscaled_image

    def _process_predict(self, image):
        """PU-3 薄别名：本体已搬入 _predict，无外部消费方，保留以防回退引用。"""
        return self._predict(image)

    def get(self, frame):
        """同名兼容入口（image_nodes.py:1547 节点调用），返回裸图。

        禁止改走基类 get()：基类全链路返回列表，会击穿节点
        RETURN_TYPES=("IMAGE",) 契约（审计 §3.1 / R1）。
        """
        return self._predict(frame)

    def get_result(self, frame):
        upscaled_frame = self.session.run(None, {'input': frame})
        return upscaled_frame

    @classmethod
    def load(cls, model_path, provider='CUDAExecutionProvider', device=0):
        if provider == "CUDAExecutionProvider":
            provider_options =[{'device_id': device}]
        else:
            provider_options = None

        session = onnxruntime.InferenceSession(
            model_path,
            providers=[provider], 
            provider_options=provider_options
        )
        return session