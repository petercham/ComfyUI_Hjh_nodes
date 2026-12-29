import os
import sys
from pathlib import Path

from .utils.logger import logger


# 核心域：无条件星号导入，ImportError 直接上抛，不得降级。
from .io_nodes import *
from .crop_nodes import *
from .image_nodes import *
from .util_nodes import *
from .logic_nodes import *
from .workflow_nodes import *

# 可选域：各自独立 try/except ImportError 降级跳过；星号导入与领域字典同处一个 try 块内，失败时该域字典赋 {}。
try:
    from .mask_nodes import *
    mask_nodes = {
        "CropBox": {"class": CropBox, "name": "HJH Crop Box"},
        "CropBoxList": {"class": CropBoxList, "name": "HJH Crop Box List"},
        "FindMaxBox": {"class": FindMaxBox, "name": "HJH Find Max Box"},
        "FindMaxFacePersonMask": {"class": FindMaxFacePersonMask, "name": "HJH Find Max Face Person Mask"},
        "FindMaxInterMask": {"class": FindMaxInterMask, "name": "HJH Find Max Intersection Mask"},
        "FindMaxIouMask": {"class": FindMaxIouMask, "name": "HJH Find Max IoU Mask"},
        "GaussianBlurMask": {"class": GaussianBlurMask, "name": "HJH Gaussian Blur Mask"},
        "GetBoxSymmetryPoint": {"class": GetBoxSymmetryPoint, "name": "HJH Get Box with Symmetry Point"},
        "GetMaskGravity": {"class": GetMaskGravity, "name": "HJH Get Mask Gravity"},
        "GetMaskInter": {"class": GetMaskInter, "name": "HJH Get Mask Intersection"},
        "GrowMaskAdv": {"class": GrowMaskAdv, "name": "HJH Grow Mask Advanced"},
        "MaskCenter": {"class": MaskCenter, "name": "HJH Mask Center"},
        "MaskToBox": {"class": MaskToBox, "name": "HJH Mask To Box"},
        "MergeFaceHairMask": {"class": MergeFaceHairMask, "name": "HJH Merge Face & Hair Mask"},
        "MergeMask": {"class": MergeMask, "name": "HJH Merge Mask Batch"},
        "MergeMasks": {"class": MergeMasks, "name": "HJH Merge 2Masks List"},
        "RetainMaxMask": {"class": RetainMaxMask, "name": "HJH Retain Max Mask"},
        "ResizeMask": {"class": ResizeMask, "name": "HJH Resize Mask"},
        "ScaleMaskNonzero": {"class": ScaleMaskNonzero, "name": "HJH Scale Mask Nonzero"},
    }
except ImportError as e:
    mask_nodes = {}
    logger.warning(
        "可选域导入失败，跳过注册: ComfyUI_Hjh_nodes.mask_nodes - "
        f"{type(e).__name__}: {e}"
    )

try:
    from .segment_nodes import *
    segment_nodes = {
        "FindMaxHead": {"class":FindMaxHead, "name": "HJH Find Max Head"},
        "SegmentByFaceParsing": {"class":SegmentByFaceParsing, "name": "HJH Segment by FaceParsing"},
        "SegmentByFastSAM":{"class":SegmentByFastSAM, "name": "HJH Segment By FastSAM"},
        "SegmentBySAM":{"class":SegmentBySAM, "name": "HJH Segment By SAM or SAM2"},
        "SegmentByYOLO":{"class":SegmentByYOLO, "name": "HJH Segment By YOLO"},
    }
except ImportError as e:
    segment_nodes = {}
    logger.warning(
        "可选域导入失败，跳过注册: ComfyUI_Hjh_nodes.segment_nodes - "
        f"{type(e).__name__}: {e}"
    )

try:
    from .model_nodes import *
    model_nodes = {
        "FaceDetectionAdvModel":{"class":FaceDetectionAdvModel, "name": "HJH Load Face Detection Advanced Model"},
        "FaceEnhanceModel":{"class":FaceEnhanceModel, "name": "HJH Load Face Enhance Model"},
        "FaceLandmarkModel":{"class":FaceLandmarkModel, "name": "HJH Load Face Landmark Model"},
        "FaceParsingModel": {"class":FaceParsingModel, "name": "HJH Load FaceParsing ViT Model"},
        "FaceRecognitionModel":{"class":FaceRecognitionModel, "name": "HJH Load Face Recognition Model"},
        "FastSAMModel": {"class":FastSAMModel, "name": "HJH Load FastSAM Model"},
        "GenderAgeModel": {"class":GenderAgeModel, "name": "HJH Load Gender&Age Model"},
        "InsightFaceModel": {"class": InsightFaceModel, "name": "HJH Load InsightFace Model"},
        "InswapperModel":{"class":InswapperModel, "name": "HJH Load Inswapper Model"},
        "RembgONNXModel": {"class":RembgONNXModel, "name": "HJH Load RembgONNX Model"},
        "SAMModel": {"class":SAMModel, "name": "HJH Load SAM or SAM2 Model"},
        "UnpackFaceModel":{"class":UnpackFaceModel, "name": "HJH Unpack Face Model"},
        "UpscaleOnnxModel":{"class":UpscaleOnnxModel, "name": "HJH Load Upscale Onnx Model"},
        "YOLOSegmentModel": {"class":YOLOSegmentModel, "name": "HJH Load YOLO Segment Model"},
    }
except ImportError as e:
    model_nodes = {}
    logger.warning(
        "可选域导入失败，跳过注册: ComfyUI_Hjh_nodes.model_nodes - "
        f"{type(e).__name__}: {e}"
    )

try:
    from .face_nodes import *
    face_nodes = {
        "AlignFaceLandmark": {"class":AlignFaceLandmark, "name": "HJH Align Face Landmark"},
        "AlignFeature": {"class":AlignFeature, "name": "HJH Align Face Feature"},
        "CropBestFaceList": {"class":CropBestFaceList, "name": "HJH Crop Best Face List"},
        "CropMaxFaceList": {"class":CropMaxFaceList, "name": "HJH Crop Max Face List"},
        "CropMaxFace": {"class":CropMaxFace, "name": "HJH Crop Max Face"},
        "FaceDetectorAdv": {"class":FaceDetectorAdv, "name": "HJH Face Detector Advanced"},
        "FaceEnhancer": {"class":FaceEnhancer, "name": "HJH Face Enhancer"},
        "FacePose": {"class":FacePose, "name": "HJH Face Pose"},
        "FaceSwapper": {"class":FaceSwapper, "name": "HJH Face Swapper"},
        "FaceSwapperV2": {"class":FaceSwapperV2, "name": "HJH Face Swapper V2"},
        "FaceSwap": {"class":FaceSwap, "name": "HJH Swap face"},
        "FindPersonMaskByMaxFace": {"class": FindPersonMaskByMaxFace, "name": "HJH Find Person Mask By Max Face"},
        "GenderAgeAnalysis": {"class":GenderAgeAnalysis, "name": "HJH Gender&Age Analysis"},
        "InsightFaceAnalysis": {"class":InsightFaceAnalysis, "name": "HJH InsightFace Analysis"},
        "MaxFaceAnalysis": {"class":MaxFaceAnalysis, "name": "HJH Max Face Analysis"},
        "PasteBackCroppedFace":{"class":PasteBackCroppedFace, "name": "HJH Paste Back Cropped Face"},
    }
except ImportError as e:
    face_nodes = {}
    logger.warning(
        "可选域导入失败，跳过注册: ComfyUI_Hjh_nodes.face_nodes - "
        f"{type(e).__name__}: {e}"
    )

# BiRefNet 可选域（BR-4）：predict.birefnet.nodes 自带 NODE_CLASS_MAPPINGS /
# NODE_DISPLAY_NAME_MAPPINGS 两张映射表，整体复用、禁止手抄键名以免漂移。
# 导入 nodes 模块即自动执行其顶部的 folder_paths "birefnet" 目录键注册
# （先于 deviceType 求值与 get_folder_paths 调用），此处不再重复注册。
# 缺 timm/einops/kornia/huggingface_hub 等推理链依赖时仅跳过本域六个节点，
# 核心域与其它可选域照常注册；try 置于辅助函数内，以保持 __init__ 顶层
# 「核心星号导入 / 可选域 try 块」结构不变（DEP-REG 结构守卫口径）。
def _load_birefnet_nodes():
    try:
        from .predict.birefnet.nodes import (
            NODE_CLASS_MAPPINGS as _BIREFNET_CLASS_MAPPINGS,
            NODE_DISPLAY_NAME_MAPPINGS as _BIREFNET_DISPLAY_MAPPINGS,
        )
    except Exception as e:
        logger.warning(
            "可选域导入失败，跳过注册: ComfyUI_Hjh_nodes.predict.birefnet.nodes - "
            f"{type(e).__name__}: {e}"
        )
        return {}
    return {
        key: {
            "class": cls,
            "name": _BIREFNET_DISPLAY_MAPPINGS.get(key, cls.__name__),
        }
        for key, cls in _BIREFNET_CLASS_MAPPINGS.items()
    }


birefnet_nodes = _load_birefnet_nodes()

# 核心域字典（与上方核心域星号导入一一对应）。
io_nodes = {
    "HjhLoadAudio": {"class": HjhLoadAudio, "name": "HJH Load Audio"},
    "HjhSaveAudio": {"class": HjhSaveAudio, "name": "HJH Save Audio"},
    "HjhLoadVideo": {"class": HjhLoadVideo, "name": "HJH Load Video"},
    "HjhSaveVideo": {"class": HjhSaveVideo, "name": "HJH Save Video"},
    "HjhLoadImage": {"class": HjhLoadImage, "name": "HJH Load Image"},
    "HjhSaveImage": {"class": HjhSaveImage, "name": "HJH Save Image"},
    "CopyImage": {"class": CopyImage, "name": "HJH Copy Image From Path"},
    "CopyAudio": {"class": CopyAudio, "name": "HJH Copy Audio From Path"},
    "CopyVideo": {"class": CopyVideo, "name": "HJH Copy Video From Path"},
}

crop_nodes = { # from KJNodes
    "BatchCropFromMask": {"class": BatchCropFromMask, "name": "HJH Batch Crop From Mask"},
    "BatchCropFromMaskAdvanced": {"class": BatchCropFromMaskAdvanced, "name": "HJH Batch Crop From Mask Advanced"},
    "FilterZeroMasksAndCorrespondingImages": {"class": FilterZeroMasksAndCorrespondingImages, "name": "HJH Filter Zero Masks And Corresponding Images"},
    "InsertImageBatchByIndexes": {"class": InsertImageBatchByIndexes, "name": "HJH Insert Image Batch By Indexes"},
    "BatchUncrop": {"class": BatchUncrop, "name": "HJH Batch Uncrop"},
    "BatchUncropAdvanced": {"class": BatchUncropAdvanced, "name": "HJH Batch Uncrop Advanced"},
    "SplitBboxes": {"class": SplitBboxes, "name": "HJH Split Bboxes"},
}

image_nodes = {
    "ApplyMask": {"class":ApplyMask, "name": "HJH Apply Mask to Image"},
    "ConstrainImage": {"class": ConstrainImage, "name": "HJH Constrain Image"},
    "CropKeepPerson": {"class":CropKeepPerson, "name": "HJH Crop Image Keep Person"},
    "CompositionOptimization": {"class":CompositionOptimization, "name": "HJH Composition Optimization (Single Subject)"},
    "DebugPlot": {"class":DebugPlot, "name": "HJH Debug Plot Node"},
    "DenoisePrintGrid": {"class": DenoisePrintGrid, "name": "HJH Denoise PrintGrid"},
    "DrawBox": {"class":DrawBox, "name": "HJH Draw Box to Image"},
    "DrawCoordinate": {"class":DrawCoordinate, "name": "HJH Draw Coordinate to Image"},
    "DrawLandmark": {"class":DrawLandmark, "name": "HJH Draw Landmark to Image"},
    "FilterEffects": {"class": FilterEffects, "name": "HJH Effects Filter"},
    "FilterCV2": {"class": FilterCV2, "name": "HJH OpenCV Filter"},
    "GetImageSize": {"class": GetImageSize, "name": "HJH Get Image Size"},
    "GetInContextResource": {"class": GetInContextResource, "name": "HJH Get InContext (IC) Resource"},
    "ImageAnomaly": {"class":ImageAnomaly, "name": "HJH Image Anomaly"},
    "ImageBatch2List": {"class":ImageBatch2List, "name": "HJH Image Batch to List"},
    "ImageCompositionOptimization": {"class":ImageCompositionOptimization, "name": "HJH Image Composition Optimization"},
    "ImageList2Batch": {"class":ImageList2Batch, "name": "HJH Image List to Batch"},
    "ImageStitch": {"class": ImageStitch, "name": "HJH Image Align"},
    "ImageToNp": {"class": ImageToNp, "name": "HJH Image To Numpy"},
    "MakeForeground": {"class": MakeForeground, "name": "HJH Make Foreground"},
    "PasteTobox": {"class": PasteTobox, "name": "HJH Paste Image To box"},
    "PSBlender": {"class": PSBlender, "name": "HJH PS Blender"},
    "RemoveBG": {"class": RemoveBG, "name": "HJH Remove Background"},
    "ResizeImage": {"class": ResizeImage, "name": "HJH Resize Image"},
    "ResizeImageAdvanced": {"class": ResizeImageAdvanced, "name": "HJH Resize Image Advanced"},
    "ResizeImageByLongest": {"class": ResizeImageByLongest, "name": "HJH Resize Image By Longest Side"},
    "ResizeImageListToBatch": {"class": ResizeImageListToBatch, "name": "HJH Resize Image List to Batch"},
    "ResizeToSquare": {"class": ResizeToSquare, "name": "HJH Resize Image To Square"},
    "RgbaToRgb": {"class": RgbaToRgb, "name": "HJH Rgba To Rgb Image"},
    "StaggerBackground": {"class": StaggerBackground, "name": "HJH Stagger Background"},
    "StaggerForeground": {"class": StaggerForeground, "name": "HJH Stagger Foreground"},
    "SimpleImageOverlay": {"class": SimpleImageOverlay, "name": "HJH Simple Image Overlay"},
    # 采样模型节点
    "UpscaleByOnnx":{"class":UpscaleByOnnx, "name": "HJH Frame Enhance"},
}

logic_nodes = {
    "CalBoxSize": {"class":CalBoxSize, "name": "HJH Calculate Box Size"},
    "CalRatioSize": {"class":CalRatioSize, "name": "HJH Calculate Ratio Size"},
    "CalTargetShaper": {"class":CalTargetShaper, "name": "HJH Calculate Target Shaper"},
    "FilterFourier": {"class":FilterFourier, "name": "HJH Filter Fourier"},
    "FinderNearestMultiple": {"class": FinderNearestMultiple, "name": "HJH Finder Nearest Multiple"},
    "SorterHVS": {"class": SorterHVS, "name": "HJH Sorter H/V/S Image"},
    "SorterRangeFLOAT": {"class":SorterRangeFLOAT, "name": "HJH Sorter Range FLOAT"},
    "SorterRangeINT": {"class":SorterRangeINT, "name": "HJH Sorter Range INT"},
    "ValsSum": {"class":ValsSum, "name": "HJH Vals Sum"},
}

util_nodes = {
    "AbsolutePathToPrefix": {"class":AbsolutePathToPrefix, "name": "HJH Absolute Path to Prefix"},
    "BatchDim2List": {"class":BatchDim2List, "name": "HJH Batch Dimension to List"},
    "CombineStrings": {"class":CombineStrings, "name": "HJH Combine Strings"},
    "FitStraightEdge": {"class":FitStraightEdge, "name": "HJH Fit Straight Edges"},
    "GetCenter": {"class":GetCenter, "name": "HJH Get Center"},
    "GetImageHash": {"class":GetImageHash, "name": "HJH Get Image Hash"},
    "GetLatentSize": {"class": GetLatentSize, "name": "HJH Get Latent Size"},
    "GetRelativeBox": {"class":GetRelativeBox, "name": "HJH Get Relative Box"},
    "GetRelativeCoord": {"class":GetRelativeCoord, "name": "HJH Get Relative Coord"},
    "GetRelativeKeypoint": {"class":GetRelativeKeypoint, "name": "HJH Get Relative Keypoint"},
    "InspectAnyObject": {"class":InspectAnyObject, "name": "HJH Inspect Any Object"},
    "List2BatchDim": {"class":List2BatchDim, "name": "HJH List to Batch Dimension"},
    "RandomImageByHash": {"class":RandomImageByHash, "name": "HJH Random Image By Hash"},
    "ShowText": {"class":ShowText, "name": "HJH Show Text"},
    "StringInput": {"class":StringInput, "name": "HJH String Input"},
    "StringConcat": {"class":StringConcat, "name": "HJH String Concat"},
    # "AnyToJson": {"class":AnyToJson, "name": "HJH Any To Json"},
}

workflow_nodes = {
    "BBox": {"class":BBox, "name": "HJH BBox From Image Or Inputs"},
    "Padding": {"class":Padding, "name": "HJH Padding"},
    "Color": {"class":Color, "name": "HJH Color4 Or Color3"},
    "RandomSeed": {"class":RandomSeed, "name": "HJH Random A Seed"},
    
    "TensorToPIL": {"class":TensorToPIL, "name": "HJH Tensor To PIL"},
    "PILToTensor": {"class":PILToTensor, "name": "HJH PIL To Tensor"},
    "LoadPIL": {"class":LoadPIL, "name": "HJH Load PIL Image"},
    
    "TextImage": {"class":TextImage, "name": "HJH WN Text To Image"},
    "BoxMask": {"class":BoxMask, "name": "HJH Box-Mask"},
    "MergeTwoPILs": {"class":MergeTwoPILs, "name": "HJH Merge Two PILs"},
    "FillPILWithMask": {"class":FillPILWithMask, "name": "HJH Fill A PIL With Mask"},
    "PastePILs": {"class":PastePILs, "name": "HJH Paste PILs"},
    "ReturnPost": {"class":ReturnPost, "name": "HJH Return Post"},
}

# region - 2、自动推断根模块名（最可靠方式）
def _get_root_module():
    # 获取当前文件的目录
    current_dir = Path(__file__).parent.absolute()
    
    # 获取项目根目录名（即包名）
    root_module_name = current_dir.name
    
    # 确保父目录在 sys.path 中，以便能正确导入
    parent_dir = current_dir.parent
    if str(parent_dir) not in sys.path:
        sys.path.insert(0, str(parent_dir))
    
    return root_module_name

# ROOT_DIR: Path = Path(os.path.dirname(os.path.abspath(__file__)))
ROOT_MODULE = _get_root_module()
# logger.remove(0)
from .utils.logger import LoggerManager
LOG_CONFIG = {
#levels = {
    "": "INFO",  # Default

    # "ComfyUI_Hjh_nodes.face_nodes": "DEBUG",
    "ComfyUI_Hjh_nodes.image_nodes": "DEBUG",
    # "ComfyUI_Hjh_nodes.mask_nodes": "DEBUG",
    # "ComfyUI_Hjh_nodes.segment_nodes": "DEBUG",
    # "ComfyUI_Hjh_nodes.util_nodes": "DEBUG",

    # "ComfyUI_Hjh_nodes.predict.face_analysis": "DEBUG",
    # "ComfyUI_Hjh_nodes.predict.face_predict": "DEBUG",
    # "ComfyUI_Hjh_nodes.predict.face_enhance": "DEBUG",
    # "ComfyUI_Hjh_nodes.predict.predictor": "DEBUG",

    "ComfyUI_Hjh_nodes.utils.common_utils": "DEBUG",
    "ComfyUI_Hjh_nodes.utils.path_hook": "DEBUG",
    "ComfyUI_Hjh_nodes.utils.image_saver": "DEBUG",
    # "ComfyUI_Hjh_nodes.utils.mask_utils": "DEBUG",

    "ComfyUI_Hjh_nodes.operations.box": "DEBUG",
    "ComfyUI_Hjh_nodes.operations.coord": "DEBUG",
    "ComfyUI_Hjh_nodes.operations.shape": "DEBUG",

    "ComfyUI_Hjh_nodes.backends.torch.base": "DEBUG",

    "ComfyUI_Hjh_nodes.vision_algorithm.composition": "DEBUG",
    "ComfyUI_Hjh_nodes.vision_algorithm.inference": "DEBUG",

}# 初始化全局日志系统
LoggerManager.initialize(ROOT_MODULE, LOG_CONFIG)
#logger.add(sys.stdout, filter=levels)
# 集中配置剖析追踪器
from .utils.profiler import ProfilerManager
PROF_CONFIG = {
    "utils.image_loader": True,      # 启用 
    #"utils.common_utils": True,      # 启用 opvision.api.type
    #"api.format": True,    # 启用 opvision.api.format
    #"api.math": True,       # 启用 opvision.api.math

    #"backends.numpy.math": True,  # 启用 opvision.backends.numpy.math
    #"backends.torch.math": True,
    # "vision": True,      # 启用整个 vision 子模块（前缀匹配）
}
# 初始化全局分析追踪器
ProfilerManager.initialize(ROOT_MODULE, PROF_CONFIG)

NODE_CONFIG = {
    **io_nodes,
    **crop_nodes,
    **face_nodes,
    **image_nodes,
    **logic_nodes,
    **mask_nodes,
    **model_nodes,
    **segment_nodes,
    **util_nodes,
    **workflow_nodes,
    **birefnet_nodes,
}

def generate_node_mappings(node_config):
    node_class_mappings = {}
    node_display_name_mappings = {}

    for node_name, node_info in node_config.items():
        node_class_mappings[node_name] = node_info["class"]
        node_display_name_mappings[node_name] = node_info.get("name", node_info["class"].__name__)

    return node_class_mappings, node_display_name_mappings

NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS = generate_node_mappings(NODE_CONFIG)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

WEB_DIRECTORY = "./js"
