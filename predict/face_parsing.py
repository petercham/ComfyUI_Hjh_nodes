# PU-2 施工票头（审计关口 CONDITIONAL 5 条必改点，逐条落实）：
# 1. 节点路径不走基类 get()：predict(img) 同名兼容入口保留原签名与语义，
#    _predict 只承载实现本体；dict[label→mask] 结果直通，不补
#    RESULT_MAP/result_attributes（审签必改点 1）。
# 2. registry.py 仅作惰性发现面，不替换 model_nodes 三工厂、不被节点引用。
# 3. 权重缺失阶段只交付结构/mock 级证据，runtime 对拍记 BLOCKED（见测试）。
# 4. 降级冒烟：transformers from_pretrained 原始异常直通，不新增包装。
# 5. 禁区零触碰：predictor.py / face_predict.py / birefnet / __init__.py /
#    三个节点文件。
import torch
from torch import nn
import json

from ..utils.logger import logger
from .predictor import PredictorBase

# 惰性导入：transformers 仅在 FaceParsing._load 时才需要（缺失时 model 域
# 仍可注册，报错收敛为执行期 from_pretrained 原始异常直通）。模块级
# __getattr__ 按需注入原顶层符号，保留 mock.patch.object(face_parsing, ...)
# 的绑定面（tests/test_predictor_base_l1_subclasses.py:306-307,371）。
_LAZY_TRANSFORMERS_SYMBOLS = (
    "SegformerImageProcessor", "SegformerForSemanticSegmentation",
)


def __getattr__(name):
    if name in _LAZY_TRANSFORMERS_SYMBOLS:
        import transformers as _transformers
        globals()["SegformerImageProcessor"] = (
            _transformers.SegformerImageProcessor
        )
        globals()["SegformerForSemanticSegmentation"] = (
            _transformers.SegformerForSemanticSegmentation
        )
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

class FaceParsing(PredictorBase):
    # PU-2：transformers processor 吃 PIL Image，走 direct 直通——跳过
    # _format_source，原始 PIL 位置参数直进 _predict，processor 内部
    # Resize/Normalize 与 img.size[::-1] 上采样语义保持不变。
    predict_mode = "direct"
    predict_config = {
        "source": {
            "type": "image",
            "format": "wh",  # PIL Image 契约（direct 模式不经 _format_source）
            "dtype": None,
        },
        "default_parameters": {},
        "result_type": None,
        "result_attributes": None,  # dict[label→mask] 非结构型，不建访问器
        "result_keys": None,
    }
    PARAM_MAP = {}
    RESULT_MAP = {}  # 多标签字典无法表达为映射，直通 predict()（审签必改点 1）

    def __init__(self,dir,device="cuda"):
        super().__init__()
        # device cuda,mps,cpu
        self.image_processor, self.model = self._load(dir)
        self.model.to(device)
        self.device = device

    def _load(self, dir):
        """PU-2：基类加载钩子，搬运 from_pretrained 双件（processor + model）。

        报错口径不变：from_pretrained 的原始异常直通，不新增包装。
        """
        # 模块级属性优先（patch.object 注入的 fake 优先），缺失才惰性导入。
        # 用 import transformers as _transformers 避免把符号名变为局部变量
        # （否则 if 分支跳过时下方引用命中 UnboundLocalError）。
        if "SegformerImageProcessor" not in globals():
            import transformers as _transformers
            globals()["SegformerImageProcessor"] = (
                _transformers.SegformerImageProcessor
            )
            globals()["SegformerForSemanticSegmentation"] = (
                _transformers.SegformerForSemanticSegmentation
            )
        image_processor = SegformerImageProcessor.from_pretrained(dir)
        model = SegformerForSemanticSegmentation.from_pretrained(dir)
        return image_processor, model

    def predict(self, img,):
        """同名兼容入口（segment_nodes.SegmentByFaceParsing 调用），语义不变。"""
        return self._predict(img)

    def _predict(self, img):
        inputs = self.image_processor(images=img, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        logits = outputs.logits  # shape (batch_size, num_labels, ~height/4, ~width/4)

        # resize output to match input image dimensions
        upsampled_logits = nn.functional.interpolate(logits,
                        size=img.size[::-1], # H x W
                        mode='bilinear',
                        align_corners=False)

        # get label masks
        mask = upsampled_logits.argmax(dim=1)[0]

        labeled_masks = {}
        temps = []
        for id, label in self.model.config.id2label.items():
            logger.info(f"{id}: {label}")
            labeled_mask = torch.zeros_like(mask, dtype=torch.uint8)
            labeled_mask[mask == int(id)] = 1
            labeled_mask = labeled_mask.unsqueeze(0)
            labeled_masks[label] = labeled_mask
            temps.append(labeled_mask)
        logger.info(f"labeled_masks number: {len(temps)}")
        return labeled_masks,temps

        # return mask.unsqueeze(0)
