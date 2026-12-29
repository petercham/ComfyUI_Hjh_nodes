# PU-2 施工票头（审计关口 CONDITIONAL 5 条必改点，逐条落实）：
# 1. 节点路径不走基类 get()：predict(img) 同名兼容入口保留原签名与语义，
#    _predict 只承载实现本体；(gender, age) 标量元组非结构型直通。
# 2. registry.py 仅作惰性发现面，不替换 model_nodes 三工厂、不被节点引用。
# 3. 权重缺失阶段只交付结构/mock 级证据，runtime 对拍记 BLOCKED（见测试）。
# 4. 降级冒烟：transformers from_pretrained 原始异常直通，不新增包装。
# 5. 禁区零触碰：predictor.py / face_predict.py / birefnet / __init__.py /
#    三个节点文件。
# GA 双目录加载在子类 __init__ 内分别构建两个 Analyzer；_load 仅作单件
# 加载的薄封装，不得强塞基类单参数 _load（审签必改点 5 / §四风险表）。

from PIL import Image
# import os
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from .predictor import PredictorBase

# 惰性导入：transformers 仅在 Analyzer 构造时才需要（缺失时 model 域仍可
# 注册，报错收敛为执行期 from_pretrained 原始异常直通）。模块级 __getattr__
# 按需注入原顶层符号，保留 mock.patch.object(gender_age_analyzer, ...) 的
# 绑定面（tests/test_predictor_base_l1_subclasses.py）。
_LAZY_TRANSFORMERS_SYMBOLS = ("ViTImageProcessor", "ViTForImageClassification")


def __getattr__(name):
    if name in _LAZY_TRANSFORMERS_SYMBOLS:
        import transformers as _transformers
        globals()["ViTImageProcessor"] = _transformers.ViTImageProcessor
        globals()["ViTForImageClassification"] = (
            _transformers.ViTForImageClassification
        )
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class Analyzer:
    def __init__(self, dir, device="cuda"):
        # 模块级属性优先（patch.object 注入的 fake 优先），缺失才惰性导入。
        # 用 import transformers as _transformers 避免把符号名变为局部变量
        # （否则 if 分支跳过时下方引用命中 UnboundLocalError）。
        if "ViTImageProcessor" not in globals():
            import transformers as _transformers
            globals()["ViTImageProcessor"] = _transformers.ViTImageProcessor
            globals()["ViTForImageClassification"] = (
                _transformers.ViTForImageClassification
            )
        self.processor = ViTImageProcessor.from_pretrained(dir)
        self.model = ViTForImageClassification.from_pretrained(dir)
        self.model.to(device)
        self.device = device

    def predict(self, img,):
        inputs = self.processor(img, return_tensors='pt').to(self.device)
        outputs = self.model(**inputs)

        logits = outputs.logits
        predicted_class_idx = logits.argmax(-1).item()
        predicted_class = self.model.config.id2label[predicted_class_idx]
        
        return predicted_class
    
class GA_Analyzer(PredictorBase):
    # PU-2：ViT processor 吃 PIL Image，走 direct 直通——跳过
    # _format_source，原始 PIL 位置参数直进 _predict。
    predict_mode = "direct"
    predict_config = {
        "source": {
            "type": "image",
            "format": "wh",  # PIL Image 契约（direct 模式不经 _format_source）
            "dtype": None,
        },
        "default_parameters": {},
        "result_type": None,
        "result_attributes": None,  # (gender, age) 标量元组非结构型直通
        "result_keys": None,
    }
    PARAM_MAP = {}
    RESULT_MAP = {}

    def __init__(self,gender_dir,age_dir, device="cuda"):
        super().__init__()
        # 双目录分别构建，不得强塞基类单参数 _load
        self.gender_handler = self._load(gender_dir, device)
        self.age_handler = self._load(age_dir, device)

    def _load(self, model_dir, device="cuda"):
        """PU-2：单件加载薄封装——构建一个 Analyzer（processor + model）。

        报错口径不变：from_pretrained 的原始异常直通，不新增包装。
        """
        return Analyzer(model_dir, device)

    def predict(self, img):
        """同名兼容入口（face_nodes.GenderAgeAnalysis 调用），语义不变。"""
        return self._predict(img)

    def _predict(self, img):
        gender = self.gender_handler.predict(img)
        age = self.age_handler.predict(img)

        return (gender,age)
    
    @classmethod
    def open_image(cls,img_path):
        img = Image.open(img_path)
        if img.mode != "RGB":
            img = img.convert("RGB")
        return img
