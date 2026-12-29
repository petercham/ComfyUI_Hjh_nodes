import torch
import numpy as np

from typing import List, Tuple, Union, Optional

from .predict.ultralytics_yolo import UltralyticsYOLO
from .predict.ultralytics_fastsam import UltralyticsFastSAM
from .utils.image_utils import apply_mask, np_to_tensor, tensor_to_pil, Plot
from .utils.mask_utils import OpsMask, get_mask_max_inter, merge_masks
from .utils.path_utils import get_path
from .utils.common_utils import OpsVisionFormat, OpsResize, Sort, box_from_mask
from .operations.box import OpsBox

from .utils.logger import logger


category_global = "HJH-Tools 🎨/Segment"


class UltralyticsBase:
    def __init__(self):
        self.name = self.__class__.__name__
        self.cls_name = None  # 如果子类的模型有分类（如检测、分割、关键点等），

    @classmethod
    def INPUT_TYPES(cls):
        raise NotImplementedError("INPUT_TYPES must be implemented in subclasses.")

    RETURN_TYPES = ("MASK", "BOX", "IMAGE", "MASK", "IMAGE",)
    RETURN_NAMES = ("masks", "boxes", "debug_image", "d_merged_mask", "d_merged_image",)
    OUTPUT_IS_LIST = (True, True, False, False, False, )

    FUNCTION = "predict"
    CATEGORY = category_global

    def predict(self, 
            image, 
            model, 
            conf, 
            iou, 
            valid, 
            extra_args=None, 
            sort_method="original", 
            debug=False
        ) -> Tuple[List[torch.Tensor],  # masks 列表长度等于 image 的 batch_size，每个 mask 的形状为 (n, h, w)
                   List[torch.Tensor],  # boxes 列表长度等于 image 的 batch_size，每个 box 的形状为 (n, 4)
                   torch.Tensor,  # debug_image 形状为 (b, h, w, c)。在 image 上 plot 出 masks、boxs（及其 labels） 等信息
                   torch.Tensor,  # d_merged_mask 形状为 (b, h, w)，每个 batch 是将 (n, h, w) 的 mask 合并成一个 (h, w) 的 mask
                   torch.Tensor  # d_merged_image 形状为 (b, h, w, c)，是将 d_merged_mask 应用到 image 后的 image
                   ]:
        logger.debug(f"{self.name} 程序启动时 image Type: {type(image)}, Shape: {image.shape}, DataType: {image.dtype}")
        device = image.device
        b, h, w, c = image.shape

        # 创建默认结果占位符
        empty_mask = torch.zeros((1, h, w), dtype=torch.float, device=device)
        default_box = torch.tensor([[0, 0, 0, 0]], dtype=torch.int32, device=device)

        # 配置参数
        kwargs = {
            'conf': conf,
            'iou': iou,
            'valid': valid,
            'retina_masks': True,
        }
        
        # 添加额外参数
        if extra_args:
            try:
                # 过滤掉空值参数
                clean_params = {k: v for k, v in extra_args.items() if v is not None}
                kwargs.update(clean_params)
                logger.info(f"{self.name} 添加额外参数: {clean_params.keys()}")
            except Exception as e:
                logger.error(f"参数更新失败: {e}")
        
        logger.info(f"{self.name} 完整参数: {kwargs}")
        debug_image = image.clone()

        try:
            # 使用子类自己的 Ultralytics 库的具体实例推理（如 Ultralytics.YOLO、Ultralytics.FastSAM 等）
            results = model.get(image, **kwargs)  # 当前推理规范就是 source 为唯一的位置参数，其余参数都作为关键字参数
            logger.debug(f"{self.name} 推理完成，结果数量: {len(results) if results else 0}")
        except Exception as e:
            logger.error(f"模型推理失败: {e}")
            # 返回空结果
            masks_out = [empty_mask] * b
            boxes_out = [default_box] * b
            merged_mask_out = torch.zeros((b, h, w), dtype=torch.float, device=device)
            merged_image_out = image

            # 只创建调试图像（不包含结果）
            if debug:
                debug_image = self.plot(image, [None]*b, boxes_out, debug, points=None)
            return (masks_out, boxes_out, debug_image, merged_mask_out, merged_image_out)

        # 检查结果是否为空
        if not results:
            logger.warning("没有检测到有效结果")
            masks_out = [empty_mask] * b
            boxes_out = [default_box] * b
            merged_mask_out = torch.zeros((b, h, w), dtype=torch.float, device=device)
            merged_image_out = image
            
            # 直接返回源图像（不包含结果）
            debug_image = image
            return (masks_out, boxes_out, debug_image, merged_mask_out, merged_image_out)

        # 获取掩码和边界框
        try:
            masks = model.get_mask(method=sort_method, index=None, dst_type=None)
            if not isinstance(masks, list):
                masks = [masks]
                
            boxes = model.get_box(method=sort_method, index=None, dst_type=None)
            if not isinstance(boxes, list):
                boxes = [boxes]
            
            logger.debug(f"{self.name} 获取掩码数量: {len(masks)}, 边界框数量: {len(boxes)}")
        except Exception as e:
            logger.error(f"获取掩码/边界框失败: {e}")
            # 使用空结果占位
            masks = [empty_mask] * len(results)
            boxes = [default_box] * len(results)

        # 处理掩码
        masks_out = []
        for mask in masks:
            if mask is None or (isinstance(mask, torch.Tensor) and mask.numel()) == 0:
                masks_out.append(empty_mask)
            else:
                masks_out.append(mask)
        
        # 处理边界框
        boxes_out = []
        for box in boxes:
            if box is None or (isinstance(box, torch.Tensor) and box.numel()) == 0:
                boxes_out.append(default_box)
            else:
                boxes_out.append(box)
        
        # 处理合并掩码
        merged_mask_out = torch.zeros((b, h, w), dtype=torch.float, device=device)
        try:
            merged_list = []
            for mask in masks_out:
                if mask is not None:
                    try:
                        merged = OpsMask.merge_batch(mask)
                        merged_list.append(merged)
                    except Exception as e:
                        logger.error(f"合并掩码失败: {e}")
                        merged_list.append(empty_mask)
                else:
                    merged_list.append(empty_mask)
            
            merged_mask_tensor = torch.stack(merged_list)
            merged_mask_out = OpsVisionFormat.mask(
                merged_mask_tensor, dst_format="bhw", dst_dtype=torch.float32
            )
        except Exception as e:
            logger.error(f"合并掩码转换失败: {e}")
        
        # 应用掩码到图像
        try:
            merged_image_out = apply_mask(image, merged_mask_out)
        except Exception as e:
            logger.error(f"应用掩码失败: {e}")
            merged_image_out = image.clone()
        
        # 创建调试图像
        if debug:
            logger.info(f"{self.name} plot with results of type: {type(results)}")
            # 获取分类标签
            labels_idx = model.get_label()
            names_dict = model.get_names_dict()
            labels = [model.get_class_name(labels_idx[i], names_dict) for i in range(len(results))]
            points = kwargs.get("points", None)  # 如果有传入points参数，则使用它（绘制 FastSAM 或 SAM 模型的点提示参数）
            if points:  # 如果points不为空，则将[[float, float]] 转换为[np.array([float, float])]
                points = [np.array(point) for point in points]
            debug_image = self.plot(image, boxes_out, labels, masks_out, points)
        else:
            debug_image = image
        
        return (masks_out, boxes_out, debug_image, merged_mask_out, merged_image_out)

    def plot(self, image, boxes, labels, masks, points):
        """
        生成带有边界框的可视化图像
        """
        # 创建带结果的调试图像
        # results.plot(image, boxes=True, show=False) 
        # 用自定义颜色、粗细在结果图上重绘边界框
        logger.info(f"{self.name} plot with points: {points}")
        plotter = Plot()
        logger.info(f"在 Shape 为 {image.shape} 的图像上绘制边界框: {boxes}")
        debug_image = plotter.mask(image, masks, color=(1.0, 0, 0), alpha=0.5)  # 红色，半透明
        debug_image = plotter.box(debug_image, boxes, color=(0, 1.0, 0), width=None, labels=labels)  # 绿色，宽度自适应
        debug_image = plotter.point(debug_image, points, color=(0, 0, 1.0), radius=None)  # 蓝色，半径自适应
        logger.info(f"{self.name} 添加边界框后的调试图像 shape: {debug_image.shape}")
        debug_image = OpsVisionFormat.image(debug_image, "bhwc", torch.float32)  # 转换回 torch.Tensor

        return debug_image


class SegmentByYOLO(UltralyticsBase):
    def __init__(self):
        super().__init__()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", ),
                "segment_model": ("YOLOSeg", {}),
                "conf": ("FLOAT", {"default": 0.90, "min": 0, "max": 1, "step": 0.01}),
                "iou": ("FLOAT", {"default": 0.80, "min": 0, "max": 1, "step": 0.01}),
                "cls": (["None"] + list(UltralyticsYOLO.classes.keys()),),
                "sort_method": (Sort.METHOD,),
                "valid": ("BOOLEAN", {"default": False}),
                "debug": ("BOOLEAN", {"default": False}),
            },
        }

    def predict(self, image, segment_model, conf, iou, valid=False, cls=None, sort_method="original", debug=False):
        extra_args = {}
        if cls is not None and cls != 'None':
            extra_args['classes'] = UltralyticsYOLO.classes[cls]

        return super().predict(image, segment_model, conf, iou, valid, extra_args, sort_method, debug)


class SegmentByFastSAM(UltralyticsBase):
    def __init__(self):
        super().__init__()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", ),
                "fast_sam_model": ("FASTSAM", {}),
                "conf": ("FLOAT", {"default": 0.90, "min": 0, "max": 1, "step": 0.01}),
                "iou": ("FLOAT", {"default": 0.80, "min": 0, "max": 1, "step": 0.01}),
                "sort_method": (Sort.METHOD,),
                "valid": ("BOOLEAN", {"default": False}),
                "debug": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "text": ("STRING", {}),
                "box": ("BOX", {}),
                "use_box_center": ("BOOLEAN", {"default": False}),
                "point": ("COORD", {}),
                "use_image_center": ("BOOLEAN", {"default": False}),
            }
        }

    def predict(self, image, fast_sam_model, conf, iou, valid=False, 
                text=None, box=None, point=None, use_box_center=False, 
                use_image_center=False, sort_method="original", debug=False):
        """确保设备一致的 FastSAM 推理处理"""
        b = image.shape[0]  # 批处理大小
        device = image.device  # 获取输入图像设备

        # 结果容器
        masks_list = []      # 掩码列表 (每个元素是目标列表)
        boxes_list = []      # 边界框列表 (每个元素是目标列表)
        debug_images = []     # 调试图像列表 (每个元素是单个图像张量)
        seg_masks = []        # 分割掩码列表 (每个元素是单个图像掩码)
        result_images = []    # 结果图像列表 (每个元素是单个图像张量)

        # 处理提示
        text_prompt = text.strip() if text and text.strip() else None
        boxes_prompt = self._process_prompt(box, b, 4) if box else None
        points_prompt = self._process_prompt(point, b, 2) if point else None

        # 添加中心点
        if use_box_center and boxes_prompt:
            points_prompt = self._add_centers(points_prompt, boxes_prompt, b, 'box')
        if use_image_center:
            points_prompt = self._add_centers(points_prompt, image, b, 'image')

        # 处理每张图像
        for i in range(b):
            try:
                # 准备提示参数
                params = {}
                if text_prompt: params['texts'] = text_prompt
                if boxes_prompt and i < len(boxes_prompt): 
                    params['bboxes'] = boxes_prompt[i]
                if points_prompt and i < len(points_prompt): 
                    params['points'] = points_prompt[i]
                    params['labels'] = [1] * len(points_prompt[i])

                # 执行推理
                masks, boxes, debug_img, seg_mask, result_img = super().predict(
                    image[i:i+1], fast_sam_model, conf, iou, valid, params, sort_method, debug
                )

                # 确保所有结果在相同设备上
                masks = [m.to(device) for m in masks] if masks else []
                boxes = [b.to(device) for b in boxes] if boxes else []
                debug_img = debug_img.to(device)
                seg_mask = seg_mask.to(device)
                result_img = result_img.to(device)

                # 收集结果
                masks_list.extend(masks)
                boxes_list.extend(boxes)
                debug_images.append(debug_img)
                seg_masks.append(seg_mask)
                result_images.append(result_img)
            except Exception as e:
                logger.error(f"处理图像 {i+1} 失败: {e}")
                # 创建空结果 (确保在正确设备上)
                self._add_empty_result(image[i:i+1], device, masks_list, boxes_list, 
                                      debug_images, seg_masks, result_images)

        # 准备最终输出
        return (
            masks_list,  # 目标掩码列表 (每个元素是目标列表)
            boxes_list,  # 边界框列表 (每个元素是目标列表)
            torch.cat(debug_images, dim=0) if debug_images else image,  # 调试图像 (批处理张量)
            torch.cat(seg_masks, dim=0) if seg_masks else torch.zeros(
                (b, image.shape[1], image.shape[2]), dtype=torch.float32, device=device
            ),  # 分割掩码 (批处理张量)
            torch.cat(result_images, dim=0) if result_images else image  # 结果图像 (批处理张量)
        )

    def _process_prompt(self, data, batch_size, dim_size):
        """处理提示数据"""
        if isinstance(data, torch.Tensor):
            data = data.cpu().numpy()

        # 处理不同维度
        if data.ndim == 1:  # 单元素
            return [data.tolist()] * batch_size
        elif data.ndim == 2:  # 多元素或批处理
            if data.shape[0] == batch_size:  # 批处理
                return [data[i].tolist() for i in range(batch_size)]
            else:  # 多元素
                return [data[0].tolist()] * batch_size
        elif data.ndim == 3:  # 批处理多元素
            return [data[i][0].tolist() for i in range(min(data.shape[0], batch_size))]
        return None

    def _add_centers(self, points_list, source, batch_size, center_type):
        """添加中心点"""
        points_list = points_list or [[] for _ in range(batch_size)]

        for i in range(batch_size):
            if center_type == 'box' and i < len(source):
                x1, y1, x2, y2 = source[i]
                points_list[i].append([(x1+x2)/2, (y1+y2)/2])
            elif center_type == 'image':
                img = source[i]
                h, w = img.shape[:2]
                points_list[i].append([w/2, h/2])

        return points_list

    def _add_empty_result(self, image_i, device, masks_list, boxes_list, 
                         debug_images, seg_masks, result_images):
        """添加空结果 (确保在正确设备上)"""
        try:
            # 获取图像尺寸
            _, h, w, _ = image_i.shape

            # 创建空结果 (确保在正确设备上)
            masks_list.append([torch.zeros((h, w), dtype=torch.float, device=device)])
            boxes_list.append([torch.tensor([0, 0, w, h], dtype=torch.int32, device=device)])
            debug_images.append(image_i.to(device))
            seg_masks.append(torch.zeros((1, h, w), dtype=torch.float, device=device))
            result_images.append(image_i.to(device))
        except Exception as e:
            logger.error(f"创建空结果失败: {e}")


class SegmentBySAM(UltralyticsBase):
    def __init__(self):
        super().__init__()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", ),
                "sam_model": ("SAM", {}),
                "conf": ("FLOAT", {"default": 0.90, "min": 0, "max": 1, "step": 0.01}),
                "iou": ("FLOAT", {"default": 0.80, "min": 0, "max": 1, "step": 0.01}),
                "sort_method": (Sort.METHOD,),
                "valid": ("BOOLEAN", {"default": False}),
                "debug": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "box": ("BOX", {}),  # 将 box 设为可选输入
                "point": ("COORD", {}),  # 将 point 设为可选输入
            }
        }

    def predict(self, image, sam_model, conf, iou, valid=False, box=None, point=None, sort_method="original", debug=False):
        extra_args = {}
        if box is not None and box != 'None':
            extra_args['bboxes'] = [box[i].tolist() for i in range(box.shape[0])]  # 把 (n,4) 形状的 torch.Tensor box 转换为 (n,4) 形状的 list
        if point is not None and point != 'None':
            extra_args['points'] = [point[i].tolist() for i in range(point.shape[0])]  # 把 (n,2) 形状的 torch.Tensor point 转换为 (n,2) 形状的 list
        

        return super().predict(image, sam_model, conf, iou, valid, extra_args, sort_method, debug)


class SegmentByFaceParsing:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image":("IMAGE",{}),
            "face_parsing_predictor":("VITSeg",{}),
        }}
    
    RETURN_TYPES = ("MASK","MASK",)
    RETURN_NAMES = ("mask","debugs",)
    OUTPUT_IS_LIST = (False,True,)
    FUNCTION = "run"
    CATEGORY = category_global
    def run(self, face_parsing_predictor, image):
        image = tensor_to_pil(image)
        masks,debugs = face_parsing_predictor.predict(image)
        """
        通过堆叠并求和来合并 masks。
        适用于所有 mask 都是二值（0或1）的情况。
        """
        if not masks:
            return torch.empty(0)

        # 1. 将字典中的所有张量堆叠成一个新的张量
        # stack 会增加一个新的维度 (dim=0)
        # 形状从 [H, W] 变为 [N, H, W]，其中 N 是 mask 的数量
        stacked_masks = torch.stack(list(masks.values()))
        
        # 2. 沿着新维度（dim=0）求和
        # 形状从 [N, H, W] 变回 [H, W]
        merged_mask = torch.sum(stacked_masks[1:], dim=0)
        
        # 3. (可选) 将结果二值化，使其变回 0 或 1
        # 任何大于0的值都变为1
        merged_mask_binary = (merged_mask > 0).int()
        return (merged_mask_binary,debugs,)


class FindMaxHead:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_list": ("IMAGE",),
                "person_mask_list": ("MASK",),
                "face_mask_list": ("MASK",),
                "hair_mask_list": ("MASK",),
            },
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("MASK", "BOX", "MASK", "BOX", "IMAGE", "IMAGE",)
    RETURN_NAMES = ("max_head_mask", "max_head_box", "matched_person_mask", "matched_person_box", "match_images", "debug_images")
    OUTPUT_IS_LIST = (False, False, False, False, True, True,)
    
    FUNCTION = "find"
  
    CATEGORY = category_global

    def merge_and_stack(self, mask_list):
        # 合并掩码列表中的所有掩码，并连接成一个张量
        merged_masks = [merge_masks(msk) for msk in mask_list]
        return torch.stack(merged_masks, dim=0)

    def find(self, image_list, person_mask_list, face_mask_list, hair_mask_list):
        logger.debug(f"FindMaxHead 程序启动时 image Type: {type(image_list)}, Lens: {len(image_list)}")
        batch_image = torch.cat(image_list, dim=0)
        device = batch_image.device
        logger.debug(f"FindMaxHead batch_image Shape: {batch_image.shape}, Device: {device}")
        _, h, w, _ = batch_image.shape
        # 创建一个空掩码用于填充
        empty_mask = torch.zeros((1, h, w), dtype=torch.float, device=device)
        default_box = torch.tensor([0, 0, w, h], dtype=torch.int32)
        
        # 匹配最大人脸对应的person和hair
        max_face_mask_list = [f[0] if f is not None and len(f) > 0 else empty_mask for f in face_mask_list]
        max_face_mask = torch.stack(max_face_mask_list, dim=0)
        logger.debug(f"FindMaxHead max_face_mask.shape: {max_face_mask.shape}")
        matched_person_mask_list = get_mask_max_inter(person_mask_list, max_face_mask_list)
        matched_person_mask = torch.cat(matched_person_mask_list, dim=0)
        logger.debug(f"FindMaxHead matched_person_mask.shape: {matched_person_mask.shape}")
        matched_hair_mask_list = get_mask_max_inter(hair_mask_list, matched_person_mask_list)
        matched_hair_mask = torch.cat(matched_hair_mask_list, dim=0)
        logger.debug(f"FindMaxHead matched_hair_mask.shape: {matched_hair_mask.shape}")
        
        # 计算头的掩码
        head_masks = [merge_masks([fm, hm]) if fm is not None else empty_mask for fm, hm in zip(max_face_mask_list, matched_hair_mask_list)]
        max_head_mask = torch.cat(head_masks, dim=0)
        logger.debug(f"FindMaxHead max_head_mask.shape: {max_head_mask.shape}")

        # 获取每个 head mask 的边界框
        max_head_box = box_from_mask(max_head_mask)
        logger.debug(f"FindMaxHead max_head_box.shape: {max_head_box.shape}")

        # 获取每个 matched person mask 的边界框
        matched_person_box = box_from_mask(matched_person_mask)
        logger.debug(f"FindMaxHead matched_person_box.shape: {matched_person_box.shape}")
        # 混合每个输入 mask_list 内部掩码元素的 batch
        merged_persons_mask = self.merge_and_stack(person_mask_list)
        merged_faces_mask = self.merge_and_stack(face_mask_list)
        merged_hairs_mask = self.merge_and_stack(hair_mask_list)
        
        max_face_image = apply_mask(batch_image, max_face_mask)
        match_person_image = apply_mask(batch_image, matched_person_mask)
        match_hair_image = apply_mask(batch_image, matched_hair_mask)
        debug_person = apply_mask(batch_image, merged_persons_mask)
        debug_face = apply_mask(batch_image, merged_faces_mask)
        debug_hair = apply_mask(batch_image, merged_hairs_mask)

        logger.debug(f"FindMaxHead Return Shape. max_head_mask: {max_head_mask.shape}, max_head_box: {max_head_box.shape}, matched_person_mask: {matched_person_mask.shape}, matched_person_box: {matched_person_box.shape}")
        logger.debug(f"FindMaxHead Return Shape. debug_person: {debug_person.shape}, debug_face: {debug_face.shape}, debug_hair: {debug_hair.shape}")
        return (max_head_mask, max_head_box, matched_person_mask, matched_person_box, [max_face_image, match_person_image, match_hair_image], [debug_person, debug_face, debug_hair])