import os
import urllib.request as request
import random
from datetime import datetime

import numpy as np
import cv2
from PIL import Image, ImageDraw

import folder_paths
from custom_nodes.ComfyUI_Hjh_nodes.utils.image_utils import pil_to_tensor, tensor_to_pil
from custom_nodes.ComfyUI_Hjh_nodes.utils.text_image import TextImage as TI
from custom_nodes.ComfyUI_Hjh_nodes.utils.path_utils import get_path

category_global = "HJH-Workflow 🪅/template"

import logging

# 设置日志记录器
# logger = logging.getLogger("HJH_SegmNodesLogger")
# logger.setLevel(logging.CRITICAL)
'''
NOTSET（0）：这是默认的日志级别，如果未显式设置日志级别，将使用此级别。通常，这意味着继承自父日志器的级别。
DEBUG（10）：详细的信息，通常仅在诊断问题时使用。
INFO（20）：确认一切按预期运行的消息。
WARNING（30）：表明有潜在问题的情况，但软件仍可正常运行。
ERROR（40）：发生错误，软件无法执行某些功能。
CRITICAL（50）：严重的错误，表明软件可能无法继续运行。
'''
# handler = logging.StreamHandler()
# formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# handler.setFormatter(formatter)
# logger.addHandler(handler)
from ..utils.logger import logger

class BBox:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required":{
                "x1":("INT", {"default":0}),
                "y1":("INT", {"default":0}),
                "x2":("INT", {"default":0}),
                "y2":("INT", {"default":0}),
            },
            "optional": {
                "pil":("PIL",{}),
            },
        }

    RETURN_TYPES = ("BOX","INT","INT","INT","INT","BOX","INT","INT","INT","INT")
    RETURN_NAMES = ("bbox","x1","y1","x2","y2","tirm_bbox","tirm_x1","tirm_y1","tirm_x2","tirm_y2",)

    FUNCTION = "create"

    CATEGORY = category_global

    def create(self, x1, y1, x2, y2, pil=None,):
        bbox = (x1, y1, x2, y2,)
        tirm_bbox = (x1, y1, x2, y2,)
        if pil is not None:
            w,h = pil.size
            bbox = (0,0,w,h)
            tirm_bbox = pil.getbbox()
        tirm_x1, tirm_y1, tirm_x2, tirm_y2 = tirm_bbox

        return (bbox, x1, y1, x2, y2, tirm_bbox, tirm_x1, tirm_y1, tirm_x2, tirm_y2, )

class Padding:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required":{
                "left":("INT", {"default":0}),
                "top":("INT", {"default":0}),
                "right":("INT", {"default":0}),
                "bottom":("INT", {"default":0}),
            },
        }

    RETURN_TYPES = ("BOX",)
    RETURN_NAMES = ("padding",)

    FUNCTION = "create"

    CATEGORY = category_global

    def create(self, left, top, right, bottom,):
        padding = (left, top, right, bottom,)
        return (padding, )

class RandomSeed:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required":{
            },
        }

    RETURN_TYPES = ("INT","STRING")
    RETURN_NAMES = ("seed","seed_str")

    FUNCTION = "create"

    CATEGORY = category_global

    @classmethod
    def IS_CHANGED(cls,):
        return datetime.timestamp(datetime.now())
    
    def create(self):
        seed = random.randint(1,99999999999999)
        print(seed)
        return (seed, str(seed))
    

class Color:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required":{
                "mode":(["c4","c3",],{}),
                "c1":("INT", {"default":0,"min":0,"max":255}),
                "c2":("INT", {"default":0,"min":0,"max":255}),
                "c3":("INT", {"default":0,"min":0,"max":255}),
                "c4":("INT", {"default":0,"min":0,"max":255}),
            },
        }

    RETURN_TYPES = ("BOX",)
    RETURN_NAMES = ("color",)

    FUNCTION = "create"

    CATEGORY = category_global

    def create(self, mode, c1, c2, c3, c4):
        if mode=="c4":
            color = (c1,c2,c3,c4)
        else:
            color = (c1,c2,c3)
        return (color, )


class TensorToPIL:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image":("IMAGE",{}),
            },
        }

    RETURN_TYPES = ("PIL",)
    RETURN_NAMES = ("pil",)

    FUNCTION = "run"

    CATEGORY = category_global

    def run(self, image):
        return (tensor_to_pil(image), )   


class PILToTensor:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pil":("PIL",{}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    FUNCTION = "run"

    CATEGORY = category_global

    def run(self, pil):
        return (TI.pil_to_tensor(pil), )  


class TextImage:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        fonts_dirs = get_path("fonts")
        files = []
        for dir in fonts_dirs: 
            files += [os.path.join(dir, f) for f in os.listdir(dir) if os.path.isfile(os.path.join(dir, f))]
        return {
            "required": {
                "text":("STRING",{}),
                "font_path": (files,),
                "font_size":("INT",{"default":80,}),
                "orientation":(["horizontal","vertical"],{"default":"horizontal"}),
                "deg":("INT",{"default":0,"min":0, "max":360, "step":1}),
            },
            "optional":{
                "font_color":("BOX",{}),
                "bg_color":("BOX",{}),
            }
        }

    RETURN_TYPES = ("PIL","IMAGE",)
    RETURN_NAMES = ("pil","image",)

    FUNCTION = "create"
  
    CATEGORY = category_global

    def create(self, text, font_path, font_size, orientation, deg,font_color=(255,255,255,255), bg_color=(255,255,255,0)):
        ti = TI(text,font_path,font_size,font_color,bg_color,orientation,deg)
        pil = ti.image
        image = ti.to_tensor()

        return (pil, image, )


class LoadPIL:
    @classmethod
    def INPUT_TYPES(s):
        input_dir = folder_paths.get_input_directory()
        files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
        return {"required":
                    {
                     "image": (sorted(files), {"image_upload": True}),
                     "image_path": ("STRING",{"default": ""}),
                    },
                }

    CATEGORY = category_global
    
    RETURN_TYPES = ("PIL",)
    RETURN_NAMES = ("pil",)
    FUNCTION = "load_image"

    def load_image(self, image, image_path):
        if(image_path):
            image = image_path

        if(image.lower().startswith('http')):
            response = request.urlopen(image)
            img_array = np.array(bytearray(response.read()), dtype=np.uint8)
            img = Image.fromarray(cv2.imdecode(img_array, cv2.IMREAD_COLOR))
        else:
            image_path = folder_paths.get_annotated_filepath(image)
            img = Image.open(image_path)

        return (img,)


class BoxMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "item_width":("INT",{"default":0}),
                "item_height":("INT",{"default":0}),
            },
            "optional":{
                "bg_color":("BOX",{}),
                "bbox_color":("BOX",{}),
                "box_padding":("BOX",{}),
                "bbox":("BOX",{}),
                "pil_mask":("PIL",{}),
                "pil_mask_align":([
                    "center",
                    "left","left-top","left-bottom",
                    "top", "bottom",
                    "right","right-top","right-bottom",
                ],{}),
                "pil_mask_resize_method":(["None", "scale-inside", "scale-over", "resize"],{}),
            }
        }

    RETURN_TYPES = "PIL",#"IMAGE",
    RETURN_NAMES = "pil",#"debugs",

    # OUTPUT_IS_LIST = False,False,True,
    FUNCTION = "create"
    CATEGORY = category_global

    def create(self, item_width, item_height, 
               bg_color=(255,255,255,0),
               bbox=None,box_padding=(0,0,0,0), bbox_color=(255,255,255,255),
               pil_mask=None, pil_mask_align="center",pil_mask_resize_method="None"):
        
        if bbox is not None:
            # 创建画布
            bbox_size = get_bbox_size(bbox)
            item_width = max(item_width,bbox_size[0])
            item_height = max(item_height,bbox_size[1])
            image = Image.new("RGBA", (item_width, item_height), bg_color)
            box_image = Image.new("RGBA", bbox_size, bbox_color)
            if pil_mask is not None:
                if pil_mask.mode !="RGBA":
                    pil_mask = pil_mask.convert("RGBA")

                pil_mask = resize_with_box(pil_mask_resize_method, bbox_size, pil_mask, box_padding)
                pil_mask_pos = get_aligned_postion(pil_mask_align, bbox_size , pil_mask.size, box_padding)

                box_image.paste(pil_mask, pil_mask_pos)

            image.paste(box_image, bbox[:2])
        else:
            image = Image.new("RGBA", (item_width, item_height), bg_color)

        return image,


class FillPILWithMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask_pil":("PIL",{}),
                "fill_pil":("PIL",{}),
                "align":([
                    "center",
                    "left","left-top","left-bottom",
                    "top", "bottom",
                    "right","right-top","right-bottom",
                ],{}),
                "resize_method":(["None", "scale-inside", "scale-over", "resize"],{}),
            },
        }

    RETURN_TYPES = "PIL",#"IMAGE",
    RETURN_NAMES = "pil",#"debugs",

    # OUTPUT_IS_LIST = False,False,True,
    FUNCTION = "fill"
    CATEGORY = category_global
    def fill(self, mask_pil, fill_pil, align, resize_method):
        bbox = mask_pil.getbbox()
        bbox_size = get_bbox_size(bbox)
        fill_pil = resize_with_box(resize_method,bbox_size,fill_pil,)
        fill_pil_pos = get_aligned_postion(align,bbox_size,fill_pil.size)
        fill_image = Image.new("RGBA", mask_pil.size, (255,255,255,0))
        fill_image.paste(fill_pil, fill_pil_pos)
        image = Image.new("RGBA", mask_pil.size, (255,255,255,0))
        image.paste(fill_image,(0,0),mask_pil)

        return image,

class MergeTwoPILs:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pil1":("PIL",{}),
                "pil2":("PIL",{}),
                "overflow":(["hidden","visible"],{}),
                "align":([
                    "center",
                    "left","left-top","left-bottom",
                    "top", "bottom",
                    "right","right-top","right-bottom",
                ],{}),
            },
            "optional":{
                "padding":("BOX",{}),
            },
        }

    RETURN_TYPES = "PIL",#"IMAGE",
    RETURN_NAMES = "pil",#"debugs",

    # OUTPUT_IS_LIST = False,False,True,
    FUNCTION = "merge"
    CATEGORY = category_global

    def merge(self, pil1, pil2, overflow, align,padding=(0,0,0,0)):
        if pil1.mode !="RGBA":
            pil1 = pil1.convert("RGBA")

        if pil2.mode !="RGBA":
            pil2 = pil1.convert("RGBA")

        x1,y1 = get_aligned_postion(align,pil1.size,pil2.size,padding)        

        if overflow=="hidden":
            image1 = Image.new("RGBA", pil1.size)
            image1.paste(pil1,(0,0))

            image2 = Image.new("RGBA", pil1.size)
            image2.paste(pil2,(x1,y1))
        else:
            box1 = (0,0,pil1.size[0],pil1.size[1])
            box2 = (x1,y1,x1+pil2.size[0],y1+pil2.size[1])
            merged_size, merged_box = get_boxes_size(box1, box2)
            p1_x = 0
            p1_y = 0

            p2_x = x1
            p2_y = y1
            if merged_box[0] < 0:
                p1_x = -merged_box[0]
                p2_x = 0

            if merged_box[1] < 0:
                p1_y = -merged_box[1]
                p2_y = 0
            
            image1 = Image.new("RGBA", merged_size)
            image1.paste(pil1,(p1_x, p1_y))

            image2 = Image.new("RGBA", merged_size)
            image2.paste(pil2,(p2_x, p2_y))

        output = Image.alpha_composite(image1, image2)
        
        return output,

class PastePILs:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width":("INT",{"default":0}),
                "height":("INT",{"default":0}),
                "method":(["list","stack"],{}),
                "pil1":("PIL",{}),
            },
        }

    RETURN_TYPES = "PIL",#"IMAGE",
    RETURN_NAMES = "pil",#"debugs",

    # OUTPUT_IS_LIST = False,False,True,
    FUNCTION = "paste"
    CATEGORY = category_global

    def paste(self, width, height, method, **kwargs):
        lastTop = 0
        image = Image.new("RGBA", (width,height))
        for k, v in kwargs.items():
            if(v.mode != "RGBA"):
                v = v.convert("RGBA")
            if(method=="list"):
                # item = Image.new("RGBA", v.size)
                # item.paste(v,(0,lastTop))
                # image = Image.alpha_composite(image,item)
                image.paste(v,(0, lastTop))
                lastTop += v.size[1]
            else:
                item = Image.new("RGBA", (width,height))
                item.paste(v,(0,0))
                image = Image.alpha_composite(image,item)

        return image,


def get_aligned_postion(align, bsize, psize, padding=(0,0,0,0)):
    bw, bh = bsize
    pw, ph = psize

    if align == "left":
        x = 0 + padding[0]
        y = bh / 2 - ph / 2
    elif align == "left-top":
        x = 0 + padding[0]
        y = 0 + padding[1]
    elif align == "left-bottom":
        x = 0 + padding[0]
        y = bh - ph - padding[3]
    elif align == "right":
        x = bw - pw - padding[2]
        y = bh / 2 - ph / 2
    elif align == "right-top":
        x = bw - pw - padding[2]
        y = 0 + padding[1]
    elif align == "right-bottom":
        x = bw - pw - padding[2]
        y = bh - ph - padding[3]
    elif align == "top":
        x = bw / 2 - pw / 2
        y = 0 + padding[1]
    elif align == "bottom":
        x = bw / 2 - pw / 2
        y = bh - ph - padding[3]
    else:
        x = bw / 2 - pw / 2
        y = bh / 2 - ph / 2

    return (round(x), round(y))


def resize_with_box(method, bsize, img, padding=(0,0,0,0)):
    width, height = img.size
    bbox_width, bbox_height = bsize

    # 计算缩放比例
    width_ratio = bbox_width / width
    height_ratio = bbox_height / height

    if method=="scale-inside":
        bbox_width = bbox_width-padding[0]-padding[2]
        bbox_height = bbox_width-padding[1]-padding[3]

        width_ratio = bbox_width / width
        height_ratio = bbox_height / height

        ratio = min(width_ratio, height_ratio)
        new_width = round(width * ratio)
        new_height = round(height * ratio)
        return img.resize((new_width, new_height), Image.Resampling.LANCZOS)
     
    elif method=="scale-over":
        ratio = max(width_ratio, height_ratio)
        new_width = round(width * ratio)
        new_height = round(height * ratio)
        return img.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    elif method=="resize":
        return img.resize((bbox_width, bbox_height), Image.Resampling.LANCZOS)
    else:
        return img  


def get_boxes_size(box1, box2):
    bbox = (
        min(box1[0], box2[0]),  # 左上角x坐标
        min(box1[1], box2[1]),  # 左上角y坐标
        max(box1[2], box2[2]),  # 右下角x坐标
        max(box1[3], box2[3])   # 右下角y坐标
    )
    w = bbox[2]-bbox[0]
    h = bbox[3]-bbox[1]
    size = (w,h)
    return size, bbox 


def get_bbox_size(bbox): 
    w = bbox[2]-bbox[0]
    h = bbox[3]-bbox[1]
    return w, h


__all__ = [
    "BBox", "Padding", "Color",

    "TensorToPIL","PILToTensor", 
    "MergeTwoPILs","FillPILWithMask","PastePILs",

    "TextImage","BoxMask",
    "LoadPIL",
    "RandomSeed",
]