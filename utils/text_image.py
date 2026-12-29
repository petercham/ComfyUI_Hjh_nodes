from PIL import Image, ImageDraw, ImageFont
import numpy as np
from torchvision import transforms
import torch

class TextImage:
    def __init__(self,text,font_path,size=40,color=(0, 0, 0, 255),bg_color=(255, 255, 255, 255),orientation='horizontal',deg=0) -> None:
        self.text = text
        self.orientation = orientation
        self.bg_color = bg_color
        self.color = color

        self.image = TextImage.text_to_image(text,font_path,size,color,bg_color,orientation,deg)
        pass

    @staticmethod
    def text_to_image(text, font_path, font_size=100, text_color=(0, 0, 0, 255), bg_color=(255, 255, 255, 255), orientation='horizontal',deg=0):
        # 创建一个空白图像
        font = ImageFont.truetype(font_path, font_size)
        
        # 计算文本的尺寸
        text_bbox = font.getbbox(text)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        if orientation == 'vertical':
            # 计算竖排文本的尺寸
            max_char_width = 0
            total_char_height = 0
            for char in text:
                char_bbox = font.getbbox(char)
                char_width = char_bbox[2] - char_bbox[0]
                char_height = char_bbox[3] - char_bbox[1]
                char_height = char_height if char_height>0 else font_size
                max_char_width = max(max_char_width, char_width)
                total_char_height += char_height
            
            # 创建一个图像
            image = Image.new('RGBA', (max_char_width, total_char_height), bg_color)
            mask = Image.new('RGBA', (max_char_width, total_char_height), (255,255,255,0))
            draw = ImageDraw.Draw(image)
            draw_m = ImageDraw.Draw(mask)

            # 在图像上绘制竖排文本
            x, y = 0, 0
            for char in text:
                char_bbox = font.getbbox(char)
                char_width = char_bbox[2] - char_bbox[0]
                char_height = char_bbox[3] - char_bbox[1]
                char_height = char_height if char_height>0 else font_size
                draw.text((x, y+char_height), char, font=font, anchor="lb", fill=text_color)
                draw_m.text((x, y+char_height), char, font=font, anchor="lb", fill=(255,255,255,255))

                y += char_height
        else:
            # 创建一个图像
            image = Image.new('RGBA', (text_width, text_height), bg_color)
            mask = Image.new('RGBA', (text_width, text_height), (255,255,255,0))
            draw = ImageDraw.Draw(image)
            draw_m = ImageDraw.Draw(mask)

            # 在图像上绘制文本
            draw.text((0, 0), text,font=font, anchor="lt", fill=text_color)
            # draw_m.text((0, 0), text,font=font, anchor="lt", fill=(255,255,255,255))
        
        
        if deg%360 != 0:
            image = image.rotate(deg,expand=True,resample=Image.Resampling.LANCZOS)
            mask = mask.rotate(deg,expand=True,resample=Image.Resampling.LANCZOS)
        
        bbox = mask.getbbox()
        image = image.crop(bbox)
        # mask = mask.crop(bbox)
        
        # final_image = Image.new("RGBA",image.size, bg_color)
        # final_image.paste(image, (0,0),mask.split()[3])
        # image = bg
        # final_image = TextImage.pil_to_tensor(final_image)

        return image

    @staticmethod
    def get_bbox(image,bg_color=(0,0,0)):
        mask = (image != bg_color).any(axis=-1)
        coords = np.argwhere(mask)
        y, x = coords.min(axis=0)
        y2, x2 = coords.max(axis=0) + 1

        return (x,y,x2,y2)
    
    @staticmethod
    def pil_to_tensor(image):
        toT = transforms.ToTensor()
        tensor = toT(image).permute(1, 2, 0).unsqueeze(0)
        
        return tensor

    def to_tensor(self):
        return TextImage.pil_to_tensor(self.image)

# # 示例文本
# text = "你好，2024！"
# # 生成横排图片
# image_horizontal= TextImage(text,"猴尊宋体.ttf",size=100,color=(255,255,255,255)， orientation='horizontal',deg=90)
# image_horizontal.image.save('output_horizontal.png')
# image_horizontal.mask.save('output_horizontal_mask.png')

# original_image = Image.open("a.jpg").convert("RGBA")

# mask = Image.new("RGBA",original_image.size,(0,0,0,0))
# mask.paste(image_horizontal.mask,(100,100))

# result_image = Image.composite(original_image, Image.new("RGBA", original_image.size), mask)

# result_image.save("new_image.png")