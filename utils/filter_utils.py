from PIL import Image, ImageOps, ImageFilter
import numpy as np


# 定义基本色彩的HSV值
skin_colors_hsv = {
    "caucasian_light": (20, 20, 90),  # 白色人种浅肤色
    "caucasian": (20, 30, 80),  # 白色人种基准肤色
    "caucasian_dark": (20, 40, 70),  # 白色人种深肤色

    "asian_light": (30, 35, 85),  # 黄色人种浅肤色
    "asian": (30, 45, 75),  # 黄色人种基准肤色
    "asian_dark": (30, 55, 65),  # 黄色人种深肤色

    "african_light": (35, 70, 45),  # 黑色人种浅肤色
    "african": (35, 80, 35),  # 黑色人种基准肤色
    "african_dark": (35, 90, 25),  # 黑色人种深肤色

    "hispanic_light": (30, 70, 90),  # 棕色人种浅肤色
    "hispanic": (30, 80, 70),  # 棕色人种基准肤色
    "hispanic_dark": (30, 90, 50),  # 棕色人种深肤色

    "indian_light": (40, 90, 75),  # 印度人种浅肤色
    "indian": (40, 80, 65),  # 印度人种基准肤色
    "indian_dark": (40, 70, 55),  # 印度人种深肤色
}

hair_colors_hsv = {
    "black_light": (35, 30, 30),  # 黑色发色浅度
    "black": (35, 30, 20),  # 黑色发色中度
    "black_dark": (35, 30, 10),  # 黑色发色深度

    "brown_light": (20, 75, 35),  # 棕色发色浅度
    "brown": (20, 85, 25),  # 棕色发色中度
    "brown_dark": (35, 95, 15),  # 棕色发色深度

    "blonde_light": (40, 40, 90),  # 金色发色浅度
    "blonde": (40, 60, 80),  # 金色发色中度
    "blonde_dark": (40, 80, 70),  # 金色发色深度

    "red_light": (0, 100, 30),  # 红色发色浅度
    "red": (0, 80, 50),  # 红色发色中度
    "red_dark": (0, 60, 70),  # 红色发色深度

    "grey_light": (0, 0, 70),  # 灰色发色浅度
    "grey": (0, 0, 50),  # 灰色发色中度
    "grey_dark": (0, 0, 30),  # 灰色发色深度
}

base_colors_hsv = {
    'Black': (0, 0, 0),
    "white": (0, 0, 100),
    'Red': (0, 100, 100),
    'Yellow': (30, 100, 100),
    'Green': (60, 100, 100),
    'Cyan': (90, 100, 100),
    'Blue': (120, 100, 100),
    'Magenta': (150, 100, 100),
    'White': (180, 100, 100),
    'Orange': (210, 100, 100),
    'Purple': (240, 100, 100),
    'Brown': (270, 100, 100),
    'Pink': (300, 100, 100),
}

traditional_japanese_rgb = {
    '撫子': (220, 159, 180),
    '紅梅': (225, 107, 140),
    '蘇芳': (142, 53, 74),
    '退紅': (248, 195, 205),
    '一斥染': (244, 167, 185),
    '桑染': (100, 54, 60),
    '薄紅': (232, 122, 144),
    '今様': (208, 90, 110),
    '中紅': (219, 77, 109),
    '梅鼠': (158, 122, 122),
    '韓紅花': (208, 16, 76),
    '燕脂': (159, 53, 58),
    '長春': (191, 103, 102),
    '深緋': (134, 71, 63),
    '桜鼠': (177, 150, 147),
    '甚三紅': (235, 122, 119),
    '小豆': (149, 74, 69),
    '蘇芳香': (169, 99, 96),
    '赤紅': (203, 64, 66),
    '真朱': (171, 59, 58),
    '灰桜': (215, 196, 187),
    '栗梅': (144, 72, 64),
    '海老茶': (115, 67, 56),
    '銀朱': (199, 62, 58),
    '黒鳶': (85, 66, 54),
    '紅鳶': (153, 70, 57),
    '紅樺': (181, 68, 52),
    '水がき': (185, 136, 125),
    '珊瑚朱': (241, 124, 103),
    '紅檜皮': (136, 76, 58),
    '猩猩緋': (232, 48, 21),
    '鉛丹': (215, 84, 85),
    '芝翫茶': (181, 93, 76),
    '檜皮': (133, 72, 54),
    '柿渋': (163, 94, 71),
    '紅緋': (247, 92, 47),
    '栗皮茶': (106, 64, 40),
    '弁柄': (154, 80, 52),
    '照柿': (196, 98, 67),
    '江戸茶': (175, 95, 60),
    '洗朱': (251, 150, 110),
    '百塩茶': (114, 73, 56),
    '唐茶': (180, 113, 87),
    'ときがら茶': (219, 142, 113),
    '黄丹': (240, 94, 28),
    '遠州茶': (202, 120, 83),
    '樺茶': (179, 92, 55),
    '焦茶': (86, 63, 46),
    '赤香': (227, 145, 110),
    '雀茶': (143, 90, 60),
    '宗伝唐茶': (160, 103, 75),
    '深支子': (251, 153, 102),
    '胡桃': (148, 122, 109),
    '代赭': (163, 99, 54),
    '洗柿': (231, 148, 96),
    '黄櫨染': (125, 83, 44),
    '赤朽葉': (199, 133, 80),
    '礪茶': (152, 95, 42),
    '赤白橡': (225, 166, 121),
    '煎茶': (133, 91, 50),
    '萱草': (252, 159, 77),
    '洒落柿': (255, 186, 132),
    '紅鬱金': (233, 139, 42),
    '梅染': (233, 163, 104),
    '枇杷茶': (177, 120, 68),
    '丁子茶': (150, 99, 46),
    '憲法染': (67, 52, 27),
    '琥珀': (202, 122, 44),
    '薄柿': (236, 184, 138),
    '伽羅': (120, 85, 43),
    '丁子染': (176, 119, 54),
    '柴染': (150, 114, 73),
    '朽葉': (226, 148, 59),
    '金茶': (199, 128, 45),
    '菜種油': (162, 140, 55),
    '鶸茶': (108, 96, 36),
    '黄海松茶': (134, 120, 53),
    '海松茶': (98, 89, 44),
    '刈安': (233, 205, 76),
    '菜の花': (247, 217, 76),
    '黄蘗': (251, 226, 81),
    '蒸栗': (217, 205, 144),
    '青朽葉': (173, 161, 66),
    '女郎花': (221, 210, 59),
    '鶸茶': (165, 160, 81),
    '柳茶': (147, 150, 80),
    '麹塵': (177, 180, 121),
    '璃寛茶': (97, 97, 56),
    '藍媚茶': (75, 78, 42),
    '海松': (91, 98, 46),
    '千歳茶': (77, 81, 57),
    '梅幸茶': (137, 145, 107),
    '鶸萌黄': (144, 180, 75),
    '柳染': (145, 173, 112),
    '裏柳': (181, 202, 160),
    '岩井茶': (100, 106, 88),
    '萌黄': (123, 162, 63),
    '柳煤竹': (74, 89, 61),
    '松葉': (66, 96, 45),
    '青丹': (81, 110, 65),
    '薄青': (145, 180, 147),
    '柳鼠': (128, 143, 124),
    '常磐': (27, 129, 62),
    '若竹': (93, 172, 129),
    '千歳緑': (54, 86, 60),
    '白緑': (168, 216, 185),
    '老竹': (106, 131, 114),
    '木賊': (45, 109, 75),
    '御納戸茶': (70, 93, 76),
    '緑青': (36, 147, 110),
    '錆青磁': (134, 166, 151),
    '青竹': (0, 137, 108),
    'ビロード': (9, 97, 72),
    '虫襖': (32, 96, 79),
    '藍海松茶': (15, 76, 58),
    '沈香茶': (79, 114, 108),
    '青緑': (0, 170, 144),
    '青磁': (105, 176, 172),
    '水浅葱': (102, 186, 183),
    '青碧': (38, 135, 133),
    '錆鉄御納戸': (64, 91, 85),
    '高麗納戸': (48, 90, 86),
    '白群': (120, 194, 196),
    '御召茶': (55, 107, 109),
    '瓶覗': (165, 222, 228),
    '深川鼠': (119, 150, 154),
    '錆浅葱': (102, 153, 161),
    '浅葱': (51, 166, 184),
    '御納戸': (12, 72, 66),
    '新橋': (0, 137, 167),
    '錆御納戸': (51, 103, 116),
    '鉄御納戸': (37, 83, 89),
    '花浅葱': (30, 136, 168),
    '藍鼠': (86, 108, 115),
    '舛花': (87, 124, 138),
    '熨斗目花': (43, 95, 117),
    '千草': (58, 143, 183),
    '御召御納戸': (46, 92, 110),
    '勿忘草': (125, 185, 222),
    '群青': (81, 168, 221),
    '露草': (46, 169, 223),
    '黒橡': (11, 16, 19),
    '瑠璃': (0, 92, 175),
    '瑠璃紺': (11, 52, 110),
    '紅碧': (123, 144, 210),
    '藤鼠': (110, 117, 164),
    '鉄紺': (38, 30, 71),
    '紺青': (17, 50, 133),
    '紅掛花': (78, 79, 151),
    '紺桔梗': (33, 30, 85),
    '二藍': (112, 100, 154),
    '藤紫': (138, 107, 190),
    '桔梗': (106, 76, 156),
    '紫苑': (143, 119, 181),
    '滅紫': (83, 61, 91),
    '江戸紫': (119, 66, 141),
    '紫紺': (60, 47, 65),
    '深紫': (74, 34, 93),
    '菖蒲': (111, 51, 129),
    '藤煤竹': (87, 76, 87),
    '紅藤': (180, 129, 187),
    '黒紅': (63, 43, 54),
    '茄子紺': (87, 42, 63),
    '葡萄鼠': (94, 61, 80),
    '鳩羽鼠': (114, 99, 110),
    '杜若': (98, 41, 84),
    '蒲葡': (109, 46, 91),
    '牡丹': (193, 50, 142),
    '梅紫': (168, 73, 122),
    '似紫': (86, 46, 55),
    '躑躅': (224, 60, 138),
    '紫鳶': (96, 55, 62),
    '白練': (252, 250, 242),
    '胡粉': (255, 255, 251),
    '白鼠': (189, 192, 186),
    '銀鼠': (145, 152, 159),
    '素鼠': (120, 120, 120),
    '利休鼠': (112, 124, 116),
    '青鈍': (83, 89, 83),
    '溝鼠': (79, 79, 72),
    '紅消鼠': (82, 67, 61),
    '藍墨茶': (55, 60, 56),
    '檳榔子染': (58, 50, 38),
    '消炭': (67, 67, 67),
    '墨': (28, 28, 28),
    '黑': (8, 8, 8),
    '吕': (12, 12, 12)
    }


def apply_bw_filter(image):
    return image.convert('L')

def apply_retro_filter(image):
    # 模拟颗粒感
    image = image.filter(ImageFilter.GaussianBlur(radius=1))
    # 模拟褪色
    image = ImageOps.solarize(image, threshold=128)
    # 调整色调
    r, g, b = image.split()
    r = r.point(lambda p: p * 0.8)
    g = g.point(lambda p: p * 0.7)
    b = b.point(lambda p: p * 0.6)
    image = Image.merge('RGB', (r, g, b))
    return image

def apply_lomo_filter(image):
    # 暗角效果
    width, height = image.size
    center_x = width // 2
    center_y = height // 2
    for x in range(width):
        for y in range(height):
            distance = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
            attenuation = max(0, 1 - distance / np.sqrt(center_x ** 2 + center_y ** 2))
            r, g, b = image.getpixel((x, y))
            r = int(r * attenuation)
            g = int(g * attenuation)
            b = int(b * attenuation)
            image.putpixel((x, y), (r, g, b))
    # 鲜艳色彩和高对比度
    image = ImageOps.autocontrast(image)
    return image

def apply_hdr_filter(image):
    # 增强亮度和对比度
    image = ImageOps.autocontrast(image)
    return image

def apply_japanese_filter(image):
    # 柔和光线
    image = image.filter(ImageFilter.GaussianBlur(radius=0.5))
    # 淡雅色彩
    r, g, b = image.split()
    r = r.point(lambda p: p * 0.9)
    g = g.point(lambda p: p * 0.9)
    b = b.point(lambda p: p * 0.9)
    image = Image.merge('RGB', (r, g, b))
    return image

def apply_movie_filter(image):
    # 宽屏比例
    width, height = image.size
    new_width = int(width * 1.8)
    new_image = Image.new('RGB', (new_width, height))
    new_image.paste(image, ((new_width - width) // 2, 0))
    # 色彩校正
    r, g, b = new_image.split()
    r = r.point(lambda p: p * 1.1)
    g = g.point(lambda p: p * 1.1)
    b = b.point(lambda p: p * 1.1)
    new_image = Image.merge('RGB', (r, g, b))
    return new_image

def apply_sketch_filter(image):
    # 转换为灰度
    gray_image = image.convert('L')
    # 边缘检测
    edge_image = gray_image.filter(ImageFilter.FIND_EDGES)
    return edge_image

def apply_watercolor_filter(image):
    # 模糊
    image = image.filter(ImageFilter.GaussianBlur(radius=2))
    # 色彩调整
    r, g, b = image.split()
    r = r.point(lambda p: p * 0.8)
    g = g.point(lambda p: p * 0.8)
    b = b.point(lambda p: p * 0.8)
    image = Image.merge('RGB', (r, g, b))
    return image

def apply_neon_filter(image):
    # 增强色彩饱和度
    image = ImageOps.autocontrast(image)
    image = ImageOps.colorize(image.convert('L'), "#ff00ff", "#00ffff")
    return image

def apply_film_filter(image):
    # 模拟柯达胶片色彩
    r, g, b = image.split()
    r = r.point(lambda p: p * 1.2 if p < 128 else p * 0.8)
    g = g.point(lambda p: p * 1.1 if p < 128 else p * 0.9)
    b = b.point(lambda p: p * 1.3 if p < 128 else p * 0.7)
    image = Image.merge('RGB', (r, g, b))
    return image

def apply_blur_filter(image):
    return image.filter(ImageFilter.GaussianBlur(radius=2))

def apply_nostalgia_filter(image):
    # 模拟旧照片色调
    r, g, b = image.split()
    r = r.point(lambda p: p * 0.9)
    g = g.point(lambda p: p * 0.8)
    b = b.point(lambda p: p * 0.7)
    image = Image.merge('RGB', (r, g, b))
    image = ImageOps.colorize(image.convert('L'), "#d2b48c", "#8b4513")
    return image

def apply_comic_filter(image):
    # 边缘检测
    edge_image = image.convert('L').filter(ImageFilter.FIND_EDGES)
    # 填充颜色
    colored_image = ImageOps.colorize(edge_image, "#000000", "#ff0000")
    return colored_image

def apply_night_filter(image):
    # 增强亮度
    image = ImageOps.autocontrast(image)
    # 调整色彩
    r, g, b = image.split()
    r = r.point(lambda p: p * 1.2)
    g = g.point(lambda p: p * 1.1)
    b = b.point(lambda p: p * 1.3)
    image = Image.merge('RGB', (r, g, b))
    return image

def apply_food_filter(image):
    # 增强色彩饱和度
    image = ImageOps.autocontrast(image)
    image = ImageOps.colorize(image.convert('L'), "#ff7f50", "#ffa500")
    return image

def apply_portrait_filter(image):
    # 美颜、磨皮、瘦脸等功能需要更复杂的算法，此处暂不实现
    return image

def apply_motion_filter(image):
    # 动态模糊
    return image.filter(ImageFilter.BLUR)

def apply_spring_filter(image):
    # 春天的柔和效果
    image = ImageOps.colorize(image.convert('L'), "#87ceeb", "#778899")
    return image

def apply_winter_filter(image):
    # 冬天的冷色调
    image = ImageOps.colorize(image.convert('L'), "#87cefa", "#add8e6")
    return image


import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

def find_closest_color(color, color_palette):
    # 找到最接近的颜色
    color = np.array(color)
    color_palette = np.array(color_palette)
    distances = np.sqrt(np.sum((color_palette - color) ** 2, axis=1))
    index_of_smallest = np.where(distances == np.amin(distances))
    smallest_distance = color_palette[index_of_smallest]
    return smallest_distance[0]

def partition_colors(color_dict, num_partitions=8):
    from sklearn.cluster import KMeans  # 惰性导入：sklearn 为可选依赖，仅调用时需要
    # 将字典转换为二维数组
    color_palette = np.array(list(color_dict.values()))
    
    # 使用KMeans将颜色分成num_partitions个分区
    clt = KMeans(n_clusters=num_partitions)
    clt.fit(color_palette)
    partitions = [[] for _ in range(num_partitions)]
    for color, label in zip(color_palette, clt.labels_):
        partitions[label].append(color)
    return partitions

def apply_watercolor(image, weight=1):
    from sklearn.cluster import KMeans  # 惰性导入：sklearn 为可选依赖，仅调用时需要
    # 使用Bilateral Filter去除噪声并保留边缘
    blurred = cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)

    # 执行边缘检测
    edges = cv2.Canny(blurred, threshold1=100, threshold2=200)

    # 平滑边缘图像，使其更加柔和
    # 调整描边效果的强度
    edge_weight = max(weight ** 2 * 2, 0.2)  # 确保 edge_weight 不为零
    edges_smooth = cv2.GaussianBlur(edges, (0, 0), sigmaX=1.0 / edge_weight)
    edges_bgr = cv2.cvtColor(edges_smooth, cv2.COLOR_GRAY2BGR)

    # 使用Color Quantization减少颜色数量
    (h, w) = image.shape[:2]
    image = image.reshape((image.shape[0] * image.shape[1], 3))
    num_clusters = max(int(64 * weight), 8)  # 确保至少有一个聚类
    clt = KMeans(n_clusters=num_clusters)
    labels = clt.fit_predict(image)
    quant_colors = clt.cluster_centers_.astype("uint8")
    quant = quant_colors[labels].reshape(h, w, 3)

    # 对聚类后的每个颜色进行查找最接近的颜色
    color_lut = np.zeros_like(quant_colors)
    color_partitions = partition_colors(traditional_japanese_rgb, num_partitions=8)
    for i, color in enumerate(quant_colors):
        # 找到颜色所属的分区
        partition_index = np.argmin([np.mean(np.abs(part - color)) for part in color_partitions])
        closest_color = find_closest_color(color, color_partitions[partition_index])
        color_lut[i] = closest_color
        print(f"原始颜色: {color}, 替换后的颜色: {closest_color}")

    # 替换 quant 中的颜色为在 color_lut 中对应的近似颜色
    output_image = np.zeros_like(quant)
    labels = clt.predict(quant.reshape(-1, 3))
    output_image = color_lut[labels].reshape(h, w, 3)

    # 定义滤波器强度的范围
    min_blur = 1.0  # weight=0时的最小模糊度
    max_blur = 5.0  # weight=2时的最大模糊度

    # 对每个颜色通道进行处理
    channels = []
    for channel in range(3):
        single_channel = output_image[:, :, channel]
        
        # 根据weight计算模糊度
        # 调整模糊效果的强度
        blur = min_blur + (max_blur - min_blur) * (1 - np.exp(-0.25 * weight))  # 使用对数函数调整模糊度
        
        # 使用高斯滤波器
        filtered_channel = gaussian_filter(single_channel, sigma=blur)
        
        # 归一化以保持亮度
        filtered_channel = cv2.normalize(filtered_channel, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        channels.append(filtered_channel)

    # 将三个通道的图像重新组合
    img_back = cv2.merge(channels)
    # 打印最终图像的总颜色数
    unique_colors = np.unique(img_back.reshape(-1, 3), axis=0)
    print(f"最终图像的总颜色数: {len(unique_colors)}")
    # 将平滑后的边缘图像与处理过的图像混合
    result = cv2.addWeighted(img_back, 1, edges_bgr, 0.1, 0)

    return result

def apply_oilpainting(image, weight):
    # 进行油画特效处理
    size = 10  # 控制笔触大小，可根据需要调整
    dynRatio = 1  # 控制动态范围，可根据需要调整
    dst = cv2.xphoto.oilPainting(image, size, dynRatio, cv2.COLOR_BGR2Lab)
    # 图像融合
    filtered_image = cv2.addWeighted(image, 1 - weight / 3, dst, weight / 3, 0)
    return filtered_image

def apply_comic(image, weight):
    from sklearn.cluster import KMeans  # 惰性导入：sklearn 为可选依赖，仅调用时需要
    # 转换为灰度图像
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 方法 2: 使用 k-means 聚类进行颜色量化
    image_data = image.reshape((-1, 3)).astype(np.float32)
    kmeans = KMeans(n_clusters=int(20 / weight))  # 减少颜色数量，weight 影响颜色的数量
    kmeans.fit(image_data)
    quantized_image = kmeans.cluster_centers_[kmeans.labels_].astype(np.uint8)
    quantized_image = quantized_image.reshape(image.shape)

    # 调整中值滤波的核大小，使其与 weight 相关，并保证为奇数
    kernel_size = max(3, int(7 / weight))
    kernel_size = kernel_size + 1 if kernel_size % 2 == 0 else kernel_size
    median_filtered = cv2.medianBlur(gray, kernel_size)

    # 调整自适应阈值的参数，以获得更清晰的边缘，并与 weight 相关
    blockSize = max(3, int(weight * 9))
    blockSize = blockSize + 1 if blockSize % 2 == 0 else blockSize
    edges = cv2.adaptiveThreshold(median_filtered, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, blockSize, kernel_size)

    # 图像融合
    filtered_image = cv2.bitwise_and(quantized_image, quantized_image, mask=edges)

    return filtered_image

def apply_cartoon(image, weight):
    # 转换为灰度图像
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 使用pyrMeanShiftFiltering进行颜色量化
    shifted = cv2.pyrMeanShiftFiltering(image, 21, 51)

    # 调整中值滤波的核大小，使其与 weight 相关，并保证为奇数
    kernel_size = max(3, int(7 / weight))
    kernel_size = kernel_size + 1 if kernel_size % 2 == 0 else kernel_size
    median_filtered = cv2.medianBlur(gray, kernel_size)

    # 调整自适应阈值的参数，以获得更清晰的边缘，并与 weight 相关
    blockSize = max(3, int(weight * 9))
    blockSize = blockSize + 1 if blockSize % 2 == 0 else blockSize
    edges = cv2.adaptiveThreshold(median_filtered, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, blockSize, kernel_size)

    # 颜色填充
    color = cv2.bilateralFilter(shifted, 9, 300, 300)

    # 图像融合
    filtered_image = cv2.bitwise_and(color, color, mask=edges)

    return filtered_image

def apply_sketch(image, weight):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    canny = cv2.Canny(blurred, 30, 150)
    inverted = cv2.bitwise_not(canny)
    result = cv2.addWeighted(image, 1 - weight, cv2.cvtColor(inverted, cv2.COLOR_GRAY2BGR), weight, 0)
    return result

import cv2
import numpy as np

def apply_vintage(image, weight=0.5):
    # 色彩偏移（来自代码一）
    vintage_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    vintage_image[:, :, 0] = cv2.equalizeHist(vintage_image[:, :, 0])
    yellowing_matrix = np.array([[1.2, 0.9, 0.8],  # 增加红色通道，减少绿色通道和蓝色通道
                                 [0.9, 0.9, 0.8],
                                 [0.8, 0.8, 0.9]])
    vintage_image = cv2.cvtColor(vintage_image, cv2.COLOR_LAB2BGR)

    # 暗角效果
    h, w = image.shape[:2]
    x, y = np.mgrid[0:h, 0:w]
    center_x, center_y = w // 2, h // 2
    distance = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)  # 计算到中心的距离
    max_distance = np.sqrt(center_x ** 2 + center_y ** 2)  # 计算到最远点的距离
    dark_corner_mask = 1 - (distance / max_distance) ** 2  # 调整暗角掩码的计算方式
    dark_corner_mask = np.clip(dark_corner_mask, 0, 1) * weight / 6  # 限制范围并应用权重

    # 将 dark_corner_mask 转换为 uint8 类型前，先将其从 0 到 1 的范围映射到 0 到 255
    dark_corner_mask = (dark_corner_mask * 255).astype(np.uint8)
    dark_corner_mask = cv2.cvtColor(dark_corner_mask, cv2.COLOR_GRAY2BGR)

    vintage_image = cv2.addWeighted(vintage_image, 1, dark_corner_mask, weight, 0)

    # 颗粒感生成（来自代码二）
    noise = np.zeros_like(vintage_image, dtype=np.uint8)
    cv2.randn(noise, (0, 0, 0), (51, 51, 51))
    vintage_image = cv2.addWeighted(vintage_image, 1 - weight / 4, noise, weight / 4, 0)

    # 模糊效果（来自代码二）
    vintage_image = cv2.GaussianBlur(vintage_image, (5, 5), 0)

    return vintage_image

def apply_light_shadow(image, weight):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v = cv2.add(v, 50 * weight)  # 调整亮度
    hsv = cv2.merge((h, s, v))
    result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return result

def apply_color_enhance(image, weight):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = cv2.add(s, 50 * weight)  # 调整饱和度
    hsv = cv2.merge((h, s, v))
    result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return result

def apply_emboss(image, weight):  # 浮雕特效
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    emboss_kernel = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 0]])
    emboss_image = cv2.filter2D(gray, -1, emboss_kernel)
    result = cv2.addWeighted(image, 1 - weight, cv2.cvtColor(emboss_image, cv2.COLOR_GRAY2BGR), weight, 0)
    return result

def apply_mosaic(image, weight):  # 马赛克特效
    height, width, _ = image.shape
    mosaic_size = 10  # 调整马赛克块的大小
    for y in range(0, height, mosaic_size):
        for x in range(0, width, mosaic_size):
            roi = image[y:y + mosaic_size, x:x + mosaic_size]
            mean_color = np.mean(roi, axis=(0, 1))
            image[y:y + mosaic_size, x:x + mosaic_size] = mean_color
    result = cv2.addWeighted(image, 1 - weight, image, weight, 0)
    return result

def apply_vignette(image, weight):  # 晕影特效
    height, width = image.shape[:2]
    center_x = width // 2
    center_y = height // 2
    radius = min(center_x, center_y)
    for y in range(height):
        for x in range(width):
            distance = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
            attenuation = max(0, 1 - distance / radius)
            image[y, x] = image[y, x] * attenuation
    result = cv2.addWeighted(image, 1 - weight, image, weight, 0)
    return result

def apply_fisheye(image, weight):
    height, width = image.shape[:2]
    map_x = np.zeros((height, width), np.float32)
    map_y = np.zeros((height, width), np.float32)
    
    for y in range(height):
        for x in range(width):
            r = np.sqrt((x - width / 2) ** 2 + (y - height / 2) ** 2)
            theta = np.arctan2(y - height / 2, x - width / 2)
            k = 1.0 - (weight / 2) * r / (width / 2)
            if k < 0:
                k = 0
            new_x = int(width / 2 + k * r * np.cos(theta))
            new_y = int(height / 2 + k * r * np.sin(theta))
            map_x[y, x] = new_x
            map_y[y, x] = new_y
    
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)

def apply_negative(image, weight):  # 底片特效
    negative_image = 255 - image
    result = cv2.addWeighted(image, 1 - weight, negative_image, weight, 0)
    return result


from scipy.spatial import KDTree
def apply_pop_art(image, weight):
    pop_colors_hsv = []
    pop_colors_hsv.extend(list(skin_colors_hsv.values()))
    # pop_colors_hsv.extend(list(hair_colors_hsv.values()))
    pop_colors_hsv.extend(list(base_colors_hsv.values()))
    
    # 打印基础颜色的定义
    print("Base colors HSV:", pop_colors_hsv)

    # 将base_colors_hsv转换为OpenCV的HSV范围
    base_colors_hsv_cv = np.array([(h * 180 // 360, s * 255 // 100, v * 255 // 100) for h, s, v in pop_colors_hsv])
    # 打印转换后的基础颜色
    print("Base colors HSV in OpenCV range:", base_colors_hsv_cv)

    # 将图像从RGB颜色空间转换为HSV
    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    # 打印转换后的HSV图像
    print("HSV image:", hsv_image)

    # 初始化量化后的HSV图像
    quantized_hsv_image = np.zeros_like(hsv_image)

    # 创建 KD 树
    tree = KDTree(base_colors_hsv_cv)

    # 获取H通道的值
    h_values = hsv_image[..., 0]

    # 第一组：0~4 和 25~179
    mask_group1 = (h_values <= 7) | (h_values >= 23)
    if np.any(mask_group1):
        h_diff = np.abs(base_colors_hsv_cv[:, 0] - h_values[mask_group1][:, np.newaxis])
        h_diff = np.minimum(h_diff, 180 - h_diff)
        closest_indices = np.argmin(h_diff, axis=1)
        quantized_hsv_image[mask_group1] = base_colors_hsv_cv[closest_indices]

    # 第二组：5~24
    mask_group2 = (h_values >= 8) & (h_values <= 22)
    if np.any(mask_group2):
        # 使用 KDTree 查询最近邻点，考虑HSV三个通道
        hsv_values = hsv_image[mask_group2].reshape(-1, 3)
        distances, indices = tree.query(hsv_values)
        quantized_hsv_image[mask_group2] = base_colors_hsv_cv[indices].reshape(np.sum(mask_group2), 3)

    # 将量化后的HSV图像转换回RGB
    pop_art_image = cv2.cvtColor(quantized_hsv_image.astype(np.uint8), cv2.COLOR_HSV2RGB)
    # 打印转换后的RGB图像
    print("Pop art image:", pop_art_image)

    # 直接使用NumPy数组操作来混合图像
    result_image = (1 - weight) * image + weight * pop_art_image

    # 确保结果图像的值在有效范围内 [0, 255]，并且是uint8类型
    result_image = np.clip(result_image, 0, 255).astype(np.uint8)

    # 应用双边滤波减少马赛克效果
    return cv2.bilateralFilter(result_image, 19, 90, 90)

def apply_old_movie(image, weight):  # 老电影特效
    # 添加噪点
    noise_intensity = max(1, 20 * weight)
    noise = np.random.randint(0, noise_intensity, size=image.shape, dtype=np.uint8)
    noisy_image = cv2.add(image, noise)
    
    # 添加划痕效果（模拟）
    if weight > 0:
        scratch_intensity = weight  # 划痕的强度
        scratch_kernel = np.array([[0, 0, 0, 0, 0],
                                   [0, 0, -1, 0, 0],
                                   [-1, 1, 1, 1, -1],
                                   [0, 0, -1, 0, 0],
                                   [0, 0, 0, 0, 0]], dtype=np.float32) * scratch_intensity
        
        # 随机选择划痕位置
        num_scratches = int(weight * 10)  # 根据 weight 调整划痕的数量
        height, width, channels = image.shape
        for _ in range(num_scratches):
            x = np.random.randint(0, width - 5)
            y = np.random.randint(0, height - 5)
            scratch_intensity_random = np.random.uniform(0.5, 1.0) * scratch_intensity  # 随机划痕强度
            scratch_kernel_random = scratch_kernel * scratch_intensity_random
            scratch_kernel_random = np.clip(scratch_kernel_random, -1, 1)  # 限制划痕核的值在 -1 到 1 之间
            scratch_kernel_random = (scratch_kernel_random + 1) * 127.5  # 将值映射到 0 到 255 之间
            scratch_kernel_random = scratch_kernel_random.astype(np.uint8)
            
            # 添加alpha通道
            alpha = np.abs(scratch_kernel_random - 127.5) / 127.5  # 计算alpha值
            alpha = np.clip(alpha, 0, 1)
            alpha = (alpha * 255).astype(np.uint8)
            
            # 确保 scratch_kernel_random 与 noisy_image 的子图像具有相同的通道数
            scratch_kernel_random = np.dstack([scratch_kernel_random] * channels)
            
            # 应用划痕核
            for c in range(channels):
                noisy_image[y:y+5, x:x+5, c] = (alpha * scratch_kernel_random[:, :, c] + (1 - alpha) * noisy_image[y:y+5, x:x+5, c])
    
    # 确保划痕效果不会超过图像的亮度范围
    scratched_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
    
    return scratched_image

def apply_stereo(image, weight):  # 立体特效
    # 这里简单地通过水平位移来模拟立体效果
    shift = 20  # 调整位移量
    stereo_image = np.zeros_like(image)
    stereo_image[:, :shift] = image[:, -shift:]
    stereo_image[:, shift:] = image[:, :-shift]
    result = cv2.addWeighted(image, 1 - weight, stereo_image, weight, 0)
    return result

def apply_crystal(image, weight):  # 晶体重构特效
    # 这里简单地通过随机颜色填充来模拟
    crystal_image = np.zeros_like(image)
    height, width, _ = image.shape
    for y in range(height):
        for x in range(width):
            crystal_image[y, x] = np.random.randint(0, 255, size=3)
    result = cv2.addWeighted(image, 1 - weight, crystal_image, weight, 0)
    return result

def apply_light_shadow_separation(image, weight):  # 光影分离特效
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ret, thresh = cv2.threshold(gray_image, 127, 255, cv2.THRESH_BINARY)
    light_image = cv2.bitwise_and(image, image, mask=thresh)
    shadow_image = cv2.bitwise_and(image, image, mask=cv2.bitwise_not(thresh))
    result = cv2.addWeighted(image, 1 - weight, light_image, weight / 2, 0) + cv2.addWeighted(image, 1 - weight, shadow_image, weight / 2, 0)
    return result

def apply_color_separation(image, weight):  # 色彩分离特效
    num_bins = 8  # 调整颜色量化的级别
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv_image)
    h = np.uint8(np.floor(h / (180 / num_bins)) * (180 / num_bins))
    s = np.uint8(np.floor(s / (256 / num_bins)) * (256 / num_bins))
    v = np.uint8(np.floor(v / (256 / num_bins)) * (256 / num_bins))
    color_separation_image = cv2.merge((h, s, v))
    color_separation_image = cv2.cvtColor(color_separation_image, cv2.COLOR_HSV2BGR)
    result = cv2.addWeighted(image, 1 - weight, color_separation_image, weight, 0)
    return result

def apply_gaussian_blur_background(image, weight):  # 高斯模糊背景特效
    # 提取前景（假设前景为图像中心部分）
    height, width, _ = image.shape
    foreground = image[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4]
    # 对背景进行高斯模糊
    background = cv2.GaussianBlur(image, (15, 15), 0)
    background[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = foreground
    result = cv2.addWeighted(image, 1 - weight, background, weight, 0)
    return result

def apply_illusion(image, weight):  # 幻彩特效
    # 简单地通过随机颜色变换来模拟
    illusion_image = np.random.randint(0, 255, size=image.shape, dtype=np.uint8)
    result = cv2.addWeighted(image, 1 - weight, illusion_image, weight, 0)
    return result

def apply_infrared(image, weight):  # 红外特效
    # 增加红色通道的值，降低蓝色通道的值
    infrared_image = image.copy()
    infrared_image[:, :, 2] = np.clip(infrared_image[:, :, 2] * 0.5, 0, 255)
    infrared_image[:, :, 0] = np.clip(infrared_image[:, :, 0] * 1.5, 0, 255)
    result = cv2.addWeighted(image, 1 - weight, infrared_image, weight, 0)
    return result

def apply_dehaze(image, weight): # 去雾特效。使用暗通道先验（Dark Channel Prior）算法的简单实现
    # 计算暗通道
    def dark_channel(image, size=15):
        b, g, r = cv2.split(image)
        min_channel = cv2.min(cv2.min(r, g), b)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
        dark = cv2.erode(min_channel, kernel)
        return dark

    # 估算大气光值
    def estimate_atmospheric_light(image, dark):
        height, width = image.shape[:2]
        image_size = height * width
        num_pixels = int(0.001 * image_size)
        dark_flat = dark.flatten()
        indices = np.argpartition(dark_flat, -num_pixels)[-num_pixels:]
        brightest_pixels = image.reshape((image_size, 3))[indices]
        atmospheric_light = np.max(brightest_pixels, axis=0)
        return atmospheric_light

    # 去雾
    def recover(image, dark, atmospheric_light, omega=0.95):
        t = 1 - omega * dark / atmospheric_light
        t = cv2.max(t, 0.1)  # 下限阈值
        recovered = np.zeros_like(image)
        for i in range(3):
            recovered[:, :, i] = (image[:, :, i] - atmospheric_light[i]) / t + atmospheric_light[i]
        recovered = cv2.max(recovered, 0)
        recovered = cv2.min(recovered, 255)
        recovered = np.uint8(recovered)
        return recovered

    dark = dark_channel(image)
    atmospheric_light = estimate_atmospheric_light(image, dark)
    dehazed_image = recover(image, dark, atmospheric_light)
    # 根据 weight 调整去雾效果
    result = cv2.addWeighted(image, 1 - weight, dehazed_image, weight, 0)
    return result

import torch

def add_gaussian_noise(image, mean=0, std=10):
    """
    模拟PhotoShop中的添加杂色滤镜，给输入图像添加高斯分布杂色（噪声）。

    参数:
    image (torch.Tensor 或 numpy.ndarray): 输入的图像数据，形状需为bhwc，数据类型为float32。
    mean (float): 高斯分布的均值，默认值为0。
    std (float): 高斯分布的标准差，默认值为10，控制噪声强度。

    返回:
    torch.Tensor 或 numpy.ndarray: 添加高斯杂色后的图像，类型和输入图像类型保持一致，形状同样为bhwc。
    """
    if isinstance(image, torch.Tensor):
        # 如果是torch.Tensor类型，先将其转换为numpy数组进行处理，后续再转换回torch.Tensor
        image_numpy = image.detach().cpu().numpy()
        device = image.device
    elif isinstance(image, np.ndarray):
        image_numpy = image
    else:
        raise ValueError("输入图像类型不受支持，仅支持torch.Tensor或numpy.ndarray类型")

    # 获取图像的形状信息，确保是bhwc格式
    if image_numpy.ndim != 4:
        raise ValueError("输入图像的形状必须为bhwc格式")
    
    batch_size, height, width, channels = image_numpy.shape

    # 生成符合高斯分布的随机噪声，形状和图像一致（bhwc）
    noise = np.random.normal(mean, std, size=(batch_size, height, width, channels)).astype(np.float32)

    # 将噪声添加到图像上
    noisy_image_numpy = image_numpy + noise

    # 进行数值范围的限制，避免超出合理范围（例如0-1或者0-255等，这里以0-1为例，可按需调整）
    noisy_image_numpy = np.clip(noisy_image_numpy, 0, 1)

    if isinstance(image, torch.Tensor):
        # 如果输入是torch.Tensor，将处理后的numpy数组转换回torch.Tensor并放回原设备上
        noisy_image = torch.from_numpy(noisy_image_numpy).to(device).float()
    else:
        noisy_image = noisy_image_numpy

    return noisy_image

import cv2
import numpy as np

def high_contrast_retain(image, radius=10):
    """
    模拟Photoshop的高反差保留滤镜。

    参数:
    image (numpy.ndarray): 输入的图像数据，形状为HWC，数据类型为uint8。
    radius (int): 高斯模糊的半径，控制边缘的宽度，默认值为10。

    返回:
    numpy.ndarray: 应用高反差保留滤镜后的图像，形状为HWC，数据类型为uint8。
    """
    # 确保输入图像为uint8类型
    if image.dtype != np.uint8:
        raise ValueError("输入图像的数据类型必须为uint8")

    # 将图像转换为浮点类型，以便进行数学运算
    image_float = image.astype(np.float32)

    # 对图像进行高斯模糊
    blurred = cv2.GaussianBlur(image_float, (0, 0), sigmaX=radius, sigmaY=radius)

    # 计算原始图像与高斯模糊图像之间的差异
    diff = image_float - blurred

    # 将差异图像与原始图像相加
    result = image_float + diff

    # 将结果转换回uint8类型，并进行数值范围的限制
    result = np.clip(result, 0, 255).astype(np.uint8)

    return result