FEATURES_5 = {
    "left_eye": [1],
    "right_eye": [0],
    "eyes": list(range(2)),
    "nose_tip": [2],
    "nose": [2],
    "left_mouth": [3],
    "right_mouth": [4],
    "mouth": list(range(3, 5))
}

FEATURES_106 = {
    # 脸颊  准确
    'cheeks': list(range(34)),
    'left_cheek': list(range(0, 13)),
    'right_cheek': list(range(22, 34)),
    'jaw': list(range(13, 22)),  # 下巴
    # 眼眉嘴鼻
    'main': list(range(34, 106)),
    # 眼睛  准确
    'left_eye': list(range(87, 97)), 
    'right_eye': list(range(33, 43)),
    'eyes': list(range(33, 43)) + list(range(87, 97)),
    # 鼻子  准确
    'nose_bridge': [72, 73, 74, 86],
    'nose_wing': [
        75, 76, 77,  # 左侧
        78, 79, 80, 81, 82, # 下
        83, 84, 85  # 右侧
        ],
    'nose_tip': [86],
    'nose': list(range(72, 87)),  # 准确
    # 眉毛
    'left_brow': list(range(97, 106)),
    'right_brow': list(range(43, 52)),
    'brows': list(range(43, 52)) + list(range(97, 106)),
    # 嘴唇
    'outer_lip': list(range(52, 64)),
    'inner_lip': list(range(64, 72)),
    'upper_lip': list(range(85, 92)) + list(range(97, 102)),
    'lower_lip': list(range(85)) + list(range(91, 98)) + list(range(101, 105)),
    'mouth': list(range(52, 72)),
    # 轮廓
    'outline': list(range(33)) + list(range(48, 51)) + list(range(102, 105)),
    'outline_forehead': list(range(33)) + list(range(48, 51)) + list(range(102, 105))
}

FEATURES_68 = {
    # 脸颊
    'cheeks': list(range(17)),
    'left_cheek': list(range(6)),
    'right_cheek': list(range(11, 17)),
    'jaw': list(range(6, 11)),
    # 眼眉嘴鼻
    'main': list(range(17, 68)),
    # 眼睛
    'left_eye': list(range(42, 48)),
    'right_eye': list(range(36, 42)),
    'eyes': list(range(36, 48)),
    # 鼻子
    'nose_bridge': list(range(27, 31)),
    'nose_wing': list(range(31, 36)),
    'nose_tip': [30],
    'nose': list(range(27, 36)),
    # 眉毛
    'left_brow': list(range(22, 26)),
    'right_brow': list(range(17, 21)),
    'brows': list(range(17, 21)) + list(range(22, 26)),
    # 嘴唇
    'outer_lip': list(range(48, 60)),
    'inner_lip': list(range(60, 68)),
    'upper_lip': list(range(48, 54)) + list(range(60, 64)),
    'lower_lip': list(range(48)) + list(range(54, 60)) + list(range(64, 67)),
    'mouth': list(range(48, 68)),
    # 轮廓
    'outline': list(range(27)),
    'outline_forehead': list(range(27))
}