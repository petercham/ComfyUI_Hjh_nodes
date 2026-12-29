"""DEP-LIST：requirements.txt 四层清单松绑断言（纯文本，不安装、不联网）。

口径沿 ENV-1：原生 ABI 敏感包不许精确钉，只保留下限范围，由上游解析；
``imageio-ffmpeg==0.5.1`` 是 AV-7 已验收的快照锚，维持不动；``av`` 自
ENV-3 起放宽为范围 ``av>=17.0.0,<20.0.0``（上游 ColorPrimaries 下限 +
19.x 已复验上限）。

DEP-LIST 起清单分四层（核心 / 人脸 / 分割 / 可选）共 14 行声明；BR-2 吸收
BiRefNet 后补账 BiRefNet 层 4 行（惰性导入降级），收口共 18 行声明：
``numpy`` 去声明——宿主 ``requirements.txt`` 已自带 ``numpy>=1.25.0``，
本仓重复声明属冗余；``scipy`` 虽宿主自带但为核心域顶层硬依赖且宿主
无下限，故显式声明下限固定本仓最低可运行面。版本下限取两环境
便携 pip list 实测最小值。
"""

import unittest
from pathlib import Path

REQUIREMENTS_PATH = Path(__file__).resolve().parent.parent / "requirements.txt"

# 四层声明集合（逐行比对，允许新增注释行）。
EXPECTED_DECLARATIONS = {
    # 核心
    "av>=17.0.0,<20.0.0",
    "imagehash>=4.3.2",
    "imageio>=2.37.2",
    "imageio-ffmpeg==0.5.1",
    "numba>=0.61.2",
    "onnxruntime>=1.21.1",
    "opencv-python>=4.11.0.86",
    "scikit-image>=0.25.2",
    "scipy>=1.18.0",
    # 人脸
    "insightface>=0.7.3",
    # 分割
    "ultralytics>=8.3.167",
    # 可选
    "matplotlib>=3.10.3",
    "psutil>=7.0.0",
    "scikit-learn>=1.9.0",
    "xxhash>=3.5.0",
    # BiRefNet 层（BR-2 吸收后补账，惰性导入降级）
    "timm>=1.0.0",
    "einops>=0.7.0",
    "kornia>=0.7.0",
    "huggingface_hub>=0.25.0",
}

FORBIDDEN_EXACT_PINS = (
    "numpy==", "insightface==", "imagehash==",
    "scikit-learn==", "opencv-python==", "onnxruntime==",
    "numba==", "scipy==", "imageio==",
)


def _declaration_lines():
    text = REQUIREMENTS_PATH.read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines()
            if line.strip() and not line.strip().startswith("#")]


class RequirementsLooseTests(unittest.TestCase):
    def test_no_exact_pins_for_native_abi_sensitive_packages(self):
        for line in _declaration_lines():
            for banned in FORBIDDEN_EXACT_PINS:
                self.assertFalse(
                    line.lower().startswith(banned),
                    f"exact pin {line!r} must be loosened to a range")

    def test_snapshot_anchors_and_ranges_present(self):
        lines = _declaration_lines()
        self.assertIn("av>=17.0.0,<20.0.0", lines)
        self.assertIn("imageio-ffmpeg==0.5.1", lines)

    def test_no_numpy_declaration(self):
        # DEP-LIST：numpy 由宿主 requirements 自带，本仓不再重复声明。
        for line in _declaration_lines():
            self.assertFalse(
                line.lower().startswith("numpy"),
                f"numpy must not be re-declared by this repo: {line!r}")

    def test_declaration_set_exactly_as_expected(self):
        # 四层声明无遗漏、无多余（注释行不计入）。
        self.assertEqual(set(_declaration_lines()), EXPECTED_DECLARATIONS)


if __name__ == "__main__":
    unittest.main()
