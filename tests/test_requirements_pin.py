"""DEP-LIST: requirements.txt 四层清单钉版断言。

钉版口径（先声明）：``imageio-ffmpeg==0.5.1`` 精确等于 python_embeded 实装
版本；``av`` 自 ENV-3 起放宽为范围 ``av>=17.0.0,<20.0.0``——下限由上游
comfy_api 的 ColorPrimaries 需求决定，上限守住 19.x 已复验区间，升 20+
须重跑 AV-S/AV-H 全探针。AV-S/AV-1~AV-6 原结论出自 av 14.4.0 构建。

DEP-LIST 起清单分四层共 14 行：核心 9 行（含两条快照锚 av /
imageio-ffmpeg）、人脸 1 行、分割 1 行、可选 4 行；BR-2 吸收 BiRefNet
后补账 BiRefNet 层 4 行（timm/einops/kornia/huggingface_hub），收口共
18 行五层。``numpy`` 去声明
（宿主自带）；``imageio`` 显式声明——image_saver 顶层直引
``imageio.v3``，虽由 imageio-ffmpeg 间接拉起仍作诚实账。版本下限取
两环境便携 pip list 实测最小值；``ultralytics`` 收口回本机实装 8.3.167
（导入面实测通过，8.4.24 地板与实装脱节），``einops`` 收口至实装
0.7.0（rearrange 实测通过）。

纯文件文本断言 + 运行时版本交叉断言；运行时无对应包时 skipTest 而非假绿
（本仓 CI/宿主环境可能未装 av）。
"""

import importlib.metadata
import unittest
from pathlib import Path

REQUIREMENTS_PATH = Path(__file__).resolve().parent.parent / "requirements.txt"

CORE_LINES = {
    "av>=17.0.0,<20.0.0",
    "imagehash>=4.3.2",
    "imageio>=2.37.2",
    "imageio-ffmpeg==0.5.1",
    "numba>=0.61.2",
    "onnxruntime>=1.21.1",
    "opencv-python>=4.11.0.86",
    "scikit-image>=0.25.2",
    "scipy>=1.18.0",
}

FACE_LINES = {
    "insightface>=0.7.3",
}

SEGMENT_LINES = {
    "ultralytics>=8.3.167",
}

BIREFNET_LINES = {
    "timm>=1.0.0",
    "einops>=0.7.0",
    "kornia>=0.7.0",
    "huggingface_hub>=0.25.0",
}

OPTIONAL_LINES = {
    "matplotlib>=3.10.3",
    "psutil>=7.0.0",
    "scikit-learn>=1.9.0",
    "xxhash>=3.5.0",
}

PINNED_LINES = {
    "av>=17.0.0,<20.0.0",
    "imageio-ffmpeg==0.5.1",
}


def _requirement_lines():
    text = REQUIREMENTS_PATH.read_text(encoding="utf-8")
    # ENV-1 起 requirements 含注释行（av 钉版锚定说明），不计入声明集合。
    return [line.strip() for line in text.splitlines()
            if line.strip() and not line.strip().startswith("#")]


class RequirementsPinTests(unittest.TestCase):
    def test_pinned_lines_present_exactly(self):
        lines = _requirement_lines()
        for pinned in PINNED_LINES:
            self.assertIn(pinned, lines)

    def test_five_groups_union_exactly(self):
        lines = _requirement_lines()
        expected = CORE_LINES | FACE_LINES | SEGMENT_LINES | OPTIONAL_LINES | BIREFNET_LINES
        # 五组并集精确相等（无删行、无重复、无多余），且恰为 18 行声明。
        for group in (CORE_LINES, FACE_LINES, SEGMENT_LINES, OPTIONAL_LINES, BIREFNET_LINES):
            for expected_line in group:
                self.assertIn(expected_line, lines)
        self.assertEqual(len(lines), len(expected))
        self.assertEqual(set(lines), expected)

    def test_no_duplicate_or_loose_av_pin(self):
        # ENV-3：av 只许一条范围声明行，值须与决策者裁定区间一致。
        av_lines = [ln for ln in _requirement_lines()
                    if ln.lower().startswith("av") and not ln.lower().startswith("avatar")]
        self.assertEqual(av_lines, ["av>=17.0.0,<20.0.0"])


class RuntimeVersionCrossCheckTests(unittest.TestCase):
    def _installed_version(self, dist_name):
        try:
            return importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            self.skipTest(f"{dist_name} not installed in this environment")

    def test_runtime_av_at_or_above_upstream_floor(self):
        # ENV-2 (b) / ENV-3：宿主已把 python_embeded 的 av 从 14.4.0
        # 升至 19.1.0（上游 comfy_api.latest 需要 av>=17.0.0 的
        # ColorPrimaries）；ENV-3 决策者裁定 requirements.txt 的 av
        # 放宽为 av>=17.0.0,<20.0.0。运行时交叉断言守同一区间：
        # 防静默降回 14.x 与未复验的 20+ 替换。
        parts = []
        for chunk in self._installed_version("av").split(".")[:3]:
            digits = "".join(ch for ch in chunk if ch.isdigit())
            parts.append(int(digits) if digits else 0)
        version = tuple(parts + [0] * (3 - len(parts)))
        self.assertGreaterEqual(version, (17, 0, 0))
        self.assertLess(version, (20, 0, 0))

    def test_runtime_imageio_ffmpeg_matches_pin(self):
        self.assertEqual(self._installed_version("imageio-ffmpeg"), "0.5.1")

    def test_runtime_imagehash_at_or_above_floor(self):
        # DEP-LIST：核心层 imagehash 下限 4.3.2（缺包时 skipTest）。
        parts = []
        for chunk in self._installed_version("ImageHash").split(".")[:3]:
            digits = "".join(ch for ch in chunk if ch.isdigit())
            parts.append(int(digits) if digits else 0)
        version = tuple(parts + [0] * (3 - len(parts)))
        self.assertGreaterEqual(version, (4, 3, 2))

    def test_runtime_ultralytics_at_or_above_floor(self):
        # 收口：分割层 ultralytics 下限取本机实装 8.3.167（四模块导入面
        # 实测全通；8.4.24 上调后 python_embeded 实装低于地板）。缺包时 skipTest。
        parts = []
        for chunk in self._installed_version("ultralytics").split(".")[:3]:
            digits = "".join(ch for ch in chunk if ch.isdigit())
            parts.append(int(digits) if digits else 0)
        version = tuple(parts + [0] * (3 - len(parts)))
        self.assertGreaterEqual(version, (8, 3, 167))


if __name__ == "__main__":
    unittest.main()
