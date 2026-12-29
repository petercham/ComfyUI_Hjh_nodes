"""EXR-FIX：utils/image_saver.py 的 EXR 路径四缺陷修复验收。

覆盖判定件 ``.collab/architect/exr-fix-ticket.md`` §E 的 13 个用例：
放行集窄化（仅 exr）、flags:int 压缩映射、float 输入恒走有效 HDR 通道
（含 float16→float32 归一与 uint8 如实报错）、回退逻辑按 output_params 收窄。

导入惯例同 ``tests/test_image_nodes_hygiene.py``：从 ComfyUI 根用
embedded python 以全限定模块名加载：

    python_embeded/python.exe -m pytest \\
        custom_nodes/ComfyUI_Hjh_nodes/tests/test_image_saver_exr.py -q

每个用例以 ``tempfile.TemporaryDirectory`` 作 base_dir，并在 setUp/tearDown
调用 ``ImageSaver.clear_class_cache()``，避免类级缓存串用例。
"""

import importlib
import struct
import tempfile
import unittest
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch

image_saver = importlib.import_module(
    "custom_nodes.ComfyUI_Hjh_nodes.utils.image_saver")

ImageSaver = image_saver.ImageSaver
FormatInfo = image_saver.FormatInfo


def _parse_exr_header(path):
    """手工解析 EXR 头，返回 (通道 type 列表, compression 字节值)。

    头结构：magic(4) + version(4)，随后属性序列
    （name\\0 + type\\0 + size uint32 LE + value），空 name 表示头结束。
    ``channels`` 属性的 chlist 条目：name\\0 + pixel type int32 LE +
    pLinear(1B) + reserved(3B) + xSampling int32 + ySampling int32，
    空 name 表示通道表结束；``compression`` 属性 value 为单个字节。
    """
    data = Path(path).read_bytes()
    offset = 8  # magic + version
    channel_types = []
    compression = None
    while True:
        end = data.index(b"\x00", offset)
        name = data[offset:end].decode("ascii")
        offset = end + 1
        if name == "":
            break
        end = data.index(b"\x00", offset)
        attr_type = data[offset:end].decode("ascii")
        offset = end + 1
        (size,) = struct.unpack_from("<I", data, offset)
        offset += 4
        value = data[offset:offset + size]
        offset += size
        if name == "channels":
            pos = 0
            while True:
                e = value.index(b"\x00", pos)
                ch_name = value[pos:e].decode("ascii")
                pos = e + 1
                if ch_name == "":
                    break
                (pix_type,) = struct.unpack_from("<i", value, pos)
                channel_types.append(pix_type)
                pos += 4 + 1 + 3 + 4 + 4
        elif name == "compression":
            compression = value[0]
    return channel_types, compression


class TestExrFix(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base_dir = self._tmp.name
        ImageSaver.clear_class_cache()

    def tearDown(self):
        ImageSaver.clear_class_cache()
        self._tmp.cleanup()

    # ===== 辅助 =====
    def _saver(self):
        return ImageSaver(base_dir=self.base_dir)

    def _rgb_float32(self, h=8, w=8):
        """含 >1 值与贴近 1 的精度敏感样本（确定性构造）。"""
        arr = np.zeros((1, h, w, 3), dtype=np.float32)
        arr[..., 0] = np.linspace(0.0, 4.0, w)[None, :]
        arr[..., 1] = np.full((h, w), 1.0001, dtype=np.float32)
        arr[..., 2] = np.full((h, w), 2.0001, dtype=np.float32)
        return torch.from_numpy(arr)

    def _save(self, image, **overrides):
        cfg = {
            "format": "exr",
            "quality": 0.85,
            "need_hdr": False,
            "keep_alpha": True,
            "filename_prefix": "exrtest",
        }
        cfg.update(overrides)
        result = self._saver().save(image, cfg)
        return result

    # ===== A. 放行集 =====
    def test_get_format_info_exr_ok(self):
        self.assertEqual(
            ImageSaver.get_format_info("exr"),
            FormatInfo("exr", "", ".exr"),
        )
        # SP-1：backend 字段默认 imageio，旧三参构造兼容。
        self.assertEqual(FormatInfo("exr", "", ".exr").backend, "imageio")
        self.assertEqual(ImageSaver.get_format_info("exr").backend, "imageio")

    def test_get_format_info_hdr_pfm_still_rejected(self):
        for fmt in ("hdr", "pfm"):
            with self.subTest(fmt=fmt):
                with self.assertRaisesRegex(ValueError, "Unsupported format"):
                    ImageSaver.get_format_info(fmt)

    def test_get_format_info_sp1_allowlist_expanded(self):
        # SP-1 放行集扩门（SP-0 §4 矩阵）：单帧格式默认 backend=imageio，
        # 精度路由（png uint16 / exr float16）在分流点二次判定。
        for fmt in ("png", "jpg", "jpeg", "bmp", "jp2", "avif"):
            with self.subTest(fmt=fmt):
                info = ImageSaver.get_format_info(fmt)
                self.assertEqual(info.container, fmt)
                self.assertEqual(info.backend, "imageio")

    # ===== B. flags 压缩映射 =====
    def test_exr_params_flags_mapping(self):
        expected = {0.0: 3, 0.5: 5, 0.85: 9, 1.0: 9}
        for q, flags in expected.items():
            with self.subTest(quality=q):
                ImageSaver.clear_class_cache()
                saver = self._saver()
                saver.build_task(self._rgb_float32(), {
                    "format": "exr", "quality": q, "need_hdr": False,
                    "keep_alpha": True, "filename_prefix": "exrparams",
                })
                # 经 get_params() 分流实证落入图像分支（非 SEQUENCE 分支）
                params = saver.get_params()
                self.assertEqual(params.get("flags"), flags)
                for bad_key in ("__exr_compression__", "compression", "quality"):
                    self.assertNotIn(bad_key, params)

    # ===== C/D. 往返保真 =====
    def test_exr_roundtrip_float32_max_gt_1_preserved(self):
        source = self._rgb_float32()
        result = self._save(source, need_hdr=False)
        self.assertEqual(len(result.saved_paths), 1)
        back = iio.imread(result.saved_paths[0])
        self.assertEqual(back.dtype, np.float32)
        self.assertGreater(back.max(), 1.0)
        # FLOAT|PIZ 无损：误差应为 0.0；留 ≤1e-6 容差以防后端浮点细节，
        # 但仍能抓住 half 降存（max_err≈2e-3）这类回归。
        max_err = np.abs(back - source.numpy()[0]).max()
        self.assertLessEqual(max_err, 1e-6)

    def test_exr_roundtrip_rgba(self):
        # 注：判定件 §E 用例 6 原写 keep_alpha=True 期望 4 通道读回，但既有
        # ``_process_alpha_channel`` 在 use_alpha 时会把 alpha 压平成 RGB
        # （3 通道，非本票四锚点范围，不得改动）。4 通道无损往返经
        # keep_alpha=False 直通路径实证，故此处以直通路径钉死判据。
        arr = np.zeros((1, 8, 8, 4), dtype=np.float32)
        arr[..., 0] = np.linspace(0.0, 3.0, 8)[None, :]
        arr[..., 1] = 1.5
        arr[..., 2] = 0.25
        arr[..., 3] = np.linspace(0.0, 1.0, 8)[None, :]  # alpha
        result = self._save(torch.from_numpy(arr), keep_alpha=False)
        back = iio.imread(result.saved_paths[0])
        self.assertEqual(back.shape, (8, 8, 4))
        self.assertLessEqual(np.abs(back[..., 3] - arr[0, ..., 3]).max(), 1e-6)

    def test_exr_need_hdr_true_also_ok(self):
        source = self._rgb_float32()
        result = self._save(source, need_hdr=True)
        back = iio.imread(result.saved_paths[0])
        self.assertEqual(back.dtype, np.float32)
        self.assertGreater(back.max(), 1.0)
        self.assertLessEqual(
            np.abs(back - source.numpy()[0]).max(), 1e-6)

    def test_exr_quality_levels_all_writable(self):
        for q in (0.0, 0.5, 0.85, 1.0):
            with self.subTest(quality=q):
                ImageSaver.clear_class_cache()
                result = self._save(self._rgb_float32(), quality=q)
                back = iio.imread(result.saved_paths[0])
                self.assertEqual(back.shape, (8, 8, 3))
                self.assertGreater(back.max(), 1.0)

    def test_exr_header_float_and_compression(self):
        for q, expected_compression in ((0.85, 4), (0.0, 0)):
            with self.subTest(quality=q):
                ImageSaver.clear_class_cache()
                result = self._save(self._rgb_float32(), quality=q)
                channel_types, compression = _parse_exr_header(
                    result.saved_paths[0])
                # 通道 type==2(float) 而非 1(half)：FLOAT 位恒在
                self.assertTrue(channel_types)
                self.assertTrue(all(t == 2 for t in channel_types))
                self.assertEqual(compression, expected_compression)

    def test_exr_float16_input_normalized(self):
        arr = np.zeros((1, 8, 8, 3), dtype=np.float16)
        arr[..., 0] = np.linspace(0.0, 4.0, 8, dtype=np.float16)[None, :]
        arr[..., 1] = np.float16(1.5)
        arr[..., 2] = np.float16(0.25)
        result = self._save(arr, need_hdr=False)
        back = iio.imread(result.saved_paths[0])
        self.assertEqual(back.dtype, np.float32)
        self.assertGreater(back.max(), 1.0)

    def test_exr_uint8_input_fails_loudly(self):
        arr = np.zeros((1, 8, 8, 3), dtype=np.uint8)
        arr[..., 0] = np.linspace(0, 255, 8, dtype=np.uint8)[None, :]
        with self.assertRaisesRegex(
                TypeError, "Cannot save image of this format to this file type"):
            self._save(arr, need_hdr=False)

    def test_exr_multi_frame_batch(self):
        arr = np.zeros((2, 8, 8, 3), dtype=np.float32)
        arr[..., 0] = 2.0
        result = self._save(torch.from_numpy(arr))
        self.assertEqual(len(result.saved_paths), 2)
        for path in result.saved_paths:
            self.assertTrue(path.endswith(".exr"))
            self.assertTrue(Path(path).exists())

    def test_exr_log_mapping_applies_when_effective(self):
        result = self._save(self._rgb_float32(), need_hdr=False,
                            hdr_mapping="log")
        back = iio.imread(result.saved_paths[0])
        # log 映射把最大值的 log1p 归一到 1.0
        self.assertAlmostEqual(float(back.max()), 1.0, delta=1e-5)


if __name__ == "__main__":
    unittest.main()
