"""SP-1：Image Saver 后端可插拔收敛验收。

覆盖判定件 ``.collab/architect/sp0-ruling.md`` §7 验收门：
PyAV 旁路往返（png 16-bit max_err=0、exr half 按 float16 舍入界）、
PyAV 失败直抛、FFMPEG 回退删除（首因直抛、无第二次 imwrite、无残留）、
avif 无 duration + speed 钳制、放行集扩门与排除格式断言、
quality_applied 声明与 params_hash 不含 dtype 的缓存隔离。

导入惯例同 ``tests/test_image_saver_exr.py``：从 ComfyUI 根用 embedded
python 以全限定模块名加载；每个用例以 ``TemporaryDirectory`` 作 base_dir，
setUp/tearDown 调用 ``ImageSaver.clear_class_cache()``。
"""

import importlib
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import imageio.v3 as iio
import numpy as np
import torch

image_saver = importlib.import_module(
    "custom_nodes.ComfyUI_Hjh_nodes.utils.image_saver")

ImageSaver = image_saver.ImageSaver
FormatInfo = image_saver.FormatInfo


def _png_ihdr(path):
    """解析 PNG IHDR：返回 (width, height, bit_depth, color_type)。"""
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG file"
    return struct.unpack(">IIBB", data[16:26])


def _decode_pyav(path, frame_fmt):
    """经 PyAV demux 解码单帧，返回指定像素格式的 ndarray。"""
    import av
    container = av.open(str(path))
    try:
        frame = next(container.decode(video=0))
        return frame.to_ndarray(format=frame_fmt)
    finally:
        container.close()


def _parse_exr_channel_types(path):
    """手工解析 EXR 头，返回通道 pixel type 列表（1=half, 2=float）。"""
    data = Path(path).read_bytes()
    offset = 8
    channel_types = []
    while True:
        end = data.index(b"\x00", offset)
        name = data[offset:end].decode("ascii")
        offset = end + 1
        if name == "":
            break
        end = data.index(b"\x00", offset)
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
    return channel_types


class TestPyavRoundtrip(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base_dir = self._tmp.name
        ImageSaver.clear_class_cache()

    def tearDown(self):
        ImageSaver.clear_class_cache()
        self._tmp.cleanup()

    def _saver(self):
        return ImageSaver(base_dir=self.base_dir)

    def _save(self, image, **overrides):
        cfg = {"format": "png", "quality": 0.85, "need_hdr": False,
               "keep_alpha": True, "filename_prefix": "pyavtest"}
        cfg.update(overrides)
        return self._saver().save(image, cfg)

    # ===== PNG 16-bit → pyav =====
    def test_png16_rgb_roundtrip_max_err_zero(self):
        rng = np.random.default_rng(42)
        arr = rng.integers(0, 65536, size=(1, 8, 10, 3), dtype=np.uint16)
        result = self._save(torch.from_numpy(arr))
        self.assertEqual(len(result.saved_paths), 1)
        path = result.saved_paths[0]
        # IHDR：位深 16、color type 2（真彩色）
        self.assertEqual(_png_ihdr(path)[2:], (16, 2))
        decoded = _decode_pyav(path, "rgb48le")
        self.assertEqual(decoded.shape, arr.shape[1:])
        self.assertEqual(decoded.dtype, np.uint16)
        self.assertEqual(
            np.abs(decoded.astype(np.int32) - arr[0].astype(np.int32)).max(), 0)

    def test_png16_gray_and_rgba_roundtrip(self):
        rng = np.random.default_rng(7)
        for channels, frame_fmt, color_type in (
                (1, "gray16le", 0), (4, "rgba64le", 6)):
            with self.subTest(channels=channels):
                ImageSaver.clear_class_cache()
                arr = rng.integers(0, 65536, size=(1, 6, 9, channels),
                                   dtype=np.uint16)
                # keep_alpha=False：绕过既有 alpha 合成压平，4 通道直通 pyav。
                result = self._save(torch.from_numpy(arr), keep_alpha=False)
                path = result.saved_paths[0]
                self.assertEqual(_png_ihdr(path)[2:], (16, color_type))
                decoded = _decode_pyav(path, frame_fmt).reshape(arr.shape[1:])
                self.assertEqual(decoded.dtype, np.uint16)
                self.assertEqual(
                    np.abs(decoded.astype(np.int32)
                           - arr[0].astype(np.int32)).max(), 0)

    def test_png8_stays_imageio(self):
        info = ImageSaver.get_format_info("png")
        self.assertEqual(info.backend, "imageio")
        self.assertEqual(ImageSaver._resolve_backend(info, np.uint8), "imageio")
        self.assertEqual(ImageSaver._resolve_backend(info, np.uint16), "pyav")
        arr = np.zeros((1, 6, 6, 3), dtype=np.uint8)
        arr[..., 0] = np.linspace(0, 255, 6, dtype=np.uint8)[None, :]
        result = self._save(torch.from_numpy(arr))
        back = iio.imread(result.saved_paths[0])
        self.assertEqual(back.dtype, np.uint8)
        self.assertEqual(back.shape, (6, 6, 3))

    def test_png_same_format_dtype_no_cache_cross_talk(self):
        # params_hash 不含 dtype：同 format 连续存 8-bit 与 16-bit，
        # pyav 参数现算不串味。
        arr8 = np.full((1, 5, 5, 3), 128, dtype=np.uint8)
        r8 = self._save(torch.from_numpy(arr8))
        self.assertEqual(iio.imread(r8.saved_paths[0]).dtype, np.uint8)
        arr16 = np.full((1, 5, 5, 3), 32768, dtype=np.uint16)
        r16 = self._save(torch.from_numpy(arr16))
        self.assertEqual(_png_ihdr(r16.saved_paths[0])[2], 16)
        self.assertEqual(_decode_pyav(r16.saved_paths[0], "rgb48le").dtype,
                         np.uint16)

    # ===== EXR half → pyav =====
    def test_exr_float16_routes_pyav_half_within_rounding_bound(self):
        arr = np.zeros((1, 8, 8, 3), dtype=np.float16)
        arr[..., 0] = np.linspace(0.0, 4.0, 8, dtype=np.float16)[None, :]
        arr[..., 1] = np.float16(1.5)
        arr[..., 2] = np.float16(0.25)
        result = self._save(arr, format="exr")
        path = result.saved_paths[0]
        # 头通道 type==1（half），证明走了 PyAV half 档而非 FreeImage float
        self.assertTrue(all(t == 1 for t in _parse_exr_channel_types(path)))
        back = iio.imread(path)
        self.assertGreater(back.max(), 1.0)
        # 误差界按 float16 舍入声明：相对误差 ≤ 2^-11（half 尾数 10 位）。
        rel = np.abs(back.astype(np.float32) - arr[0].astype(np.float32)) \
            / np.maximum(np.abs(arr[0].astype(np.float32)), 1e-30)
        self.assertLessEqual(rel.max(), 2.0 ** -11)
        self.assertFalse(result.quality_applied)
        self.assertEqual(result.effective_params.get("backend"), "pyav")

    def test_exr_float32_stays_imageio_flags(self):
        arr = np.zeros((1, 8, 8, 3), dtype=np.float32)
        arr[..., 0] = np.linspace(0.0, 4.0, 8)[None, :]
        result = self._save(torch.from_numpy(arr), format="exr", quality=0.85)
        back = iio.imread(result.saved_paths[0])
        self.assertLessEqual(np.abs(back - arr[0]).max(), 1e-6)
        self.assertTrue(result.quality_applied)
        self.assertEqual(result.effective_params.get("effective_flags"), 9)

    # ===== PyAV 失败直抛（无回退）=====
    def test_pyav_failure_propagates_first_cause_no_fallback(self):
        arr = np.full((1, 4, 4, 3), 1000, dtype=np.uint16)
        boom = RuntimeError("codec boom")
        with mock.patch("av.CodecContext.create", side_effect=boom):
            with self.assertRaisesRegex(RuntimeError, "^codec boom$"):
                self._save(torch.from_numpy(arr))
        # 无残留文件（atomic_write 异常删件）
        self.assertEqual(list(Path(self.base_dir).rglob("*.png")), [])

    # ===== FFMPEG 回退删除：首因直抛、无二次调用 =====
    def _assert_first_cause_only(self, image, cfg_overrides, call_kwargs_check):
        calls = []

        def fake_imwrite(*args, **kwargs):
            calls.append((args, kwargs))
            raise RuntimeError("first cause")

        with mock.patch.object(image_saver.iio, "imwrite",
                               side_effect=fake_imwrite):
            with self.assertRaisesRegex(RuntimeError, "^first cause$"):
                self._save(image, **cfg_overrides)
        self.assertEqual(len(calls), 1, "回退已废除：不得有第二次 imwrite")
        if call_kwargs_check is not None:
            call_kwargs_check(calls[0][1])
        return calls

    def test_video_path_no_ffmpeg_fallback(self):
        arr = np.zeros((1, 6, 6, 3), dtype=np.uint8)
        self._assert_first_cause_only(
            torch.from_numpy(arr),
            {"format": "mkv:vp9"},
            lambda kw: self.assertIn("output_params", kw))
        self.assertEqual(list(Path(self.base_dir).rglob("*.mkv")), [])

    def test_image_path_no_second_call(self):
        arr = np.zeros((1, 6, 6, 3), dtype=np.uint8)
        self._assert_first_cause_only(
            torch.from_numpy(arr), {"format": "png"}, None)
        self.assertEqual(list(Path(self.base_dir).rglob("*.png")), [])


class TestAvifRouting(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base_dir = self._tmp.name
        ImageSaver.clear_class_cache()

    def tearDown(self):
        ImageSaver.clear_class_cache()
        self._tmp.cleanup()

    def _params(self, q):
        saver = ImageSaver(base_dir=self.base_dir)
        arr = np.zeros((1, 6, 6, 3), dtype=np.uint8)
        saver.build_task(torch.from_numpy(arr), {
            "format": "avif", "quality": q, "need_hdr": False,
            "keep_alpha": True, "filename_prefix": "aviftest"})
        return saver.get_params()

    def test_avif_not_sequence_no_duration(self):
        self.assertNotIn("avif", image_saver.SEQUENCE_IMAGE)
        params = self._params(0.85)
        self.assertNotIn("duration", params)
        self.assertNotIn("loop", params)
        self.assertIn("quality", params)
        self.assertIn("speed", params)

    def test_avif_speed_clamp_boundaries(self):
        self.assertEqual(self._params(0.0)["speed"], 10)
        self.assertEqual(self._params(1.0)["speed"], 0)
        for q in (0.0, 0.34, 0.5, 0.67, 1.0):
            with self.subTest(quality=q):
                ImageSaver.clear_class_cache()
                speed = self._params(q)["speed"]
                self.assertGreaterEqual(speed, 0)
                self.assertLessEqual(speed, 10)

    def test_avif_write_ftyp_header(self):
        saver = ImageSaver(base_dir=self.base_dir)
        arr = np.full((1, 6, 6, 3), 128, dtype=np.uint8)
        result = saver.save(torch.from_numpy(arr), {
            "format": "avif", "quality": 0.85, "need_hdr": False,
            "keep_alpha": True, "filename_prefix": "avifhdr"})
        data = Path(result.saved_paths[0]).read_bytes()
        # box size(4B) + 'ftyp' + brand 'avif'
        self.assertEqual(data[4:8], b"ftyp")
        self.assertEqual(data[8:12], b"avif")


class TestAllowlistAndQualityDeclaration(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base_dir = self._tmp.name
        ImageSaver.clear_class_cache()

    def tearDown(self):
        ImageSaver.clear_class_cache()
        self._tmp.cleanup()

    def _save(self, image, **overrides):
        cfg = {"format": "png", "quality": 0.85, "need_hdr": False,
               "keep_alpha": True, "filename_prefix": "decltest"}
        cfg.update(overrides)
        return ImageSaver(base_dir=self.base_dir).save(image, cfg)

    def test_jpeg_quality_applied_with_effective_echo(self):
        arr = np.zeros((1, 6, 6, 3), dtype=np.uint8)
        arr[..., 0] = np.linspace(0, 255, 6, dtype=np.uint8)[None, :]
        result = self._save(torch.from_numpy(arr), format="jpg", quality=0.85)
        self.assertTrue(result.quality_applied)
        self.assertEqual(result.effective_params.get("effective_quality"),
                         int(10 + 0.85 * 85))
        self.assertEqual(result.effective_params.get("quality_tier"), "max")

    def test_png16_pyav_quality_not_applied(self):
        arr = np.full((1, 4, 4, 3), 1000, dtype=np.uint16)
        result = self._save(torch.from_numpy(arr), format="png")
        self.assertFalse(result.quality_applied)
        self.assertEqual(result.effective_params.get("backend"), "pyav")
        self.assertEqual(
            result.effective_params.get("effective_pixel_format"), "rgb48be")

    def test_excluded_formats_rejected(self):
        # heif/heic 与 hdr/pfm 均不为小众/有损格式引入后端或可选依赖。
        for fmt in ("heif", "heic", "hdr", "pfm"):
            with self.subTest(fmt=fmt):
                with self.assertRaisesRegex(ValueError, "Unsupported format"):
                    ImageSaver.get_format_info(fmt)

    def test_pyav_specs_no_scale_and_no_exr_float_rows(self):
        # SP-1-YELLOW 黄 2 钉死：scale 从未被消费、exr float 行经
        # _resolve_backend 不可达，均已清理，不得回潮。
        for key, spec in image_saver._PYAV_SPECS.items():
            self.assertNotIn("scale", spec, key)
        self.assertFalse(
            any(precision == "float"
                for (_container, precision, _channels)
                in image_saver._PYAV_SPECS))
        self.assertEqual(len(image_saver._PYAV_SPECS), 6)

class TestBackendSingleSourceOfTruth(unittest.TestCase):
    """SP-1-YELLOW 黄 3（方案 b）：后端分流单一真源为 write() 按批次
    dtype 现判；get_params 不携带 backend，也不做局部精度替换。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base_dir = self._tmp.name
        ImageSaver.clear_class_cache()

    def tearDown(self):
        ImageSaver.clear_class_cache()
        self._tmp.cleanup()

    def test_get_params_carries_no_backend_resolve_table_is_truth(self):
        saver = ImageSaver(base_dir=self.base_dir)
        arr16 = np.full((1, 6, 6, 3), 1000, dtype=np.uint16)
        saver.build_task(torch.from_numpy(arr16), {
            "format": "png", "quality": 0.85, "need_hdr": False,
            "keep_alpha": True, "filename_prefix": "backendtruth"})
        params = saver.get_params()
        self.assertNotIn("backend", params)
        self.assertIn("compress_level", params)
        png_info = ImageSaver.get_format_info("png")
        self.assertEqual(ImageSaver._resolve_backend(png_info, np.uint16),
                         "pyav")
        self.assertEqual(ImageSaver._resolve_backend(png_info, np.uint8),
                         "imageio")
        exr_info = ImageSaver.get_format_info("exr")
        self.assertEqual(ImageSaver._resolve_backend(exr_info, np.float16),
                         "pyav")
        self.assertEqual(ImageSaver._resolve_backend(exr_info, np.float32),
                         "imageio")

    def test_same_format_write_decides_per_batch_dtype(self):
        # 同 format（png）连续写 uint16 / uint8：params 缓存共享，
        # 写出深度仍按各自批次 dtype 分流——证明分流在 write() 而非
        # get_params 的一次性判定。
        saver = ImageSaver(base_dir=self.base_dir)
        cfg = {"format": "png", "quality": 0.85, "need_hdr": False,
               "keep_alpha": True, "filename_prefix": "batchtruth"}
        r16 = saver.save(torch.from_numpy(
            np.full((1, 5, 5, 3), 32768, dtype=np.uint16)), cfg)
        self.assertEqual(_png_ihdr(r16.saved_paths[0])[2], 16)
        r8 = saver.save(torch.from_numpy(
            np.full((1, 5, 5, 3), 128, dtype=np.uint8)), cfg)
        self.assertEqual(iio.imread(r8.saved_paths[0]).dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
