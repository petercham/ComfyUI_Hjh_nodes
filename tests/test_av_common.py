"""av_common 公共件单测（SP-2-A）。

覆盖票 §五.2 + 审计关口判词 §7 必改点的可执行化：
- layout：1–8 命中 8 例 + 非法值 0、9 各两版全文逐字断言（共 12 条）；
- tensor_to_numpy_float32：torch 成功路径、``.numpy()`` 抛 RuntimeError 与
  抛其他 Exception 两例兜底、ndarray 直通与 contiguous 化；
- import_av：同实例缓存单例、三 purpose 缺失文案全文逐字（含 from exc 链）；
- 常量 AUDIO_CHUNK_SAMPLES == 4096；
- 有限性门 dtype 保真回归：float64 有限大值 1e40 按原生 dtype 判定放行，
  强制 float32 则溢出 inf 误报（video_saver 有限性门不走统一 helper 的依据）；
- 惰性：直载模块后 ``'av' not in sys.modules``；五文件直载冒烟。

沿用现有 sys.modules 注入 + 文件路径加载模式，避免拉起父包。
仅在装有 PyAV + torch 的 embedded python 下完整运行。
"""

import contextlib
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - 环境无 torch 时跳过 torch 例
    torch = None

sys.modules.setdefault(
    "folder_paths",
    SimpleNamespace(
        get_annotated_filepath=lambda name, default_dir=None: name,
        get_full_path=lambda folder_name, filename=None: filename if filename is not None else folder_name,
    ),
)

_ROOT = Path(__file__).resolve().parent.parent


def _load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ac = _load_by_path("av_common_under_test", _ROOT / "utils" / "av_common.py")

_EXPECTED_LAYOUTS = {
    1: "mono", 2: "stereo", 3: "2.1", 4: "quad",
    5: "5.0", 6: "5.1", 7: "6.1", 8: "7.1",
}
_LAYOUT_LIST_STR = "[1, 2, 3, 4, 5, 6, 7, 8]"


class LayoutTests(unittest.TestCase):
    def test_layout_table_single_source(self):
        self.assertEqual(ac.LAYOUT_BY_CHANNELS, _EXPECTED_LAYOUTS)

    def test_hits_1_to_8_both_variants(self):
        # 8 例命中（audio 默认 + video 变体查表结果一致）。
        for channels, expected in _EXPECTED_LAYOUTS.items():
            with self.subTest(channels=channels):
                self.assertEqual(ac.layout_for_channels(channels), expected)
                self.assertEqual(
                    ac.layout_for_channels(channels, variant="video"), expected)

    def test_audio_variant_error_text_verbatim(self):
        # audio 版：{channels} 形式 + v1 supports 1-8 channels 段。
        for bad in (0, 9):
            with self.subTest(channels=bad):
                with self.assertRaises(ValueError) as ctx:
                    ac.layout_for_channels(bad)
                self.assertEqual(
                    str(ctx.exception),
                    f"unsupported channel count {bad}; v1 supports 1-8 "
                    f"channels (layouts {_LAYOUT_LIST_STR})")

    def test_video_variant_error_text_verbatim(self):
        # video 版：{channels!r} 形式 + for lossless audio 段、无 v1 段。
        for bad in (0, 9):
            with self.subTest(channels=bad):
                with self.assertRaises(ValueError) as ctx:
                    ac.layout_for_channels(bad, variant="video")
                self.assertEqual(
                    str(ctx.exception),
                    f"unsupported channel count {bad!r} for lossless audio "
                    f"(layouts {_LAYOUT_LIST_STR})")


class FakeTensor:
    """torch-like 替身：detach().cpu() -> 自身；.numpy() 可注入异常。"""

    def __init__(self, data, *, numpy_exc=None):
        self._data = data
        self._numpy_exc = numpy_exc

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        if self._numpy_exc is not None:
            raise self._numpy_exc
        return np.array(self._data, dtype=np.float32)

    def tolist(self):
        return self._data


class TensorToNumpyFloat32Tests(unittest.TestCase):
    def test_torch_success_path_real_tensor(self):
        if torch is None:
            self.skipTest("torch not available")
        src = torch.tensor([[0.25, -0.5], [1.5, 2.0]], dtype=torch.float64)
        out = ac.tensor_to_numpy_float32(src)
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(
            out, np.array([[0.25, -0.5], [1.5, 2.0]], dtype=np.float32))

    def test_torch_success_path_fake(self):
        out = ac.tensor_to_numpy_float32(FakeTensor([[0.1, 0.2], [0.3, 0.4]]))
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(
            out, np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32))

    def test_numpy_runtime_error_falls_back_to_tolist(self):
        fake = FakeTensor([[0.125, -0.375]],
                          numpy_exc=RuntimeError("bridge broken"))
        out = ac.tensor_to_numpy_float32(fake)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out, np.array([[0.125, -0.375]],
                                                    dtype=np.float32))

    def test_numpy_other_exception_falls_back_to_tolist(self):
        # R1 扩宽：非 RuntimeError 的桥接异常同样退 tolist 兜底。
        fake = FakeTensor([[1.5, 2.5]],
                          numpy_exc=ValueError("not a runtime error"))
        out = ac.tensor_to_numpy_float32(fake)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out, np.array([[1.5, 2.5]],
                                                    dtype=np.float32))

    def test_ndarray_passthrough_and_contiguous(self):
        base = np.arange(12, dtype=np.float64).reshape(3, 4)
        out = ac.tensor_to_numpy_float32(base[::2])  # 非连续切片
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(out.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(
            out, np.array([[0, 1, 2, 3], [8, 9, 10, 11]], dtype=np.float32))

    def test_list_input(self):
        out = ac.tensor_to_numpy_float32([[0.5], [-0.25]])
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out, np.array([[0.5], [-0.25]],
                                                    dtype=np.float32))


@contextlib.contextmanager
def _block_av_import():
    """屏蔽 ``import av``：sys.modules['av'] = None 使其抛 ImportError。"""
    sentinel = object()
    old = sys.modules.get("av", sentinel)
    sys.modules["av"] = None
    try:
        yield
    finally:
        if old is sentinel:
            sys.modules.pop("av", None)
        else:
            sys.modules["av"] = old


class ImportAvTests(unittest.TestCase):
    def test_cache_singleton_within_one_loaded_instance(self):
        # 单例口径限定在单次直载的同一模块实例内（必改点 4）。
        mod = _load_by_path("av_common_cache_probe", _ROOT / "utils" / "av_common.py")
        try:
            mod._av_module = None
            first = mod.import_av("audio decoding")
            second = mod.import_av("video probing")
            self.assertIs(first, second)
            self.assertEqual(first.__name__, "av")
        finally:
            mod._av_module = None

    def test_missing_text_verbatim_all_purposes(self):
        # 四 purpose 各断言缺失文案全文逐字相等（含 python_embeded 提示与
        # from exc 链）；缓存须先清空以保证每次都走导入分支。
        # SP-2-B 新增 "video codec probing"（video_codecs 薄包装经原语导入）。
        for purpose in ("audio codec probing", "audio decoding",
                        "video probing", "video codec probing"):
            with self.subTest(purpose=purpose), _block_av_import():
                ac._av_module = None
                with self.assertRaises(ImportError) as ctx:
                    ac.import_av(purpose)
                self.assertEqual(
                    str(ctx.exception),
                    "PyAV (av) is required for "
                    f"{purpose} but is not installed; install the project's "
                    "embedded environment (python_embeded) that bundles PyAV.")
                self.assertIsInstance(ctx.exception.__cause__, ImportError)
        ac._av_module = None


class ConstantAndLazinessTests(unittest.TestCase):
    def test_audio_chunk_samples_constant(self):
        self.assertEqual(ac.AUDIO_CHUNK_SAMPLES, 4096)

    def test_loading_does_not_import_av(self):
        saved = sys.modules.pop("av", None)
        try:
            _load_by_path("av_common_lazy_probe",
                          _ROOT / "utils" / "av_common.py")
            self.assertNotIn("av", sys.modules)
        finally:
            if saved is not None:
                sys.modules["av"] = saved

    def test_five_migrated_modules_direct_load_smoke(self):
        # 五份 §五.1 测试的 by-path 直载即冒烟；此处对齐断言每个文件
        # 直载后均暴露 av_common 且不拉起父包。
        names = {
            "audio_codecs": "smoke_audio_codecs",
            "audio_loader": "smoke_audio_loader",
            "video_probe": "smoke_video_probe",
            "audio_saver": "smoke_audio_saver",
            "video_saver": "smoke_video_saver",
        }
        loaded = {}
        for filename, name in names.items():
            loaded[name] = _load_by_path(name, _ROOT / "utils" / f"{filename}.py")
        for module in loaded.values():
            self.assertTrue(hasattr(module, "av_common"), module.__name__)
        self.assertEqual(loaded["smoke_audio_codecs"].AUDIO_CHUNK_SAMPLES, 4096)


class FiniteGateDtypeFidelityTests(unittest.TestCase):
    """必改点 1 回归：有限性门按原生 dtype 判定，float64 有限大值放行。

    video_saver 有限性门保留 ``.numpy()`` 原生 dtype / ``tolist()`` 直交
    check_finite 的内联转换而非统一 helper——强制 float32 会把 float64
    有限大值（如 1e40）溢出成 inf 而误报。本组以门站同款转换复核该语义，
    并对照 float32 强制路径确实会误报。
    """

    def _gate_style_convert(self, obj):
        data = obj.detach().cpu() if hasattr(obj, "detach") else obj
        try:
            return data.numpy()
        except Exception:  # noqa: BLE001 - 与 video_saver 门站同款兜底
            return data.tolist()

    def test_float64_large_finite_value_passes_native_dtype_gate(self):
        audio_codecs = _load_by_path(
            "finite_gate_audio_codecs", _ROOT / "utils" / "audio_codecs.py")
        big = np.array([[1e40, -1e40]], dtype=np.float64)
        converted = self._gate_style_convert(big)
        self.assertEqual(np.asarray(converted).dtype, np.float64)
        # 原生 dtype 下有限性门放行，不抛 ValueError。
        audio_codecs.check_finite(converted)

    def test_float32_forcing_would_overflow_to_inf_and_misreport(self):
        audio_codecs = _load_by_path(
            "finite_gate_audio_codecs_2", _ROOT / "utils" / "audio_codecs.py")
        big = np.array([[1e40, -1e40]], dtype=np.float64)
        forced = np.asarray(big, dtype=np.float32)
        self.assertTrue(np.isinf(forced).all())  # 溢出成 inf
        with self.assertRaises(ValueError):
            audio_codecs.check_finite(forced)


if __name__ == "__main__":
    unittest.main()
