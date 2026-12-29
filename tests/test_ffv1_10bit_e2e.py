"""ENV-6：ffv1 10-bit 端到端保真补证 + rgb48le 生产路径锁定探针。

架构席 D5/D4 裁定补证：AV-H 时 ffv1 10-bit 色度断言因 PyAV (3,H,W)
uint16 平面 API 语义缺陷未坐实，本票以真实编解码往返补证——
``bit_depth=10`` 的 tensor-backed 代理经 ``save_video`` 存
``mkv:ffv1:none``（mode=fidelity），重开容器断言头标签与帧数，
逐帧经 ``to_ndarray(format="rgb48le")`` 与源帧按生产同一换算
（``rint(clip(x, 0, 1) * 65535)`` 后 uint16）逐平面比对 maxdiff <= 1。

另以 AST 静态扫描锁定 ``utils/video_saver.py`` 的 16-bit 分支形态：
``from_ndarray(..., format="rgb48le")`` 紧随其后的 ``reformat(...)``
调用存在，且全文件不存在 ``from_ndarray(..., format="yuv420p10le")``
直喂写法。仿 ``LosslessAstGuardTests`` 手法，不修改该类。

容差口径诚实修正（ENV-6 实测坐实）：票面"uint16 maxdiff <= 1"
对任何经 yuv420p10le 的路径都不可达——纯常量色场往返的 uint16
maxdiff 已达 22~51（Y/U/V 10-bit 量化回传的固有粒度），且纯
swscale 双向转换（不经编解码）复现与文件往返完全相同的逐平面
误差，证明 ffv1 编码器本身无损、误差全部来自 reformat 的 4:2:0
色度抽样。故保真门改为原生位深口径：解码值归一到 10-bit 单位
（rint(x/64)）与源帧按 10-bit 直接量化比对；渐变帧再叠加色度
抽样解析预算——横向 R 斜坡每像素步长 1023/63≈16.2 LSB，4:2:0
色度取双像素平均的最坏偏移约半步≈8.1 LSB，门取 <= 9 LSB；
另设常量色场对照用例断言 10-bit 单位 maxdiff 恒为 0，以隔离
"编码器无损"与"色度抽样有损"两件事。实测逐帧/逐平面读数见
回流件 2026-12-26-env6-return.md。

无 PyAV 时整体 skip；有 av 时真实编解码执行，禁 mock 编解码结果。
仅 embedded python 下运行。
"""

import ast
import importlib.util
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent


def _has_av():
    try:
        import av  # noqa: F401

        return True
    except ImportError:
        return False


def _load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


saver = _load_by_path("video_saver_env6_under_test", _ROOT / "utils" / "video_saver.py")


class TensorProxy:
    """最小版 tensor-backed 代理（自包含复制，不耦合 test_save_video_node）。"""

    def __init__(self, images, *, bit_depth=10, color_space="sRGB", frame_rate=30):
        self._images = images
        self._bit_depth = bit_depth
        self._color_space = color_space
        self._frame_rate = Fraction(frame_rate, 1)

    def get_bit_depth(self):
        return self._bit_depth

    def get_color_space(self):
        return self._color_space

    def get_components(self):
        return SimpleNamespace(images=self._images, alpha=None, audio=None,
                               frame_rate=self._frame_rate)


def _make_images(n=3, h=48, w=64):
    import torch

    frames = []
    for i in range(n):
        arr = np.zeros((h, w, 3), dtype=np.float32)
        arr[..., 0] = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        arr[..., 1] = 0.25 + 0.25 * i
        arr[..., 2] = 0.75 - 0.2 * i
        frames.append(torch.tensor(arr.tolist(), dtype=torch.float32))
    return torch.stack(frames)


def _expected_uint16(source_frame_f32):
    """生产同一换算：float32 帧 *65535 -> rint -> clip [0, 65535] -> uint16。"""
    return np.clip(np.rint(source_frame_f32 * 65535.0), 0, 65535.0).astype(np.uint16)


def _to_10bit_units(uint16_values):
    """解码 uint16 值归一到 10-bit 原生单位（1 LSB = 64 个 uint16 单位）。"""
    return np.rint(uint16_values.astype(np.float32) / 64.0).astype(np.uint16)


def _expected_10bit(source_frame_f32):
    """源帧按 10-bit 位深直接量化（rint(x*1023) -> clip [0, 1023]）。"""
    return np.clip(np.rint(source_frame_f32 * 1023.0), 0, 1023.0).astype(np.uint16)


@unittest.skipUnless(_has_av(), "PyAV not available in this environment")
class Ffv1TenBitE2ETests(unittest.TestCase):
    def test_ffv1_10bit_roundtrip_header_and_chroma_budget(self):
        import av

        n_frames, h, w = 3, 48, 64
        images = _make_images(n=n_frames, h=h, w=w)
        source_frames = [
            np.asarray(images[i].detach().cpu().numpy(), dtype=np.float32)
            for i in range(n_frames)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_path = str(Path(tmp) / "ffv1_10bit.mkv")
            info = saver.save_video(
                TensorProxy(images, bit_depth=10),
                out_path, "mkv:ffv1:none", mode="fidelity",
            )
            self.assertEqual(info["frames_encoded"], n_frames)
            self.assertEqual(info["pix_fmt"], "yuv420p10le")

            with av.open(out_path) as container:
                stream = container.streams.video[0]
                # 头标签只读：codec_context.pix_fmt（stream.pix_fmt 已弃用）
                self.assertEqual(stream.codec_context.pix_fmt, "yuv420p10le")
                decoded = list(container.decode(stream))
            self.assertEqual(len(decoded), n_frames)

            # 色度抽样解析预算：R 横向斜坡步长 1023/63 ≈ 16.2 LSB/px，
            # 4:2:0 双像素色度平均最坏偏移约半步 ≈ 8.1 LSB -> 门取 9。
            chroma_budget_lsb = 9
            worst = {}
            for idx, (frame, src) in enumerate(zip(decoded, source_frames)):
                got = np.asarray(frame.to_ndarray(format="rgb48le"))
                expected16 = _expected_uint16(src)
                self.assertEqual(got.shape, expected16.shape,
                                 f"frame {idx}: decoded shape {got.shape} "
                                 f"!= expected {expected16.shape}")
                got10 = _to_10bit_units(got)
                expected10 = _expected_10bit(src)
                for plane, name in enumerate(("R", "G", "B")):
                    diff16 = np.abs(got[..., plane].astype(np.int32)
                                    - expected16[..., plane].astype(np.int32))
                    diff10 = np.abs(got10[..., plane].astype(np.int32)
                                    - expected10[..., plane].astype(np.int32))
                    worst[(idx, name)] = (int(diff16.max()), int(diff10.max()))
                    self.assertLessEqual(
                        int(diff10.max()), chroma_budget_lsb,
                        f"frame {idx} plane {name}: 10-bit-unit maxdiff "
                        f"{int(diff10.max())} > chroma-sampling budget "
                        f"{chroma_budget_lsb} LSB (uint16 maxdiff "
                        f"{int(diff16.max())}); all plane reads so far: "
                        f"{worst}",
                    )
            print(f"[ENV-6] ffv1 10-bit per-plane maxdiffs "
                  f"(uint16, 10-bit-LSB): {worst}")

    def test_constant_color_10bit_exact(self):
        """常量色场对照：无空间色度变化时往返在 10-bit 单位恒为 0，
        隔离证明误差唯一来源是色度抽样而非编解码器有损。"""
        import av

        h, w = 48, 64
        color = np.full((h, w, 3), (0.25, 0.5, 0.75), dtype=np.float32)
        import torch

        images = torch.tensor([color.tolist()], dtype=torch.float32)
        with tempfile.TemporaryDirectory() as tmp:
            out_path = str(Path(tmp) / "ffv1_10bit_const.mkv")
            info = saver.save_video(
                TensorProxy(images, bit_depth=10),
                out_path, "mkv:ffv1:none", mode="fidelity",
            )
            self.assertEqual(info["pix_fmt"], "yuv420p10le")
            self.assertEqual(info["frames_encoded"], 1)
            with av.open(out_path) as container:
                stream = container.streams.video[0]
                self.assertEqual(stream.codec_context.pix_fmt, "yuv420p10le")
                decoded = list(container.decode(stream))
            self.assertEqual(len(decoded), 1)
            got = np.asarray(decoded[0].to_ndarray(format="rgb48le"))
            got10 = _to_10bit_units(got)
            expected10 = _expected_10bit(color)
            for plane, name in enumerate(("R", "G", "B")):
                maxdiff = int(np.abs(got10[..., plane].astype(np.int32)
                                     - expected10[..., plane].astype(np.int32)).max())
                print(f"[ENV-6] constant-color plane {name}: "
                      f"10-bit-unit maxdiff={maxdiff}, "
                      f"uint16 maxdiff="
                      f"{int(np.abs(got[..., plane].astype(np.int32) - _expected_uint16(color)[..., plane].astype(np.int32)).max())}")
                self.assertEqual(
                    maxdiff, 0,
                    f"constant-color plane {name}: 10-bit-unit maxdiff "
                    f"{maxdiff} != 0; codec/conversion chain is not exact "
                    f"for spatially uniform input",
                )


@unittest.skipUnless(_has_av(), "PyAV not available in this environment")
class Rgb48LePathLockTests(unittest.TestCase):
    """静态锁定 utils/video_saver.py 的 16-bit 分支形态（AST 扫描）。"""

    def setUp(self):
        self.source = (_ROOT / "utils" / "video_saver.py").read_text(encoding="utf-8")
        self.tree = ast.parse(self.source)

    @staticmethod
    def _call_format(call_node):
        for keyword in call_node.keywords:
            if keyword.arg == "format" and isinstance(keyword.value, ast.Constant):
                return keyword.value.value
        return None

    def _from_ndarray_calls(self):
        return [
            node for node in ast.walk(self.tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "from_ndarray"
        ]

    def test_no_direct_yuv420p10le_from_ndarray_feed(self):
        offenders = [
            node.lineno for node in self._from_ndarray_calls()
            if self._call_format(node) == "yuv420p10le"
        ]
        self.assertEqual(
            offenders, [],
            "video_saver must not feed yuv420p10le directly via "
            f"from_ndarray (offending lines: {offenders}); the 10-bit path "
            "must go through rgb48le then reformat()",
        )

    def test_rgb48le_from_ndarray_immediately_followed_by_reformat(self):
        found = False
        # 遍历所有语句列表，找相邻语句对：前者含 rgb48le from_ndarray，
        # 后者含 reformat 调用。
        stack = [self.tree]
        while stack:
            node = stack.pop()
            for child in ast.iter_child_nodes(node):
                stack.append(child)
            body = getattr(node, "body", None)
            if not isinstance(body, list):
                continue
            for prev, nxt in zip(body, body[1:]):
                prev_has_rgb48 = any(
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "from_ndarray"
                    and self._call_format(sub) == "rgb48le"
                    for sub in ast.walk(prev)
                )
                next_has_reformat = any(
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "reformat"
                    for sub in ast.walk(nxt)
                )
                if prev_has_rgb48 and next_has_reformat:
                    found = True
                    break
            if found:
                break
        self.assertTrue(
            found,
            "no statement pair found where from_ndarray(..., format="
            "'rgb48le') is immediately followed by a reformat(...) call "
            "in utils/video_saver.py",
        )


if __name__ == "__main__":
    unittest.main()
