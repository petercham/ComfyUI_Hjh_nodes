"""P1-②a：``FaceSwapperV2.swap_faces`` batch>1 ``tgt_boxes[0]`` 首图框复用缺陷修复验收。

票面：``.collab/architect/face-swapper-v2-tgtboxes-fix-ticket.md`` §五六门；
审计关口判词：``.collab/audits/v2-tgtboxes-fix-ticket-audit-gate.md`` §7 七条必改点。

口径：
1. 门 1（stub 溯源）：target 侧 ``FaceLandmark.run`` 调用恰 B 次、每次 bbox 等于
   对应 ``tgt_boxes[i]`` 且两两互异、image 为对应单图切片；src 侧恰 1 次；
   桩 landmark 以首框值编码返回值，主循环消费可溯源到本图。
2. 门 2（positioner 双图与遮蔽）：batch=2 两轮走完，第二轮仍消费按图列表
   ``tgt_boxes[1]``；无有效 IoU 时 ``break`` 断言对象为**产出长度**
   （必改点 5），而非 landmark 调用次数（新方案收集在循环前，恒被调 B 次）。
3. 门 3（真实 1k3d68 对拍）：权重缺位显式登记 BLOCKED（必改点 7），
   pkl 补丁仅经测试 fixture monkeypatch 注入，业务代码零落入。
4. 门 4（batch=1 零漂移）：基线于 HEAD ``ce08119`` 施工前现采（必改点 3），
   哈希与样本值随回执附送；本文件 ``_EXPECTED_BATCH1`` 钉死施工前读数。
5. 门 5（grep 门）：``tgt_boxes[0]`` 全文件清零、``tgt_boxes = torch.stack``
   清零、``swap_faces`` 内 ``src_boxes[0]`` 恰剩两处（必改点 6）、
   positioner 块内除改名外无裸 ``tgt_boxes`` 残留。
6. 门 6（全量回归）：分文件 unittest 逐文件运行（见回执），本文件不含。

运行（自 ComfyUI 根用 python_embeded，分文件单进程）::

    ./python_embeded/python.exe -m unittest \\
        custom_nodes.ComfyUI_Hjh_nodes.tests.test_face_swapper_v2_landmark_batch -v
"""

import hashlib
import importlib
import inspect
import pickle
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

_COMFY_ROOT = Path(__file__).resolve().parents[3]
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))

fn = importlib.import_module("custom_nodes.ComfyUI_Hjh_nodes.face_nodes")
predict_face_predict = importlib.import_module(
    "custom_nodes.ComfyUI_Hjh_nodes.predict.face_predict"
)

_BUFFALO_L = _COMFY_ROOT / "models" / "insightface" / "models" / "buffalo_l"
_LMK3D_ONNX = _BUFFALO_L / "1k3d68.onnx"

# ---------------------------------------------------------------------------
# 桩夹具：以图像填充值区分源图 / 各目标图，返回值以首框值编码可溯源
# ---------------------------------------------------------------------------

_H = _W = 200
_SRC_FILL = 0.9
_TARGET_FILLS = [0.1, 0.2, 0.3]

_SRC_BOXES = torch.tensor(
    [[40.0, 40.0, 160.0, 160.0], [60.0, 60.0, 140.0, 140.0]], dtype=torch.float32
)
# 每目标图 (n=2, 4) 框集：首框与源图 S0 高 IoU，第二框互异（单图内编码可区分）。
_TARGET_BOXES = [
    torch.tensor(
        [[42.0, 42.0, 158.0, 158.0], [20.0, 20.0, 80.0, 80.0]], dtype=torch.float32
    ),
    torch.tensor(
        [[44.0, 44.0, 156.0, 156.0], [110.0, 80.0, 190.0, 190.0]], dtype=torch.float32
    ),
    torch.tensor(
        [[50.0, 50.0, 150.0, 150.0], [100.0, 100.0, 180.0, 180.0]], dtype=torch.float32
    ),
]
_FAR_BOXES = torch.tensor(
    [[10.0, 10.0, 30.0, 30.0], [15.0, 15.0, 35.0, 35.0]], dtype=torch.float32
)


def _kps_from_boxes(boxes):
    """由框集确定性派生 (n, 5, 2) kps：角点 + 中心，数值随框值单调可区分。"""
    kps = []
    for x1, y1, x2, y2 in boxes.tolist():
        w, h = x2 - x1, y2 - y1
        kps.append(
            [
                [x1 + 0.1 * w, y1 + 0.1 * h],
                [x2 - 0.1 * w, y1 + 0.1 * h],
                [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
                [x1 + 0.25 * w, y2 - 0.1 * h],
                [x2 - 0.25 * w, y2 - 0.1 * h],
            ]
        )
    return torch.tensor(kps, dtype=torch.float32)


def _landmark_from_boxes(boxes):
    """由框集确定性派生 (n, 68, 3)：三列分别为 x1/y1/x2，首行首列即 x1。"""
    rows = []
    for x1, y1, x2, _y2 in boxes.tolist():
        rows.append(np.tile(np.array([x1, y1, x2], dtype=np.float32), (68, 1)))
    return torch.from_numpy(np.stack(rows, axis=0)) if rows else torch.zeros((0, 68, 3))


def _pose_from_boxes(boxes):
    rows = [
        np.array([x1, y1, x2], dtype=np.float32) for x1, y1, x2, _y2 in boxes.tolist()
    ]
    return torch.from_numpy(np.stack(rows, axis=0)) if rows else torch.zeros((0, 3))


class StubDetect:
    """``FaceDetectorAdv`` 桩：按填充值分发 src/target 规格，尊重 faces_limit。"""

    calls = []
    src_boxes = _SRC_BOXES
    target_specs = _TARGET_BOXES

    @classmethod
    def reset(cls, src_boxes=_SRC_BOXES, target_specs=_TARGET_BOXES):
        cls.calls = []
        cls.src_boxes = src_boxes
        cls.target_specs = target_specs

    def run(self, model, image, faces_limit=0, conf=0.8, nms_thresh=0.5,
            metric="default", valid=False):
        per_image = []
        for idx in range(image.shape[0]):
            fill = float(image[idx, 0, 0, 0])
            if abs(fill - _SRC_FILL) < 1e-6:
                boxes = self.src_boxes
            elif len(self.target_specs) > 1 and all(
                abs(fill - v) >= 1e-6 for v in _TARGET_FILLS
            ):
                # 真实对拍门：真实图像无填充标记，按调用顺序分发 target_specs
                boxes = self.target_specs[idx]
            else:
                k = min(range(len(_TARGET_FILLS)), key=lambda j: abs(_TARGET_FILLS[j] - fill))
                boxes = self.target_specs[k]
            if faces_limit and faces_limit > 0:
                boxes = boxes[:faces_limit]
            per_image.append(boxes)
        bboxes = list(per_image)
        kpss = [_kps_from_boxes(b) for b in per_image]
        scores = [torch.full((b.shape[0], 1), 0.95) for b in per_image]
        detections = [torch.zeros((b.shape[0], 4)) for b in per_image]
        self.calls.append(
            {
                "image_shape": tuple(image.shape),
                "faces_limit": faces_limit,
                "conf": conf,
                "nms_thresh": nms_thresh,
                "bboxes": [b.clone() for b in bboxes],
            }
        )
        return bboxes, kpss, scores, detections


class StubLandmark:
    """``FaceLandmark`` 桩：逐图返回，landmark/pose 以传入框编码；可指定
    填充值为 None pose（对齐 ``FaceLandmark.run`` 的 ``pose is None`` 透传）。"""

    calls = []
    pose_none_fills = set()

    @classmethod
    def reset(cls, pose_none_fills=()):
        cls.calls = []
        cls.pose_none_fills = set(pose_none_fills)

    def run(self, model, image, bbox):
        boxes = bbox if isinstance(bbox, torch.Tensor) else torch.tensor(bbox)
        self.calls.append(
            {
                "image_shape": tuple(image.shape),
                "fill": float(image[0, 0, 0, 0]),
                "bbox": boxes.clone(),
            }
        )
        landmarks, poses = [], []
        for idx in range(image.shape[0]):
            landmarks.append(_landmark_from_boxes(boxes))
            fill = float(image[idx, 0, 0, 0])
            if any(abs(fill - v) < 1e-6 for v in self.pose_none_fills):
                poses.append(None)
            else:
                poses.append(_pose_from_boxes(boxes))
        return landmarks, poses


class StubRecognition:
    calls = []

    @classmethod
    def reset(cls):
        cls.calls = []

    def run(self, model, image, kps):
        self.calls.append(
            {"image_shape": tuple(image.shape), "kps_shape": tuple(kps.shape)}
        )
        return ([torch.full((kps.shape[0], 512), float(image[0, 0, 0, 0]))],)


class StubSwap:
    calls = []

    @classmethod
    def reset(cls):
        cls.calls = []

    def run(self, model, target_image, target_face_kps, source_embedding,
            pixel_boost_size=128, blend_weight=0.8):
        self.calls.append(
            {
                "image_shape": tuple(target_image.shape),
                "kps_shape": tuple(target_face_kps.shape),
            }
        )
        return (target_image.clone(),)


class StubSegmentor:
    """seg_mask=False 时 ``predict`` 不被调用，仅需可实例化。"""


def reset_stubs(pose_none_fills=(), src_boxes=_SRC_BOXES, target_specs=_TARGET_BOXES):
    StubDetect.reset(src_boxes, target_specs)
    StubLandmark.reset(pose_none_fills)
    StubRecognition.reset()
    StubSwap.reset()


@mock.patch.object(fn, "SegmentByFastSAM", StubSegmentor)
@mock.patch.object(fn, "FaceSwap", StubSwap)
@mock.patch.object(fn, "FaceRecognition", StubRecognition)
@mock.patch.object(fn, "FaceLandmark", StubLandmark)
@mock.patch.object(fn, "FaceDetectorAdv", StubDetect)
def run_swap(mode, n_target=2, target_specs=_TARGET_BOXES, src_boxes=_SRC_BOXES,
             pose_none_fills=(), source_batch=1):
    """以桩驱动 ``FaceSwapperV2.swap_faces``（feature_align="None"、
    seg_mask=False、enhance_face=False，避开对齐/分割/增强链）。"""
    reset_stubs(pose_none_fills, src_boxes, target_specs)
    target_image = torch.stack(
        [torch.full((_H, _W, 3), fill) for fill in _TARGET_FILLS[:n_target]]
    )
    source_image = torch.full((source_batch, _H, _W, 3), _SRC_FILL)
    node = fn.FaceSwapperV2()
    return node.swap_faces(
        target_image,
        source_image,
        "DET",
        "LMK",
        "REC",
        "SEG",
        "SWAP",
        0.9,
        0.9,
        mode=mode,
        feature_align="None",
        seg_mask=False,
        enhance_face=False,
    )


def _target_landmark_calls():
    return [c for c in StubLandmark.calls if abs(c["fill"] - _SRC_FILL) > 1e-6]


def _assert_len_invariant(case, outputs, batch):
    target_boxes, target_5s, target_68s, _rel, _mm, _pm, _ci, swapped, enhanced = outputs
    case.assertEqual(len(target_68s), batch)
    case.assertEqual(len(target_5s), batch)
    case.assertEqual(len(swapped), batch)
    case.assertEqual(len(target_boxes), batch)
    case.assertEqual(len(enhanced), batch)


def _hash_tensor(t):
    return hashlib.sha256(
        repr(tuple(t.shape)).encode() + t.detach().cpu().numpy().tobytes()
    ).hexdigest()


def hash_outputs(outputs):
    """门 4 比较面哈希：target_68s / target_5s / target_boxes / swapped_faces /
    enhanced_faces 逐值摘要（形状 + 字节）。"""
    target_boxes, target_5s, target_68s, _rel, _mm, _pm, _ci, swapped, enhanced = outputs
    digest = {}
    for name, seq in [
        ("target_boxes", target_boxes),
        ("target_5s", target_5s),
        ("target_68s", target_68s),
        ("swapped_faces", swapped),
        ("enhanced_faces", enhanced),
    ]:
        digest[name] = [
            _hash_tensor(t) if isinstance(t, torch.Tensor) else repr(t) for t in seq
        ]
    return digest


# 门 4 基线：HEAD ``ce08119`` 施工前现采（必改点 3，采集脚本见回执；
# ``.scratch/P1-②a-baseline/batch1_baseline.json`` 为同批样本值证据）。
_EXPECTED_BATCH1 = {
    "single": {
        "target_boxes": [
            "b3e73f689f6cd4fda8571c37bc6e999e7292f48c0cb04aeff4623de00831b1e0"
        ],
        "target_5s": [
            "e6b0117e5aea6687ac47accbf4d942b684a3b7610efa8babf9e657ab7e9ae664"
        ],
        "target_68s": [
            "44dc46d5b84b702ff713bbea09eec36c904068d82fba56d1283efe9d63e46417"
        ],
        "swapped_faces": [
            "cf8d15aaa9940da2f5dfbb0ca6643a4aec3c350a2295584e170a4b0f426c2257"
        ],
        "enhanced_faces": [
            "cf8d15aaa9940da2f5dfbb0ca6643a4aec3c350a2295584e170a4b0f426c2257"
        ],
    },
    "positioner": {
        "target_boxes": [
            "ef612ebe96803cad2fcd47d02248361db76a907dda55f846f93d2fdbf7afb1d8"
        ],
        "target_5s": [
            "e6b0117e5aea6687ac47accbf4d942b684a3b7610efa8babf9e657ab7e9ae664"
        ],
        "target_68s": [
            "44dc46d5b84b702ff713bbea09eec36c904068d82fba56d1283efe9d63e46417"
        ],
        "swapped_faces": [
            "cf8d15aaa9940da2f5dfbb0ca6643a4aec3c350a2295584e170a4b0f426c2257"
        ],
        "enhanced_faces": [
            "cf8d15aaa9940da2f5dfbb0ca6643a4aec3c350a2295584e170a4b0f426c2257"
        ],
    },
    "auto": {
        "target_boxes": [
            "16176f49126f6eedbf137edf3fcffaf94a6604fb32b7419de748af587f5d8589"
        ],
        "target_5s": [
            "f90e7aec9f0101ff568204c4f8294b2cf000a766575f2887393fb19109456afe"
        ],
        "target_68s": [
            "6a0f7c2724392284314e687578eb3c8868497baeaa7b796e223feeb9efc292a4"
        ],
        "swapped_faces": [
            "cf8d15aaa9940da2f5dfbb0ca6643a4aec3c350a2295584e170a4b0f426c2257"
        ],
        "enhanced_faces": [
            "cf8d15aaa9940da2f5dfbb0ca6643a4aec3c350a2295584e170a4b0f426c2257"
        ],
    },
}


class StubProvenanceTests(unittest.TestCase):
    """门 1：batch≥2 的 single / auto 桩溯源断言 + len 不变量（必改点 4）。"""

    def _check_target_landmark_provenance(self, mode, batch):
        outputs = run_swap(mode, n_target=batch)
        _assert_len_invariant(self, outputs, batch)
        # detect：src 一次 + target 一次（整批）
        self.assertEqual(len(StubDetect.calls), 2)
        self.assertEqual(StubDetect.calls[0]["image_shape"], (1, _H, _W, 3))
        self.assertEqual(StubDetect.calls[1]["image_shape"], (batch, _H, _W, 3))
        target_bboxes = StubDetect.calls[1]["bboxes"]
        # landmark：src 恰 1 次（整批 src_img、src_boxes[0] 安全路径不动）
        self.assertEqual(len(StubLandmark.calls), 1 + batch)
        src_call = StubLandmark.calls[0]
        self.assertEqual(src_call["image_shape"], (1, _H, _W, 3))
        self.assertTrue(torch.equal(src_call["bbox"], _SRC_BOXES))
        # target 恰 B 次、每次 batch=1 单图切片、bbox 等于各自 tgt_boxes[i] 且互异
        target_calls = _target_landmark_calls()
        self.assertEqual(len(target_calls), batch)
        seen = []
        for k, call in enumerate(target_calls):
            self.assertEqual(call["image_shape"], (1, _H, _W, 3))
            self.assertAlmostEqual(call["fill"], _TARGET_FILLS[k])
            self.assertTrue(torch.equal(call["bbox"], target_bboxes[k]))
            seen.append(call["bbox"])
        for a in range(batch):
            for b in range(a + 1, batch):
                self.assertFalse(torch.equal(seen[a], seen[b]))
        # 主循环消费溯源：target_68s[k] 首行首列编码自本图首框 x1，非首图
        target_68s = outputs[2]
        for k in range(batch):
            self.assertEqual(float(target_68s[k][0, 0, 0]), float(target_bboxes[k][0, 0]))
        # recognition / swap 调用形态
        self.assertEqual(len(StubRecognition.calls), 1)
        self.assertEqual(StubRecognition.calls[0]["image_shape"], (1, _H, _W, 3))
        self.assertEqual(len(StubSwap.calls), batch)
        self.assertTrue(all(c["image_shape"] == (1, _H, _W, 3) for c in StubSwap.calls))
        return outputs

    def test_single_batch2_landmark_per_image(self):
        outputs = self._check_target_landmark_provenance("single", 2)
        # single faces_limit=1：每图至多 1 框
        for call in _target_landmark_calls():
            self.assertEqual(call["bbox"].shape[0], 1)

    def test_auto_batch2_landmark_per_image(self):
        outputs = self._check_target_landmark_provenance("auto", 2)
        for call in _target_landmark_calls():
            self.assertEqual(call["bbox"].shape[0], 2)

    def test_single_batch3_landmark_per_image(self):
        self._check_target_landmark_provenance("single", 3)

    def test_pose_none_passthrough_collection(self):
        """必改点 1：桩 landmark 对指定图返回 pose None 时，batch=1 调用
        ``poses[0]`` 合法取值为 None（不索引错误），形态与旧 ``tgt_poses[i]``
        一致；不加 None 守卫（触发面扩大属预期副作用）。"""
        StubLandmark.reset(pose_none_fills={_TARGET_FILLS[1]})
        img = torch.full((1, _H, _W, 3), _TARGET_FILLS[1])
        landmarks, poses = StubLandmark().run("LMK", img, _TARGET_BOXES[1])
        self.assertEqual(len(landmarks), 1)
        self.assertEqual(len(poses), 1)
        self.assertIsNone(poses[0])

    def test_pose_none_node_level_failure_shape_unchanged(self):
        """必改点 1（节点级）：第二图 pose 为 None 时收集取 ``[0]`` 透传为
        None，主循环消费按旧形态失败（对 None 切片 TypeError），与修复前
        整批调用返回 ``tgt_poses[1] is None`` 的失败形态一致——本票不加固。"""
        with self.assertRaises(TypeError) as ctx:
            run_swap("auto", n_target=2, pose_none_fills={_TARGET_FILLS[1]})
        self.assertIn("NoneType", str(ctx.exception))


class PositionerTests(unittest.TestCase):
    """门 2：positioner 双图走完 + 遮蔽消除；break 断言对象为产出长度。"""

    def test_positioner_batch2_both_valid_completes_two_rounds(self):
        outputs = run_swap("positioner", n_target=2)
        _assert_len_invariant(self, outputs, 2)
        # 收集在循环前：landmark 恒调 B 次（src 1 + target 2），逐图 bbox 互异
        target_calls = _target_landmark_calls()
        self.assertEqual(len(target_calls), 2)
        for k, call in enumerate(target_calls):
            self.assertTrue(torch.equal(call["bbox"], _TARGET_BOXES[k]))
        # 第二轮消费仍是按图列表 tgt_boxes[1]：target_68s[1] 编码自第二图首框
        # （44.0），而非首轮 stack 行向量（42.0）；target_boxes[1] 为第二图
        # 匹配栈（2, 4），每行取自第二图框集。
        target_boxes, _t5, target_68s = outputs[0], outputs[1], outputs[2]
        self.assertEqual(float(target_68s[1][0, 0, 0]), 44.0)
        self.assertEqual(target_boxes[1].shape, (2, 4))
        for row in target_boxes[1].tolist():
            self.assertIn(row, _TARGET_BOXES[1].tolist())
        self.assertEqual(len(StubSwap.calls), 2)

    def test_positioner_break_on_second_image_output_length_one(self):
        """必改点 5：第二图无有效 IoU → break 截断，断言产出长度为 1
        （仅处理第一图），而非 landmark 调用次数（仍为 B=2，收集在循环前）。"""
        specs = [_TARGET_BOXES[0], _FAR_BOXES]
        outputs = run_swap("positioner", n_target=2, target_specs=specs)
        self.assertEqual(len(outputs[7]), 1)  # swapped_faces
        self.assertEqual(len(outputs[2]), 1)  # target_68s
        self.assertEqual(len(outputs[0]), 1)  # target_boxes
        self.assertEqual(len(_target_landmark_calls()), 2)

    def test_positioner_break_on_first_image_output_empty(self):
        specs = [_FAR_BOXES, _TARGET_BOXES[1]]
        outputs = run_swap("positioner", n_target=2, target_specs=specs)
        self.assertEqual(len(outputs[7]), 0)
        self.assertEqual(len(outputs[2]), 0)
        self.assertEqual(len(_target_landmark_calls()), 2)


class Batch1ZeroDriftTests(unittest.TestCase):
    """门 4：batch=1 三 mode 零漂移（基线施工前于 ce08119 现采）。"""

    def test_batch1_hashes_match_pre_fix_baseline(self):
        for mode in ("single", "positioner", "auto"):
            with self.subTest(mode=mode):
                outputs = run_swap(mode, n_target=1)
                self.assertEqual(hash_outputs(outputs), _EXPECTED_BATCH1[mode])


class GrepGateTests(unittest.TestCase):
    """门 5：grep 门（必改点 2、6）。"""

    def _source(self):
        return Path(fn.__file__).read_text(encoding="utf-8")

    def _swap_faces_source(self):
        src = self._source()
        start = src.index("class FaceSwapperV2")
        method = src.index("    def swap_faces", start)
        end = src.index("\nclass ", method)
        return src[method:end]

    def test_no_tgt_boxes_zero_anywhere(self):
        self.assertNotIn("tgt_boxes[0]", self._source())

    def test_no_shadow_rebind_anywhere(self):
        self.assertNotIn("tgt_boxes = torch.stack", self._source())

    def test_src_boxes_zero_only_src_path_in_swap_faces(self):
        method = self._swap_faces_source()
        self.assertEqual(method.count("src_boxes[0]"), 2)  # :622 调用 + :625 解包

    def test_positioner_block_renamed_only(self):
        method = self._swap_faces_source()
        block_start = method.index('elif mode == "positioner":', method.index("for i, img in enumerate"))
        block_end = method.index('elif mode == "auto":', block_start)
        block = method[block_start:block_end]
        code_lines = [ln for ln in block.splitlines() if not ln.lstrip().startswith("#")]
        code = "\n".join(code_lines)
        # 仅四行改名：666/673/676/678（含日志行内 .shape 一处引用，
        # 故标识符出现 5 次）；双赋值逐字保留（筛选后被全量覆盖）
        self.assertEqual(code.count("iou_matched_boxes"), 5)
        self.assertEqual(
            len([ln for ln in code_lines if "iou_matched_boxes" in ln]), 4
        )
        self.assertNotIn("tgt_boxes", code)
        self.assertIn("iou_matched_boxes[valid_mask]", code)
        self.assertIn("tgt_box = iou_matched_boxes", code)


# ---------------------------------------------------------------------------
# 门 3：真实 1k3d68 对拍（权重缺位显式 BLOCKED，必改点 7）
# ---------------------------------------------------------------------------

_PKL_OBJ = None


def _load_meanshape_pkl():
    global _PKL_OBJ
    if _PKL_OBJ is None:
        import insightface

        pkl_path = Path(insightface.__file__).parent / "data" / "objects" / "meanshape_68.pkl"
        with open(pkl_path, "rb") as fh:
            _PKL_OBJ = pickle.load(fh)
    return _PKL_OBJ


def _make_real_landmark_backend():
    """真实 ``predict.FaceLandmark`` 直载 1k3d68；pkl 补丁仅经本 fixture
    monkeypatch ``get_pkl`` 注入（同 spike 探针 A 形态），不落业务代码。"""
    with mock.patch.object(
        predict_face_predict.FaceLandmark,
        "get_pkl",
        lambda self, model_dir: _load_meanshape_pkl(),
    ):
        return predict_face_predict.FaceLandmark(
            str(_LMK3D_ONNX), "CPUExecutionProvider", 0
        )


class _RealLandmarkNode:
    """镜像节点 ``FaceLandmark.run`` 的薄转发：真实后端 prepare_inputs +
    m2o_predict，逐图收集语义由节点 swap_faces 的逐图调用驱动。"""

    def __init__(self, backend):
        self._backend = backend
        self.calls = []

    def run(self, model, image, bbox):
        self.calls.append(
            {
                "image_shape": tuple(image.shape),
                "bbox": bbox.clone() if isinstance(bbox, torch.Tensor) else bbox,
            }
        )
        image_np, bboxes = self._backend.prepare_inputs(image, bbox)
        landmarks, poses = [], []
        for img_np in image_np:
            landmark, pose = self._backend.m2o_predict(img_np, bboxes)
            landmarks.append(torch.tensor(np.array(landmark)))
            poses.append(torch.tensor(np.array(pose)) if pose is not None else None)
        return landmarks, poses


def _synthetic_image(h=320, w=320, reverse=False):
    yy, xx = np.mgrid[0:h, 0:w]
    if reverse:
        xx = w - 1 - xx
    return np.stack([xx / (w - 1.0), yy / (h - 1.0), (xx + yy) / (w + h - 2.0)], axis=-1).astype(np.float32)


@unittest.skipUnless(
    _LMK3D_ONNX.is_file(),
    f"BLOCKED (P1-②a 门3)：真实权重缺位 {_LMK3D_ONNX}，真实对拍未执行"
    "（显式登记，不得以 stub 门冒充通过）",
)
class RealLandmarkParityTests(unittest.TestCase):
    """门 3：batch=2、两图互异框，节点 target_68s[1] 与逐图直调对拍。"""

    @classmethod
    def setUpClass(cls):
        cls.backend = _make_real_landmark_backend()
        cls.img0 = _synthetic_image()
        cls.img1 = _synthetic_image(reverse=True)
        cls.box0 = torch.tensor([[40.0, 40.0, 160.0, 160.0]], dtype=torch.float32)
        cls.box1 = torch.tensor([[160.0, 120.0, 280.0, 280.0]], dtype=torch.float32)

    def test_node_target_68s_matches_per_image_direct_call(self):
        real_node = _RealLandmarkNode(self.backend)

        class _Factory:
            def __call__(self):
                return real_node

        reset_stubs(
            src_boxes=self.box0,
            target_specs=[self.box0, self.box1],
        )
        target_image = torch.from_numpy(np.stack([self.img0, self.img1]))
        source_image = torch.from_numpy(np.stack([self.img0]))
        with (
            mock.patch.object(fn, "FaceDetectorAdv", StubDetect),
            mock.patch.object(fn, "FaceLandmark", _Factory()),
            mock.patch.object(fn, "FaceRecognition", StubRecognition),
            mock.patch.object(fn, "FaceSwap", StubSwap),
            mock.patch.object(fn, "SegmentByFastSAM", StubSegmentor),
        ):
            outputs = fn.FaceSwapperV2().swap_faces(
                target_image,
                source_image,
                "DET",
                "LMK",
                "REC",
                "SEG",
                "SWAP",
                0.9,
                0.9,
                mode="auto",
                feature_align="None",
                seg_mask=False,
                enhance_face=False,
            )
        # 逐图分发：src 1 次 + target 2 次，各 batch=1，bbox 互异且按图对齐
        self.assertEqual(len(real_node.calls), 3)
        self.assertTrue(torch.equal(real_node.calls[1]["bbox"], self.box0))
        self.assertTrue(torch.equal(real_node.calls[2]["bbox"], self.box1))
        _assert_len_invariant(self, outputs, 2)

        # 直调参照：第二图自有框 vs 首图框
        img1_np, _ = self.backend.prepare_inputs(
            torch.from_numpy(self.img1).unsqueeze(0), self.box1
        )
        own, _pose = self.backend.m2o_predict(img1_np[0], self.box1.numpy())
        first, _pose2 = self.backend.m2o_predict(img1_np[0], self.box0.numpy())
        node_68 = outputs[2][1].numpy()
        self.assertEqual(node_68.shape, (1, 68, 3))
        diff_own = float(np.max(np.abs(node_68[0] - np.asarray(own[0], dtype=np.float64))))
        diff_first = float(np.max(np.abs(node_68[0] - np.asarray(first[0], dtype=np.float64))))
        self.assertLess(diff_own, 1e-5)
        self.assertGreater(diff_first, 1e-3)


if __name__ == "__main__":
    unittest.main()
