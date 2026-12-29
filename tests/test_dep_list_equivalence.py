"""DEP-LIST：numba 小函数降级数值等价定向测试。

覆盖两处降级（票 §3.5）：
- ``utils.common_utils.calc_int_multiple`` 去 ``@jit(nopython=True)`` 后
  函数体逐字不变；表驱动对拍纯 Python 参考实现，含 value 小于/等于/
  大于 unit、整数与浮点、``round`` 银行家舍入边界。
- ``vision_algorithm.composition._find_nearest_farthest_core`` 由 numba
  ``prange`` 双重循环改为 numpy 广播距离矩阵 + ``argmin``/``argmax``；
  两者均返回首次出现位置，与原严格 ``<`` / ``>`` 首遇胜出平局语义一致。
  对拍纯 Python 循环参考实现，含重复距离平局用例、随机种子用例与
  较大规模用例（n=2000, b=200，距离矩阵 400k 元）。

纯函数级断言，不触业务行为；本模块经包导入引用已由 ``__init__.py``
装载的模块，仅在 ComfyUI 根下便携解释器运行：

  python_embeded/python.exe -m unittest \\
      custom_nodes.ComfyUI_Hjh_nodes.tests.test_dep_list_equivalence
"""

import importlib
import types
import unittest

import numpy as np

common_utils = importlib.import_module(
    "custom_nodes.ComfyUI_Hjh_nodes.utils.common_utils")
composition = importlib.import_module(
    "custom_nodes.ComfyUI_Hjh_nodes.vision_algorithm.composition")

calc_int_multiple = common_utils.calc_int_multiple
_find_nearest_farthest_core = composition._find_nearest_farthest_core


def _reference_calc_int_multiple(value, unit):
    """原 ``@jit`` 函数体逐字搬运的纯 Python 参考实现。"""
    floor = (value // unit) * unit
    ceiling = ((value + unit - 1 / unit) // unit) * unit
    nearest = round(value / unit) * unit
    return (
        max(unit, floor),
        max(unit, ceiling),
        max(unit, nearest)
    )


def _reference_find_nearest_farthest(keypoints, ref_coord):
    """原 prange 双重循环的纯 Python 参考实现：严格 </> 首遇胜出。"""
    nearest_coords = np.empty_like(ref_coord)
    farthest_coords = np.empty_like(ref_coord)
    for i in range(ref_coord.shape[0]):
        min_dist = np.inf
        max_dist = -np.inf
        min_idx = 0
        max_idx = 0
        for j in range(keypoints.shape[0]):
            dx = keypoints[j, 0] - ref_coord[i, 0]
            dy = keypoints[j, 1] - ref_coord[i, 1]
            dist = dx * dx + dy * dy
            if dist < min_dist:
                min_dist = dist
                min_idx = j
            if dist > max_dist:
                max_dist = dist
                max_idx = j
        nearest_coords[i] = keypoints[min_idx]
        farthest_coords[i] = keypoints[max_idx]
    return nearest_coords, farthest_coords


class CalcIntMultipleEquivalenceTests(unittest.TestCase):
    def test_is_plain_python_function(self):
        # 去装饰后应为普通函数，而非 numba Dispatcher。
        self.assertIsInstance(calc_int_multiple, types.FunctionType)

    def test_table_driven_matches_reference(self):
        cases = [
            # (value, unit) 覆盖 <unit / ==unit / >unit、整数与浮点
            (0, 32), (1, 32), (16, 32), (31, 32), (32, 32), (33, 32),
            (48, 32), (64, 32), (80, 32), (96, 32), (100, 32),
            (640, 32), (641, 32), (1279, 32), (1280, 32),
            (10, 8), (12, 8), (20, 8), (28, 8), (36, 8),
            (7.5, 2.0), (9.0, 3.0), (12.5, 5.0), (100.0, 32.0),
            (1.5, 1.0), (2.5, 1.0), (3.5, 1.0), (4.5, 1.0),
            (15, 16), (24, 16), (40, 16),
        ]
        for value, unit in cases:
            with self.subTest(value=value, unit=unit):
                self.assertEqual(
                    calc_int_multiple(value, unit),
                    _reference_calc_int_multiple(value, unit))

    def test_bankers_rounding_boundaries(self):
        # round(x.5) 取偶数：1.5→2、2.5→2、3.5→4、4.5→4
        self.assertEqual(calc_int_multiple(48, 32)[2], 64)   # 1.5 → 2
        self.assertEqual(calc_int_multiple(80, 32)[2], 64)   # 2.5 → 2
        self.assertEqual(calc_int_multiple(112, 32)[2], 128)  # 3.5 → 4
        self.assertEqual(calc_int_multiple(144, 32)[2], 128)  # 4.5 → 4


class FindNearestFarthestCoreEquivalenceTests(unittest.TestCase):
    def test_is_plain_python_function(self):
        self.assertIsInstance(_find_nearest_farthest_core, types.FunctionType)

    def _assert_matches_reference(self, keypoints, ref_coord):
        got_near, got_far = _find_nearest_farthest_core(keypoints, ref_coord)
        exp_near, exp_far = _reference_find_nearest_farthest(keypoints, ref_coord)
        np.testing.assert_array_equal(got_near, exp_near)
        np.testing.assert_array_equal(got_far, exp_far)

    def test_tie_all_equal_distances_first_wins(self):
        # 四个关键点距 ref 全为 1：最近与最远均应取首个 (1, 0)。
        keypoints = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.float32)
        ref_coord = np.array([[0, 0]], dtype=np.float32)
        near, far = _find_nearest_farthest_core(keypoints, ref_coord)
        np.testing.assert_array_equal(near, np.array([[1, 0]], dtype=np.float32))
        np.testing.assert_array_equal(far, np.array([[1, 0]], dtype=np.float32))

    def test_tie_nearest_and_farthest_separate(self):
        # 最近两个等距 (1,0)/(-1,0) 取首；最远唯一 (5,5)。
        keypoints = np.array([[1, 0], [-1, 0], [5, 5], [2, 0]], dtype=np.float32)
        ref_coord = np.array([[0, 0]], dtype=np.float32)
        near, far = _find_nearest_farthest_core(keypoints, ref_coord)
        np.testing.assert_array_equal(near, np.array([[1, 0]], dtype=np.float32))
        np.testing.assert_array_equal(far, np.array([[5, 5]], dtype=np.float32))

    def test_duplicate_keypoints(self):
        keypoints = np.array([[2, 3], [2, 3], [9, 9]], dtype=np.float32)
        ref_coord = np.array([[2, 3], [0, 0]], dtype=np.float32)
        self._assert_matches_reference(keypoints, ref_coord)

    def test_single_keypoint_and_single_ref(self):
        keypoints = np.array([[7, -2]], dtype=np.float32)
        ref_coord = np.array([[1, 1]], dtype=np.float32)
        near, far = _find_nearest_farthest_core(keypoints, ref_coord)
        np.testing.assert_array_equal(near, keypoints)
        np.testing.assert_array_equal(far, keypoints)

    def test_random_seeded(self):
        rng = np.random.default_rng(42)
        keypoints = rng.uniform(-100, 100, size=(50, 2)).astype(np.float32)
        ref_coord = rng.uniform(-100, 100, size=(20, 2)).astype(np.float32)
        self._assert_matches_reference(keypoints, ref_coord)

    def test_larger_scale(self):
        rng = np.random.default_rng(20261227)
        keypoints = rng.uniform(-1000, 1000, size=(2000, 2)).astype(np.float32)
        ref_coord = rng.uniform(-1000, 1000, size=(200, 2)).astype(np.float32)
        self._assert_matches_reference(keypoints, ref_coord)


if __name__ == "__main__":
    unittest.main()
