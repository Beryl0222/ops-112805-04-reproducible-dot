"""缺片区间、严格比较门槛、坏上界与版本不符导致的判读失效。"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bmmerge import (
    BadBoundError,
    BoundRegistry,
    BoundVerifier,
    EarlyReading,
    StaleReadingError,
    TensorDesc,
    compute_shard,
    loads_reading,
    dumps_reading,
)
from bmmerge.ieee754 import bits_as_float


def sample():
    with open(Path(__file__).resolve().parents[1] / "examples" / "cases.json",
              encoding="utf-8") as fh:
        data = json.load(fh)
    return TensorDesc.from_dict(data["A"]), TensorDesc.from_dict(data["B"]), data


class EarlyReadingTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.data = sample()
        # 只先到 [0,3)（original 的前两片合并），缺 [3,6)。
        s0 = compute_shard(self.a, self.b, (0, 1), "r1", "left-A", "right-A")
        s1 = compute_shard(self.a, self.b, (1, 3), "r1", "left-A", "right-A")
        self.partial = s0.merged(s1)
        self.early = BoundRegistry.from_monitor(self.data["monitors"][0])
        self.boundary = BoundRegistry.from_monitor(self.data["monitors"][1])

    def test_missing_ranges_are_queryable(self):
        reading = EarlyReading(self.early, self.partial).build()
        self.assertEqual(reading.missing_ranges(), [(3, 6)])
        lo, hi = reading.interval_bits((0, 0, 0))
        # 区间端点必须是合法 binary64 且下沿 <= 上沿。
        self.assertLessEqual(bits_as_float(lo), bits_as_float(hi))

    def test_whole_interval_below_threshold_confirms(self):
        reading = EarlyReading(self.early, self.partial).build()
        # early 门槛 2.5，上界 1.5：row0 部分和约 -1，区间 [-2.5, 0.5] 整体 < 2.5。
        self.assertEqual(reading.decision((0, 0, 0)), "below")
        self.assertIn((0, 0, 0), reading.confirmed())
        # row1 已出现 +inf，直接 above（inf > 2.5）。
        self.assertEqual(reading.decision((0, 1, 0)), "above")

    def test_interval_straddling_threshold_must_wait(self):
        reading = EarlyReading(self.boundary, self.partial).build()
        # boundary 门槛 0.5，上界 2.0：区间 [-3, 1] 跨越 0.5 -> 必须等待。
        self.assertEqual(reading.decision((0, 0, 0)), "wait")
        self.assertEqual(reading.confirmed(), {(0, 1, 0): "above"})

    def test_completion_collapses_interval_to_final_value(self):
        # 用全有限张量，使缺片补入不触发 finite_only 失效，专注区间坍缩语义。
        a = TensorDesc((1, 1, 4), 0, (4, 4, 1),
                       ("3ff0000000000000", "3ff0000000000000",
                        "3ff0000000000000", "3ff0000000000000"))  # 四个 1.0
        b = TensorDesc((1, 4, 1), 0, (4, 1, 0),
                       ("3ff0000000000000",) * 4)
        partial = compute_shard(a, b, (0, 2), "r1", "L", "R")
        registry = BoundRegistry(name="fin", threshold=3.0, bounds={(2, 4): 2.0})
        reading = EarlyReading(registry, partial).build()
        self.assertEqual(reading.decision((0, 0, 0)), "wait")  # 部分和 2，区间 [0,4] 跨 3
        patch = compute_shard(a, b, (2, 4), "r1", "L", "R")
        finished = reading.apply_patch(patch)
        self.assertEqual(finished.missing_ranges(), [])
        lo, hi = finished.interval_bits((0, 0, 0))
        self.assertEqual(lo, hi)  # 无缺片：区间退化为单点
        # 四个 1.0*1.0 精确和为 4.0，门槛 3.0 -> 严格 above。
        self.assertEqual(finished.decision((0, 0, 0)), "above")

    def test_bad_bound_is_detected_and_reading_invalidated(self):
        # 登记一个明显过小的上界，真实乘积会超过它。
        tiny_registry = BoundRegistry(
            name="lying", threshold=0.5, bounds={(3, 6): 1e-300}
        )
        reading = EarlyReading(tiny_registry, self.partial).build()
        patch = compute_shard(self.a, self.b, (3, 6), "r1", "left-A", "right-A")
        verifier = BoundVerifier(self.a, self.b)
        with self.assertRaises(BadBoundError):
            reading.apply_patch(patch, verifier=verifier)
        self.assertTrue(reading.invalidated)
        self.assertEqual(reading.invalidation["code"], "bad_bound")
        self.assertEqual(reading.invalidation["monitor"], "lying")
        self.assertEqual(reading.invalidation["interval"], [3, 6])
        # 失效后旧判读不可继续使用。
        with self.assertRaises(StaleReadingError):
            reading.decision((0, 0, 0))

    def test_version_mismatch_patch_invalidates_with_identity(self):
        reading = EarlyReading(self.early, self.partial).build()
        wrong = compute_shard(self.a, self.b, (3, 6), "r2", "left-A", "right-A",
                              receipt_name="r2")
        with self.assertRaises(StaleReadingError):
            reading.apply_patch(wrong)
        self.assertTrue(reading.invalidated)
        info = reading.invalidation
        self.assertEqual(info["code"], "version_conflict")
        self.assertEqual(info["identity"][0], "r1")
        self.assertEqual(info["patch_receipts"][0][0], "r2")

    def test_missing_bound_registration_refuses_reading(self):
        registry = BoundRegistry(name="gap", threshold=1.0, bounds={(0, 2): 1.0})
        reading = EarlyReading(registry, self.partial)  # 缺的是 [3,6)，未登记
        with self.assertRaises(Exception):
            reading.build()

    def test_reading_serialization_roundtrip(self):
        reading = EarlyReading(self.boundary, self.partial).build()
        text = dumps_reading(reading)
        restored = loads_reading(text)
        self.assertEqual(restored.all_decisions(), reading.all_decisions())
        self.assertEqual(
            restored.interval_bits((0, 0, 0)),
            reading.interval_bits((0, 0, 0)),
        )
        self.assertEqual(restored.missing_ranges(), [(3, 6)])

    def test_verifier_accepts_honest_bound(self):
        # 独立的全有限张量：乘积绝对值最大为 2.0 * 3.0 = 6.0。
        a = TensorDesc((1, 1, 2), 0, (2, 2, 1),
                       ("4000000000000000", "4008000000000000"))  # 2.0, 3.0
        b = TensorDesc((1, 2, 1), 0, (2, 1, 0),
                       ("3ff0000000000000", "3ff0000000000000"))  # 1.0 广播
        verifier = BoundVerifier(a, b)
        honest = BoundRegistry(name="honest", threshold=10.0, bounds={(0, 2): 6.0})
        verifier.verify(honest, [(0, 2)])  # 不抛异常即通过

    def test_verifier_driven_bad_bound_also_invalidates_reading(self):
        # 回归：BoundVerifier 抛出的坏上界必须让判读对象永久失效（带关联信息）。
        a = TensorDesc((1, 1, 2), 0, (2, 2, 1),
                       ("3ff0000000000000", "4059000000000000"))  # 1.0, 100.0
        b = TensorDesc((1, 2, 1), 0, (2, 1, 0),
                       ("3ff0000000000000", "3ff0000000000000"))
        partial = compute_shard(a, b, (0, 1), "r1", "L", "R")
        registry = BoundRegistry(name="mon", threshold=50.0, bounds={(1, 2): 1.0})
        reading = EarlyReading(registry, partial).build()
        patch = compute_shard(a, b, (1, 2), "r1", "L", "R")
        with self.assertRaises(BadBoundError):
            reading.apply_patch(patch, verifier=BoundVerifier(a, b))
        self.assertTrue(reading.invalidated)
        self.assertEqual(reading.invalidation["code"], "bad_bound")
        self.assertEqual(reading.invalidation["monitor"], "mon")
        self.assertEqual(reading.invalidation["identity"], ["r1", "L", "R"])
        self.assertEqual(reading.invalidation["intervals"], [[1, 2]])
        with self.assertRaises(StaleReadingError):
            reading.decision((0, 0, 0))

    def test_verifier_rejects_infinite_under_finite_only_registration(self):
        # 资料的 [3,6) 缺片实际含无穷输入，却登记为仅含有限 -> 必须判坏上界。
        verifier = BoundVerifier(self.a, self.b)
        with self.assertRaises(BadBoundError):
            verifier.verify(self.early, [(3, 6)])

    def test_nan_cell_is_not_comparable(self):
        # 构造一个产生 qnan 的部分和格。
        a = TensorDesc((1, 1, 1), 0, (1, 1, 1), ("7ff8000000000000",))
        b = TensorDesc((1, 1, 1), 0, (1, 1, 1), ("3ff0000000000000",))
        shard = compute_shard(a, b, (0, 1), "r1")
        registry = BoundRegistry(name="m", threshold=1.0, bounds={(1, 2): 1.0})
        # 人为标记缺片场景：直接对完整 nan 部件 build 也应 wait。
        reading = EarlyReading(registry, shard).build()
        self.assertEqual(reading.decision((0, 0, 0)), "wait")


if __name__ == "__main__":
    unittest.main()
