"""题述场景与跨切分等价性的属性测试。

覆盖：大正数/大负数相消决定类别的尾数、不同划分逐位等价、乱序与重送、
次正规累积、以及与 ``fractions.Fraction`` 独立参考实现的全路径一致性。
"""

from __future__ import annotations

import random
import struct
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bmmerge import (
    TensorDesc,
    compute_shard,
    dumps_component,
    loads_component,
)
from bmmerge.ieee754 import bits_as_float, finalize_scaled_sum


def f64(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", bits & 0xFFFFFFFFFFFFFFFF))[0]


def to_bits(value: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def vector_desc(values, side):
    hexs = [f"{to_bits(v):016x}" for v in values]
    k = len(values)
    shape = (1, 1, k) if side == "A" else (1, k, 1)
    strides = (k, k, 1) if side == "A" else (k, 1, 0)
    return TensorDesc(shape, 0, strides, tuple(hexs))


def fraction_exact(av, bv):
    return sum((Fraction(x) * Fraction(y) for x, y in zip(av, bv)), Fraction(0))


def fraction_to_bits(total: Fraction) -> int:
    if total == 0:
        return 0
    scaled = total * (1 << 1074)
    n, d = scaled.numerator, scaled.denominator
    q, r = divmod(abs(n), d)
    if 2 * r > d or (2 * r == d and q % 2 == 1):
        q += 1
    q = -q if n < 0 else q
    return finalize_scaled_sum(q)


class CancellationScenarioTest(unittest.TestCase):
    def test_large_magnitude_cancellation_preserves_deciding_tail(self):
        # 题述：前几片大正数与大负数正好相消，先舍入的小片会抹掉决定类别的尾数。
        big = 1.7976931348623157e308
        # max*max 溢出 float，但精确积是有限整数；方向相反的两项精确相消，
        # 第三项的次正规贡献必须存活并决定输出类别。
        av = [big, big, 5e-324, 5e-324]
        bv = [big, -big, 1.0, 1.0]
        a, b = vector_desc(av, "A"), vector_desc(bv, "B")

        # 拆成两片：[0,2) 是相消大片，[2,4) 是次正规小片。
        big_shard = compute_shard(a, b, (0, 2), "r1", "L", "R")
        tail_shard = compute_shard(a, b, (2, 4), "r1", "L", "R")
        merged = big_shard.merged(tail_shard)
        got = merged.finalize()[0]

        ref = fraction_exact(av, bv)
        expect = fraction_to_bits(ref)
        self.assertEqual(got, expect)
        # 关键断言：相消后精确结果是两个最小次正规之和 = 2^-1073，
        # 朴素先舍入小片会得到 0 或错误类别。
        self.assertEqual(got, to_bits(2 * 5e-324))
        self.assertNotEqual(got, 0)

    def test_partition_equivalence_is_bit_exact(self):
        rng = random.Random(2026)
        av = [rng.uniform(-1e200, 1e200) for _ in range(12)]
        bv = [rng.uniform(-1e200, 1e200) for _ in range(12)]
        a, b = vector_desc(av, "A"), vector_desc(bv, "B")

        plans = {
            "contiguous": [(0, 3), (3, 7), (7, 12)],
            "alternate": [(0, 5), (5, 9), (9, 12)],
            "singletons": [(i, i + 1) for i in range(12)],
        }
        results = {}
        for name, plan in plans.items():
            shards = [compute_shard(a, b, iv, "r1", "L", "R") for iv in plan]
            rng.shuffle(shards)  # 每个计划用不同乱序合并
            comp = shards[0]
            for s in shards[1:]:
                comp = comp.merged(s)
            results[name] = comp.finalize()
        # 三种切分 + 乱序，全部逐位一致。
        self.assertEqual(len({tuple(v) for v in results.values()}), 1)
        # 并与独立 Fraction 参考一致。
        self.assertEqual(results["contiguous"][0], fraction_to_bits(fraction_exact(av, bv)))

    def test_serialized_shards_cross_process_equivalence(self):
        rng = random.Random(77)
        av = [rng.choice([-1.0, 1.0]) * rng.uniform(1e-300, 1e300) for _ in range(8)]
        bv = [rng.uniform(1e-300, 1e300) for _ in range(8)]
        a, b = vector_desc(av, "A"), vector_desc(bv, "B")
        direct = compute_shard(a, b, (0, 8), "r1", "L", "R")

        # 模拟跨进程：每片序列化 -> 反序列化 -> 乱序合并。
        wire = [dumps_component(compute_shard(a, b, (i, i + 1), "r1", "L", "R"))
                for i in range(8)]
        rebuilt = [loads_component(t) for t in reversed(wire)]
        merged = rebuilt[0]
        for s in rebuilt[1:]:
            merged = merged.merged(s)
        self.assertEqual(merged.finalize(), direct.finalize())

    def test_subnormal_accumulation_is_exact_until_final_round(self):
        # 任意多个最小次正规乘积，精确累加在定稿前不应提前下溢。
        tiny = 5e-324  # 2^-1074
        n = 1000
        av = [tiny] * n
        bv = [1.0] * n
        a, b = vector_desc(av, "A"), vector_desc(bv, "B")
        comp = compute_shard(a, b, (0, n), "r1")
        # 每个贡献 = (2^-1074 的 unit 整数 1) * (1.0 的 unit 整数 2^1074)，
        # 在 acc scale 下恰为 2^1074；n 个的精确累加器保留全部 n 份，无提前下溢。
        self.assertEqual(abs(comp.cells[(0, 0, 0)].acc), n * (1 << 1074))
        expect = fraction_to_bits(Fraction(n) * Fraction(tiny))
        self.assertEqual(comp.finalize()[0], expect)
        self.assertEqual(f64(comp.finalize()[0]), n * tiny)  # 与精确 RNE 结果一致

    def test_random_matches_fraction_reference_across_shards(self):
        rng = random.Random(99)
        for trial in range(50):
            k = rng.randint(1, 20)
            av = [rng.uniform(-1e250, 1e250) for _ in range(k)]
            bv = [rng.uniform(-1e250, 1e250) for _ in range(k)]
            a, b = vector_desc(av, "A"), vector_desc(bv, "B")
            cut = sorted(rng.sample(range(1, k), rng.randint(1, min(k - 1, 3)))) if k > 1 else []
            bounds = [0, *cut, k]
            plan = list(zip(bounds[:-1], bounds[1:]))
            shards = [compute_shard(a, b, iv, "r1") for iv in plan]
            rng.shuffle(shards)
            comp = shards[0]
            for s in shards[1:]:
                comp = comp.merged(s)
            got = comp.finalize()[0]
            expect = fraction_to_bits(fraction_exact(av, bv))
            self.assertEqual(got, expect, f"trial {trial} k={k}")


if __name__ == "__main__":
    unittest.main()
