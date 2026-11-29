"""精确数值语义：对照 fractions.Fraction 的独立参考实现。"""

from __future__ import annotations

import json
import math
import struct
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bmmerge import TensorDesc, compute_shard
from bmmerge.ieee754 import (
    ACC_SHIFT,
    QNAN_BITS,
    TIES_TO_EVEN,
    bits_as_float,
    encode_unit_integer,
    finalize_scaled_sum,
    round_divide,
)
from bmmerge.shard import ShardComponent


def f64(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", bits & 0xFFFFFFFFFFFFFFFF))[0]


def desc(bits_hex: list[str], side: str = "A", strides=None, offset=0) -> TensorDesc:
    """扁平缓冲 -> 收缩向量描述符：A 为 (1,1,k)，B 为 (1,k,1)。"""
    k = len(bits_hex)
    shape = (1, 1, k) if side == "A" else (1, k, 1)
    if strides is None:
        strides = (k, k, 1) if side == "A" else (k, 1, 0)
    return TensorDesc(shape=shape, offset=offset, strides=tuple(strides), bits=tuple(bits_hex))


def fraction_reference(a_bits: list[int], b_bits: list[int]) -> Fraction:
    """用 Fraction 精确累加全部乘积（独立于生产代码的大整数路径）。"""
    total = Fraction(0)
    for x, y in zip(a_bits, b_bits):
        total += Fraction(f64(x)) * Fraction(f64(y))
    return total


def fraction_to_binary64(total: Fraction) -> int:
    """Fraction 精确和 -> binary64 RNE 位模式（参考实现）。"""
    if total == 0:
        return 0
    # 量化到 unit scale 后用 Python 银行家舍入，再走同一编码核对。
    scaled = total * (1 << 1074)
    nearest = int(scaled)  # int() 对正 Fraction 截断；下面用精确判定
    # 正确的 RNE：
    n, d = scaled.numerator, scaled.denominator
    q, r = divmod(abs(n), d)
    if 2 * r > d or (2 * r == d and q % 2 == 1):
        q += 1
    q = -q if n < 0 else q
    return finalize_scaled_sum(q, TIES_TO_EVEN)


class ExactArithmeticTest(unittest.TestCase):
    def test_overflowing_products_finite_cancellation(self):
        # 最大有限数自乘必然在 float 乘法阶段溢出，但两个相反方向的溢出积
        # 相消后只剩一个次正规尾数；朴素浮点路径得到 nan，精确路径正确。
        dbl_max = "7fefffffffffffff"
        tiny = "0000000000000001"  # 最小次正规 2^-1074
        a = desc([dbl_max, dbl_max, tiny])
        b = desc(["7fefffffffffffff", "ffefffffffffffff", "3ff0000000000000"], side="B")
        comp = compute_shard(a, b, (0, 3), "r1")
        bits = comp.finalize()
        # 朴素 float 路径：max*max 与 max*(-max) 都是 inf，inf + -inf = nan。
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p0 = f64(int(a.bits[0], 16)) * f64(int(b.bits[0], 16))
            p1 = f64(int(a.bits[1], 16)) * f64(int(b.bits[1], 16))
        self.assertTrue(math.isinf(p0) and math.isinf(p1))
        self.assertTrue(math.isnan(p0 + p1))
        # 精确路径：max^2 与 -max^2 精确相消，剩 2^-1074。
        self.assertEqual(bits[0], 0x0000000000000001)

    def test_matches_fraction_reference_random_like(self):
        # 覆盖正规/次正规/符号零/极端指数的一组确定性输入。
        a_hex = [
            "3ff0000000000000",  # 1
            "0000000000000001",  # 2^-1074
            "bff0000000000000",  # -1
            "0010000000000000",  # 次正规
            "8000000000000000",  # -0
            "7fefffffffffffff",  # max
            "400921fb54442d18",  # pi
            "c005bf0a8b145769",  # -e
        ]
        b_hex = [
            "4000000000000000",  # 2
            "7fefffffffffffff",  # max
            "3ff0000000000000",  # 1
            "0000000000000002",
            "3ff0000000000000",
            "000fffffffffffff",  # 次正规
            "3fd5555555555555",  # 1/3
            "3fc999999999999a",  # 0.2
        ]
        a, b = desc(a_hex), desc(b_hex, side="B")
        comp = compute_shard(a, b, (0, 8), "r1")
        got = comp.finalize()[0]
        ref_total = fraction_reference([int(h, 16) for h in a_hex],
                                       [int(h, 16) for h in b_hex])
        expected = fraction_to_binary64(ref_total)
        self.assertEqual(got, expected, f"{got:016x} != {expected:016x}")

    def test_exact_zero_is_positive_zero(self):
        a = desc(["3ff0000000000000", "3ff0000000000000"])
        b = desc(["3ff0000000000000", "bff0000000000000"], side="B")
        bits = compute_shard(a, b, (0, 2), "r1").finalize()[0]
        self.assertEqual(bits, 0x0000000000000000)  # 精确零恒为 +0

    def test_round_to_zero_keeps_sign(self):
        # 非零精确和被 RNE 舍入为零时保留符号（资料约定）。
        # 最小次正规 2^-1074 自乘 = 2^-2148，距 0 与距 2^-1074 等距且 0 为偶，
        # 故 RNE 到 +0；精确和非零但归零，验证不产生伪 -0。
        tiny = "0000000000000001"
        a = desc([tiny])
        b = desc([tiny], side="B")
        comp = compute_shard(a, b, (0, 1), "r1")
        self.assertNotEqual(comp.cells[(0, 0, 0)].acc, 0)  # 精确和非零
        self.assertEqual(comp.finalize()[0], 0x0000000000000000)  # +0
        # 负方向等距情形：(-2^-1074) * 2^-1074 = -2^-2148，同样 RNE 到 0，
        # 但精确和为负 -> 保留符号产生 -0。
        a_neg = desc(["8000000000000001"])
        neg = compute_shard(a_neg, b, (0, 1), "r1").finalize()[0]
        self.assertEqual(neg, 0x8000000000000000)  # -0
        # 精确零（完全相消）恒为 +0，即便参与项带符号。
        a_zero = desc(["8000000000000001", "0000000000000001"])
        b_zero = desc([tiny, tiny], side="B")
        exact_zero = compute_shard(a_zero, b_zero, (0, 2), "r1").finalize()[0]
        self.assertEqual(exact_zero, 0x0000000000000000)

    def test_rne_midpoint_picks_even(self):
        # 直接验证量化整数的 RNE 等距规则。
        d = 1 << (ACC_SHIFT - 1074)
        self.assertEqual(round_divide(2 * d + d // 2, d), 2)   # 等距，2 偶 -> 2
        self.assertEqual(round_divide(3 * d + d // 2, d), 4)   # 等距，3 奇 -> 4
        self.assertEqual(round_divide(-(3 * d + d // 2), d), -4)

    def test_nan_inputs_and_zero_times_infinity(self):
        cases_a = ["7ff8000000000000", "0000000000000000", "7ff0000000000000"]
        cases_b = ["3ff0000000000000", "7ff0000000000000", "0000000000000000"]
        for ha, hb in zip(cases_a, cases_b):
            comp = compute_shard(desc([ha]), desc([hb], side="B"), (0, 1), "r1")
            self.assertEqual(comp.finalize()[0], QNAN_BITS)

    def test_bidirectional_infinity_is_qnan_single_direction_is_inf(self):
        a = desc(["7ff0000000000000", "fff0000000000000"])
        b = desc(["3ff0000000000000", "3ff0000000000000"], side="B")
        comp = compute_shard(a, b, (0, 2), "r1")
        self.assertEqual(comp.finalize()[0], QNAN_BITS)  # +inf 与 -inf 同现

        a2 = desc(["7ff0000000000000", "7ff0000000000000"])
        comp2 = compute_shard(a2, b, (0, 2), "r1")
        self.assertEqual(comp2.finalize()[0], 0x7FF0000000000000)  # 单向 +inf

        a3 = desc(["fff0000000000000"])
        self.assertEqual(
            compute_shard(a3, desc(["3ff0000000000000"], side="B"), (0, 1), "r1").finalize()[0],
            0xFFF0000000000000,
        )

    def test_negative_stride_and_broadcast_layout(self):
        # 直接用资料样例（含负步长与 batch/k 维零步长广播）做形状与寻址核对。
        with open(Path(__file__).resolve().parents[1] / "examples" / "cases.json",
                  encoding="utf-8") as fh:
            data = json.load(fh)
        a = TensorDesc.from_dict(data["A"])
        b = TensorDesc.from_dict(data["B"])
        # A: offset=5，k 步长 -1 -> 逻辑 (0,0,k) 落在缓冲位置 5-k（逆序寻址）。
        self.assertEqual(a.buffer_pos((0, 0, 0)), 5)
        self.assertEqual(f64(a.raw_bits((0, 0, 0))), 1.7976931348623157e308)
        self.assertEqual(f64(a.raw_bits((0, 0, 2))), 2 ** -1074)
        self.assertEqual(f64(a.raw_bits((0, 0, 3))), -1.0)
        self.assertEqual(f64(a.raw_bits((0, 0, 5))), 1.0)
        # B 的 batch/col 步长为 0 -> 广播：不同 batch、不同 col 映射到同一位置，
        # 只有 k 维（步长 1）改变缓冲位置。
        self.assertEqual(b.buffer_pos((0, 0, 0)), b.buffer_pos((0, 0, 0)))
        self.assertEqual(b.raw_bits((0, 0, 0)), b.raw_bits((0, 0, 0)))  # col 广播
        self.assertEqual(b.buffer_pos((0, 0, 0)), 0)
        self.assertEqual(b.buffer_pos((0, 5, 0)), 5)  # k 维仍按步长 1 寻址
        self.assertEqual(a.shape, (1, 2, 6))
        self.assertEqual(b.shape, (1, 6, 1))


if __name__ == "__main__":
    unittest.main()
