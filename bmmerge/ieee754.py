"""IEEE binary64 位模式与精确整数语义。

所有有限 binary64 数都可以写成 ``m * 2**-1074``，其中 ``m`` 是整数
（次正规也成立，最小的次正规对应 ``m = 1``）。两个有限 binary64 的乘积
因此等于 ``(ma * mb) * 2**-2148``——在 scale 2**-2148 下，每个乘积都是
整数，Python 大整数累加就是逐位精确的实数和，不存在与指数范围或项数相关
的近似。输出时再除回 scale 2**-1074 并只做一次 binary64 舍入。
"""

from __future__ import annotations

import math
import struct

SIGN_MASK = 1 << 63
EXP_MASK = 0x7FF0000000000000
MANT_MASK = 0x000FFFFFFFFFFFFF
INF_BITS_POS = 0x7FF0000000000000
INF_BITS_NEG = 0xFFF0000000000000
#: 资料规定的固定安静 NaN 位模式。
QNAN_BITS = 0x7FF8000000000000

#: 有限 binary64 的统一量化 scale：value = m * 2**-UNIT_SHIFT。
UNIT_SHIFT = 1074
#: 两个有限 binary64 乘积的累加 scale：product = (ma*mb) * 2**-ACC_SHIFT。
ACC_SHIFT = 2 * UNIT_SHIFT  # 2148
#: 最大有限 binary64（1.7976931348623157e308）在 unit scale 下的整数。
#: 由位模式直接推导：m = significand(53 位) << (biased_exp - 1) = sig << 2045。
MAX_UNIT_INTEGER = ((1 << 53) - 1) << (2046 - 1)
MIN_SUBNORMAL_INTEGER = 1

TIES_TO_EVEN = "ties_to_even"
TOWARD_NEGATIVE = "toward_negative"  # 区间下沿
TOWARD_POSITIVE = "toward_positive"  # 区间上沿


def bits_as_float(bits: int) -> float:
    """把无符号 64 位位模式还原为 Python float。"""
    return struct.unpack("<d", struct.pack("<Q", bits & 0xFFFFFFFFFFFFFFFF))[0]


def float_as_bits(value: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def is_nan_bits(bits: int) -> bool:
    return (bits & EXP_MASK) == EXP_MASK and (bits & MANT_MASK) != 0


def is_inf_bits(bits: int) -> bool:
    return (bits & EXP_MASK) == EXP_MASK and (bits & MANT_MASK) == 0


def classify_bits(bits: int) -> str:
    """返回 ``"nan" | "inf" | "finite"``。"""
    if (bits & EXP_MASK) == EXP_MASK:
        return "nan" if (bits & MANT_MASK) else "inf"
    return "finite"


def finite_to_scaled(bits: int) -> int:
    """有限 binary64 -> ``m``，满足 value == m * 2**-1074（带符号）。"""
    sign = -1 if bits & SIGN_MASK else 1
    exp = (bits & EXP_MASK) >> 52
    mant = bits & MANT_MASK
    if exp == 0:
        m = mant  # 次正规/零，m 可能为 0
    else:
        m = mant | (1 << 52)
        m <<= exp - 1
    return sign * m


def _round_ties_to_even(n: int, d: int) -> int:
    """RNE：round(n / d) 到最近整数，等距取偶数，d > 0。"""
    q, r = divmod(n, d)
    twice = 2 * r
    if twice < d:
        return q
    if twice > d:
        return q + 1
    return q if q % 2 == 0 else q + 1


def round_divide(n: int, d: int, mode: str = TIES_TO_EVEN) -> int:
    """按指定舍入方向计算 round(n / d)，d > 0。"""
    if mode == TIES_TO_EVEN:
        return _round_ties_to_even(n, d)
    q, r = divmod(n, d)
    if r == 0:
        return q
    if mode == TOWARD_NEGATIVE:
        return q - 1  # floor，n 为负且不整除时同样正确
    if mode == TOWARD_POSITIVE:
        return q + 1  # ceil
    raise ValueError(f"unknown rounding mode: {mode!r}")


#: 最小正规数 2^-1022 在 unit scale（2^-1074）下的幅度 = 2^52。
MIN_NORMAL_UNIT = 1 << 52


def _round_quotient(q: int, r: int, d: int, negative: bool, mode: str) -> int:
    """对整除结果 q + r/d 按 mode 舍入到整数（r、d > 0）。"""
    if r == 0:
        return q
    if mode == TIES_TO_EVEN:
        if 2 * r > d or (2 * r == d and q % 2 == 1):
            return q + 1
        return q
    if mode == TOWARD_POSITIVE:
        return q + 1 if not negative else q  # 朝 +inf：正上负停
    if mode == TOWARD_NEGATIVE:
        return q if not negative else q + 1  # 朝 -inf：正停负上（按幅度）
    raise ValueError(f"unknown rounding mode: {mode!r}")


def _round_to_binary64_grid(a: int, scale_shift: int, negative: bool, mode: str) -> int:
    """把非负幅度整数 ``a``（scale 2**-``scale_shift`` 下）按 ``mode`` 舍入
    到 binary64 幅度网格，返回同 scale 下的网格点幅度（非负整数）。

    网格步长：次正规区域为 ``g = 2**(scale_shift-1074)``；正规区域随二进制
    指数翻倍。全程在输入自己的 scale 上做整数运算，不引入中间浮点。
    """
    if a == 0:
        return 0
    g = 1 << (scale_shift - UNIT_SHIFT)
    subnormal_limit = MIN_NORMAL_UNIT * g  # 最小正规数在当前 scale 的幅度
    if a < subnormal_limit:
        q, r = divmod(a, g)
        return _round_quotient(q, r, g, negative, mode) * g

    # 正规区域：定位 a 所在二进制区间 [2^E, 2^(E+1))（在当前 scale 下），
    # 该区间 binary64 网格步长 = 2^(E-52)。
    e = a.bit_length() - 1
    grid = 1 << max(0, e - 52)  # 已是当前 scale 下的步长（a 本身就在该 scale）
    q, r = divmod(a, grid)
    rq = _round_quotient(q, r, grid, negative, mode)
    return rq * grid


def _encode_quantized(x: int, scale_shift: int, mode: str) -> int:
    """scale 2**-``scale_shift`` 下的带符号整数 ``x`` -> binary64 位模式。

    唯一一次舍入就发生在这里：直接把精确整数映射到 binary64 网格，
    不经过中间精度，杜绝二次舍入。
    """
    if x == 0:
        return 0
    negative = x < 0
    a = -x if negative else x
    sign = SIGN_MASK if negative else 0

    # 当前 scale 下最大可表有限 binary64 的量化整数。
    max_q = MAX_UNIT_INTEGER << (scale_shift - UNIT_SHIFT)
    if a > max_q:
        if mode == TIES_TO_EVEN:
            return sign | INF_BITS_POS
        # 定向舍入：只有朝实数自身方向越界才给无穷，否则夹到最大有限数。
        toward_pos_overflow = mode == TOWARD_POSITIVE and not negative
        toward_neg_overflow = mode == TOWARD_NEGATIVE and negative
        if toward_pos_overflow or toward_neg_overflow:
            return INF_BITS_POS if not negative else INF_BITS_NEG
        a = max_q

    ra = _round_to_binary64_grid(a, scale_shift, negative, mode)
    if ra > max_q:  # 舍入进位越过最大有限值。
        if mode == TIES_TO_EVEN:
            return sign | INF_BITS_POS
        if mode == TOWARD_POSITIVE and not negative:
            return INF_BITS_POS
        if mode == TOWARD_NEGATIVE and negative:
            return INF_BITS_NEG
        ra = max_q

    # 把网格点折回 unit 尺度整数再按 binary64 位布局组装。
    unit_a = ra >> (scale_shift - UNIT_SHIFT)
    if unit_a < MIN_NORMAL_UNIT:
        return sign | unit_a  # 次正规：指数字段 0，尾数即 unit 整数（< 2^52）。
    # 正规：unit_a = sig * 2^t，sig 为 53 位有效数，t = bit_length - 53；
    # 偏置指数字段 = t + 1 = bit_length - 52；右移 t 位后取 sig 的低 52 位尾数。
    t = unit_a.bit_length() - 53
    biased = t + 1
    frac = (unit_a >> t) & MANT_MASK
    return sign | (biased << 52) | frac


def encode_acc_integer(x: int, mode: str = TIES_TO_EVEN) -> int:
    """acc-scale（2**-2148）精确和 -> binary64 位模式，单次舍入。"""
    return _encode_quantized(x, ACC_SHIFT, mode)


def encode_unit_integer(m: int, mode: str = TIES_TO_EVEN) -> int:
    """unit-scale（2**-1074）整数 -> binary64 位模式，单次舍入。"""
    return _encode_quantized(m, UNIT_SHIFT, mode)


def finalize_acc_sum(x: int, mode: str = TIES_TO_EVEN) -> int:
    """acc-scale 精确和 -> binary64 输出位模式（定稿与区间端点共用）。

    * 精确零恒为 +0（资料约定）。
    * 非零精确值舍入为零时保留原符号（资料约定）。
    """
    if x == 0:
        return 0
    bits = _encode_quantized(x, ACC_SHIFT, mode)
    if mode == TIES_TO_EVEN and not is_inf_bits(bits) and bits_as_float(bits) == 0.0:
        return SIGN_MASK if x < 0 else 0
    return bits


def finalize_scaled_sum(m: int, mode: str = TIES_TO_EVEN, negative_zero: bool = False) -> int:
    """unit-scale 精确和 ``m`` -> binary64 输出位模式（测试/参考实现用）。

    * 精确零恒为 +0（资料约定），``negative_zero`` 仅在调用方显式要求时生效。
    * 非零精确值舍入为零时保留原符号（资料约定）。
    """
    if m == 0:
        return SIGN_MASK if negative_zero else 0
    bits = encode_unit_integer(m, mode)
    if mode == TIES_TO_EVEN and not is_inf_bits(bits) and bits_as_float(bits) == 0.0:
        return SIGN_MASK if m < 0 else 0
    return bits


def bits_to_display(bits: int) -> str:
    """调试/输出用：位模式 -> 可读浮点或 ``nan``/``inf`` 文本。"""
    if is_nan_bits(bits):
        return "nan"
    if is_inf_bits(bits):
        return "-inf" if bits & SIGN_MASK else "inf"
    return repr(bits_as_float(bits))


def threshold_bits(value: float) -> int:
    """把门槛（普通 Python float）转成位模式；NaN 直接报错（不可比较）。"""
    if math.isnan(value):
        raise ValueError("threshold must not be NaN: NaN 输出不可比较")
    return float_as_bits(value)
