"""缺片上界、包含最终舍入结果的区间与早期比较判读。

资料约定：监控登记的 ``max_abs_missing`` 对每个缺失 K 区间给出**每个输出
元素**的乘积绝对值上限，并声明缺片只含有限输入。部件精确累加值落在

``S - B <= 真实和 <= S + B``

（S 为已到片的精确和，B 为缺失上界之和）。两端向外舍入成 binary64 后
得到包含最终 RNE 结果的闭区间；只有整个区间严格落在门槛一侧时才确认
比较，否则等待。坏上界或数值版本不符的补片会让判读失效，并指明关联的
监控名、区间与数据身份。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .ieee754 import (
    QNAN_BITS,
    TOWARD_NEGATIVE,
    TOWARD_POSITIVE,
    UNIT_SHIFT,
    bits_as_float,
    finalize_acc_sum,
    finite_to_scaled,
    is_nan_bits,
)
from .shard import (
    ComponentError,
    MissingCoverageError,
    ShardComponent,
    _broadcast_index,
)
from .tensor import TensorDesc


class BadBoundError(ComponentError):
    """登记的上界被实际数据违反（坏上界）。"""


class StaleReadingError(ComponentError):
    """早期判读已因坏上界或版本冲突失效，不能继续使用。"""


def _interval_key(lo: int, hi: int) -> str:
    return f"{lo}:{hi}"


def _parse_interval(key: str) -> tuple[int, int]:
    lo_s, hi_s = key.split(":")
    return int(lo_s), int(hi_s)


@dataclass
class BoundRegistry:
    """一份监控登记：K 区间 -> 每输出元素乘积绝对值上限（binary64 上界）。"""

    name: str
    threshold: float
    bounds: dict[tuple[int, int], float]
    finite_only: bool = True

    @classmethod
    def from_monitor(cls, monitor: dict) -> "BoundRegistry":
        if math.isnan(float(monitor["threshold"])):
            raise ValueError("NaN 门槛不可比较")
        bounds = {_parse_interval(k): float(v) for k, v in monitor["max_abs_missing"].items()}
        for (lo, hi), bound in bounds.items():
            if not (0 <= lo < hi) or not math.isfinite(bound) or bound < 0:
                raise ValueError(f"监控 {monitor['name']} 的上界非法: [{lo},{hi}) -> {bound}")
        return cls(
            name=str(monitor["name"]),
            threshold=float(monitor["threshold"]),
            bounds=bounds,
        )

    def bound_for_missing(self, missing: list[tuple[int, int]]) -> float:
        """把缺失区间映射到登记上界；未登记即拒绝判读。

        资料的监控按区间身份（``"lo:hi"``）登记，覆盖判断也按区间身份
        进行，因此这里要求每个缺失区间都有同身份的登记；缺任一区间都
        无法给出包含最终结果的区间，直接报 :class:`MissingCoverageError`。
        """
        total = 0.0
        for mlo, mhi in missing:
            if (mlo, mhi) not in self.bounds:
                raise MissingCoverageError(
                    f"监控 {self.name!r} 没有为缺失区间 [{mlo}:{mhi}) 登记上界，"
                    "无法取得包含最终结果的区间"
                )
            total += self.bounds[(mlo, mhi)]
        return total


def _bound_to_acc_units(bound_float: float) -> int:
    """把 binary64 上界转成 acc-scale（2^-2148）整数，向上取整保持保守。

    bound 的 unit 整数满足 bound = u * 2^-1074；而 acc 网格是 2^-2148，
    即比 unit 细 2^-1074，因此同一实数对应的 acc 整数为 u * 2^1074。
    """
    import struct

    bits = struct.unpack("<Q", struct.pack("<d", bound_float))[0]
    unit = abs(finite_to_scaled(bits))  # scale 2^-1074
    return unit << UNIT_SHIFT


@dataclass
class CellInterval:
    """单个输出格的早期判读区间（binary64 位模式端点）与分类。"""

    lower_bits: int
    upper_bits: int
    classification: str  # "below" | "above" | "wait"
    reason: str


@dataclass
class EarlyReading:
    """基于当前部件与监控登记得到的可查询早期判读。"""

    monitor: BoundRegistry
    component: ShardComponent
    intervals: dict[tuple[int, int, int], CellInterval] = field(default_factory=dict)
    missing: list[tuple[int, int]] = field(default_factory=list)
    invalidated: bool = False
    invalidation: dict | None = None

    @property
    def name(self) -> str:
        return self.monitor.name

    def _ensure_live(self) -> None:
        if self.invalidated:
            raise StaleReadingError(
                f"监控 {self.name!r} 的早期判读已失效: {self.invalidation}"
            )

    # ---- 区间构造 -------------------------------------------------------

    def build(self) -> "EarlyReading":
        self._ensure_live()
        if self.component.is_complete():
            # 已完整：区间退化为最终舍入值本身，判读即最终严格比较。
            self.missing = []
            for key, cell in self.component.cells.items():
                bits = ShardComponent._finalize_cell(cell)
                self.intervals[key] = self._classify(bits, bits)
            return self

        self.missing = self.component.missing_intervals()
        bound = self.monitor.bound_for_missing(self.missing)
        b_acc = _bound_to_acc_units(bound)

        for key, cell in self.component.cells.items():
            if cell.nan:
                # NaN 不可比较：区间固定 qnan，分类 wait（资料：NaN 输出不可比较）。
                self.intervals[key] = CellInterval(QNAN_BITS, QNAN_BITS, "wait", "nan 不可比较")
                continue
            if cell.inf_pos and cell.inf_neg:
                self.intervals[key] = CellInterval(QNAN_BITS, QNAN_BITS, "wait", "双向无穷 -> qnan")
                continue
            if cell.inf_pos:
                bits = 0x7FF0000000000000
                self.intervals[key] = self._classify(bits, bits)
                continue
            if cell.inf_neg:
                bits = 0xFFF0000000000000
                self.intervals[key] = self._classify(bits, bits)
                continue

            s_lo = cell.acc - b_acc
            s_hi = cell.acc + b_acc
            # 直接在 acc scale 上向外（朝各自方向）舍入成 binary64 端点，
            # 单次舍入且保证区间包含最终 RNE 结果。
            lo_bits = finalize_acc_sum(s_lo, TOWARD_NEGATIVE)
            hi_bits = finalize_acc_sum(s_hi, TOWARD_POSITIVE)
            if is_nan_bits(lo_bits) or is_nan_bits(hi_bits):  # 理论不可达，显式防御
                self.intervals[key] = CellInterval(QNAN_BITS, QNAN_BITS, "wait", "区间端点非法")
                continue
            self.intervals[key] = self._classify(lo_bits, hi_bits)
        return self

    def _classify(self, lo_bits: int, hi_bits: int) -> CellInterval:
        if is_nan_bits(lo_bits) or is_nan_bits(hi_bits):
            return CellInterval(lo_bits, hi_bits, "wait", "nan 不可比较")
        threshold = self.monitor.threshold
        lo_f = bits_as_float(lo_bits)
        hi_f = bits_as_float(hi_bits)
        # 严格比较：整个区间都在门槛同一侧才可确认。
        if hi_f < threshold:
            return CellInterval(lo_bits, hi_bits, "below", f"上沿 {hi_f!r} < 门槛 {threshold!r}")
        if lo_f > threshold:
            return CellInterval(lo_bits, hi_bits, "above", f"下沿 {lo_f!r} > 门槛 {threshold!r}")
        return CellInterval(
            lo_bits, hi_bits, "wait",
            f"区间 [{lo_f!r}, {hi_f!r}] 跨越/触碰门槛 {threshold!r}，等待缺片",
        )

    # ---- 查询 -----------------------------------------------------------

    def decision(self, key: tuple[int, int, int]) -> str:
        self._ensure_live()
        return self.intervals[key].classification

    def interval_bits(self, key: tuple[int, int, int]) -> tuple[int, int]:
        self._ensure_live()
        iv = self.intervals[key]
        return iv.lower_bits, iv.upper_bits

    def missing_ranges(self) -> list[tuple[int, int]]:
        """可查的缺片范围（半开 K 区间）。"""
        return list(self.missing)

    def confirmed(self) -> dict[tuple[int, int, int], str]:
        """只返回已确认（非 wait）的输出格。"""
        self._ensure_live()
        return {k: v.classification for k, v in self.intervals.items() if v.classification != "wait"}

    def all_decisions(self) -> dict[tuple[int, int, int], str]:
        self._ensure_live()
        return {k: v.classification for k, v in self.intervals.items()}

    # ---- 补片与失效 -----------------------------------------------------

    def apply_patch(self, patch: ShardComponent, verifier: "BoundVerifier | None" = None) -> "EarlyReading":
        """合并补片并重建判读；版本冲突或坏上界时显式失效。

        返回新的判读对象；任何失效都会永久记录关联监控名、数据身份、
        区间与原因，旧判读不能继续使用。``verifier`` 提供原始输入时，
        对登记区间逐乘积核验上界（发现坏上界）。
        """
        if self.invalidated:
            self._ensure_live()  # 直接抛 StaleReadingError
        if patch.identity() != self.component.identity():
            self._fail(
                "version_conflict",
                f"补片数值版本/输入指纹 {patch.identity()} 与判读依据 "
                f"{self.component.identity()} 不符",
                patch_receipts=[list(r) for r in patch.receipts],
            )
        # 登记声明缺片仅含有限输入：补片携带 NaN/无穷即违反登记。
        for receipt in patch.receipts:
            _, _, _, lo, hi = receipt
            if (lo, hi) not in self.monitor.bounds:
                continue
            for key, cell in patch.cells.items():
                if cell.nan or cell.inf_pos or cell.inf_neg:
                    self._fail(
                        "bad_bound",
                        f"区间 [{lo}:{hi}) 登记声明仅含有限输入，但补片出现 NaN/无穷，"
                        f"上界 {self.monitor.bounds[(lo, hi)]} 失效（关联输出格 {key}）",
                        interval=[lo, hi],
                        bound=self.monitor.bounds[(lo, hi)],
                    )
        if verifier is not None:
            touched = [(lo, hi) for _, _, _, lo, hi in patch.receipts]
            try:
                verifier.verify(self.monitor, touched)
            except BadBoundError as exc:
                # 坏上界同样必须让本判读永久失效，并关联监控、身份与区间。
                self._fail(
                    "bad_bound",
                    str(exc),
                    intervals=[list(iv) for iv in touched],
                    patch_receipts=[list(r) for r in patch.receipts],
                )
        merged = self.component.merged(patch)
        return EarlyReading(
            monitor=self.monitor,
            component=merged,
        ).build()

    def _fail(self, code: str, message: str, **extra) -> "EarlyReading":
        info = {
            "code": code,
            "monitor": self.name,
            "identity": list(self.component.identity()),
            "missing": [list(x) for x in self.missing],
            "message": message,
            **extra,
        }
        self.invalidated = True
        self.invalidation = info
        if code == "bad_bound":
            raise BadBoundError(message)
        raise StaleReadingError(message)


@dataclass
class BoundVerifier:
    """用登记的分段输入上界核验实际分片（坏上界必须能被发现）。"""

    a: TensorDesc
    b: TensorDesc

    def verify(self, registry: BoundRegistry, intervals: list[tuple[int, int]]) -> None:
        """逐输出元素、逐区间检查最大乘积绝对值是否超过登记上界。"""
        batch, m, n, k = _validate_quiet(self.a, self.b)
        for lo, hi in intervals:
            bound = None
            for (blo, bhi), value in registry.bounds.items():
                if blo == lo and bhi == hi:
                    bound = value
                    break
            if bound is None:
                continue
            worst = 0.0
            for bi in range(batch):
                ai_b = _broadcast_index(bi, self.a.shape[0])
                bi_b = _broadcast_index(bi, self.b.shape[0])
                for i in range(m):
                    for j in range(n):
                        for kk in range(lo, hi):
                            if self.a.is_nan((ai_b, i, kk)) or self.b.is_nan((bi_b, kk, j)):
                                raise BadBoundError(
                                    f"监控 {registry.name!r} 区间 [{lo}:{hi}) 出现 NaN，"
                                    "与仅含有限输入的登记不符"
                                )
                            if self.a.is_inf((ai_b, i, kk)) or self.b.is_inf((bi_b, kk, j)):
                                raise BadBoundError(
                                    f"监控 {registry.name!r} 区间 [{lo}:{hi}) 出现无穷，"
                                    "与仅含有限输入的登记不符"
                                )
                            av = abs(bits_as_float(self.a.raw_bits((ai_b, i, kk))))
                            bv = abs(bits_as_float(self.b.raw_bits((bi_b, kk, j))))
                            worst = max(worst, av * bv)
            if worst > bound:
                raise BadBoundError(
                    f"监控 {registry.name!r} 的坏上界: 区间 [{lo}:{hi}) 实际最大乘积绝对值 "
                    f"{worst!r} 超过登记 {bound!r}；基于该上界的早期判读失据"
                )


def _validate_quiet(a: TensorDesc, b: TensorDesc):
    from .shard import _validate_shapes

    return _validate_shapes(a, b)
