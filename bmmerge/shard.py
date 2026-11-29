"""K 轴分片计算与可合并部件。

一个 :class:`ShardComponent` 只持有每个输出格的四类状态：

``acc``（scale 2**-2148 下的带符号大整数，全部有限乘积的精确和）、
``nan``、``inf_pos``、``inf_neg``。它不保留任何单个乘积，也没有与指数
范围或项数挂钩的近似参数。合并分片就是整数相加与标志位或，天然满足
乱序、结合、交换；不同切分（按通道/按特征）只要区间并集相同即等价。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .ieee754 import (
    QNAN_BITS,
    TIES_TO_EVEN,
    finalize_acc_sum,
)
from .tensor import TensorDesc


class ComponentError(Exception):
    """部件合并/定稿类错误的基类。"""


class CoverageOverlapError(ComponentError):
    """两个非同一凭据的分片在 K 轴上覆盖重叠。"""


class VersionConflictError(ComponentError):
    """数值修订或左右输入指纹不一致，贡献来源冲突。"""


class RedeliveryMismatchError(ComponentError):
    """同一凭据的严格重送，但承载的数值内容不一致。"""


class LayoutSegmentError(ComponentError):
    """分片区间越界，或部件缺少布局段/输出格。"""


class MissingCoverageError(ComponentError):
    """定稿/判读时 K 轴仍有未覆盖区间。"""


def _merge_intervals(existing: list[tuple[int, int]], lo: int, hi: int) -> list[tuple[int, int]]:
    out = list(existing)
    out.append((lo, hi))
    out.sort()
    merged: list[tuple[int, int]] = []
    for a, b in out:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _intervals_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return max(a[0], b[0]) < min(a[1], b[1])


@dataclass
class Cell:
    """单个输出格的可合并精确状态。"""

    acc: int = 0
    nan: bool = False
    inf_pos: bool = False
    inf_neg: bool = False

    def add_flags(self, nan: bool, inf_pos: bool, inf_neg: bool) -> None:
        self.nan = self.nan or nan
        self.inf_pos = self.inf_pos or inf_pos
        self.inf_neg = self.inf_neg or inf_neg

    def merged(self, other: "Cell") -> "Cell":
        return Cell(
            acc=self.acc + other.acc,
            nan=self.nan or other.nan,
            inf_pos=self.inf_pos or other.inf_pos,
            inf_neg=self.inf_neg or other.inf_neg,
        )

    def to_dict(self) -> dict:
        return {
            "acc": _signed_hex(self.acc),
            "nan": self.nan,
            "inf_pos": self.inf_pos,
            "inf_neg": self.inf_neg,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Cell":
        return cls(
            acc=int(d["acc"], 16),
            nan=bool(d["nan"]),
            inf_pos=bool(d["inf_pos"]),
            inf_neg=bool(d["inf_neg"]),
        )


def _signed_hex(n: int) -> str:
    if n < 0:
        return "-0x" + format(-n, "x")
    return "0x" + format(n, "x")


def _broadcast_index(b: int, batch_size: int) -> int:
    return 0 if batch_size == 1 else b


def _validate_shapes(a: TensorDesc, b: TensorDesc) -> tuple[int, int, int, int]:
    ba, m, ka = a.shape
    bb, kb, n = b.shape
    if ka != kb:
        raise LayoutSegmentError(f"收缩轴长度不一致: A.k={ka} != B.k={kb}")
    if ba != bb and ba != 1 and bb != 1:
        raise LayoutSegmentError(f"batch 维不可广播: A.batch={ba}, B.batch={bb}")
    return max(ba, bb), m, n, ka


def compute_shard(
    a: TensorDesc,
    b: TensorDesc,
    interval: tuple[int, int],
    revision: str,
    left_id: str | None = None,
    right_id: str | None = None,
    receipt_name: str | None = None,
) -> ShardComponent:
    """计算 K 轴半开区间 ``interval = [lo, hi)`` 上的批矩阵乘部件。

    输入按资料的 offset/strides 现场寻址，支持负步长、零步长广播。
    每个有限乘积在 scale 2**-2148 下是整数，逐格精确累加；NaN、
    0×∞、双向无穷等只记录标志位，留待定稿时按资料固定规则裁决。
    """
    batch, m, n, k = _validate_shapes(a, b)
    lo, hi = interval
    if not (0 <= lo <= hi <= k):
        raise LayoutSegmentError(
            f"分片区间 [{lo},{hi}) 越出收缩轴 [0,{k})，布局段缺失或非法"
        )

    cells: dict[tuple[int, int, int], Cell] = {
        (bi, i, j): Cell() for bi in range(batch) for i in range(m) for j in range(n)
    }

    for bi in range(batch):
        ai_b = _broadcast_index(bi, a.shape[0])
        bi_b = _broadcast_index(bi, b.shape[0])
        for i in range(m):
            for j in range(n):
                cell = cells[(bi, i, j)]
                for kk in range(lo, hi):
                    abit = a.raw_bits((ai_b, i, kk))
                    bbit = b.raw_bits((bi_b, kk, j))
                    _accumulate_product(cell, abit, bbit)

    receipt = (
        receipt_name if receipt_name is not None else f"shard-{lo}:{hi}",
        left_id if left_id is not None else a.fingerprint(),
        right_id if right_id is not None else b.fingerprint(),
        lo,
        hi,
    )
    return ShardComponent(
        shape=(batch, m, n),
        k=k,
        revision=revision,
        left_id=receipt[1],
        right_id=receipt[2],
        cells=cells,
        intervals=[(lo, hi)] if lo < hi else [],
        receipts=[receipt],
    )


def _accumulate_product(cell: Cell, abit: int, bbit: int) -> None:
    """把单个 binary64 乘积按实数语义并入格状态。"""
    from .ieee754 import classify_bits, finite_to_scaled

    kind_a = classify_bits(abit)
    kind_b = classify_bits(bbit)

    if kind_a == "nan" or kind_b == "nan":
        cell.nan = True
        return

    a_zero = kind_a == "finite" and (abit & 0x7FFFFFFFFFFFFFFF) == 0
    b_zero = kind_b == "finite" and (bbit & 0x7FFFFFFFFFFFFFFF) == 0
    a_inf = kind_a == "inf"
    b_inf = kind_b == "inf"

    if (a_zero and b_inf) or (b_zero and a_inf):
        # 资料：0 乘无穷 -> 固定安静 NaN。
        cell.nan = True
        return

    if a_inf or b_inf:
        sign_a_neg = bool(abit & (1 << 63))
        sign_b_neg = bool(bbit & (1 << 63))
        if sign_a_neg ^ sign_b_neg:
            cell.inf_neg = True
        else:
            cell.inf_pos = True
        return

    ma = finite_to_scaled(abit)
    mb = finite_to_scaled(bbit)
    # 有限积在 2^-2148 scale 下恰为整数；含零输入时乘积自然为 0。
    cell.acc += ma * mb


@dataclass
class ShardComponent:
    """可序列化、可乱序合并的分片部件。"""

    shape: tuple[int, int, int]
    k: int
    revision: str
    left_id: str
    right_id: str
    cells: dict[tuple[int, int, int], Cell]
    intervals: list[tuple[int, int]] = field(default_factory=list)
    receipts: list[tuple] = field(default_factory=list)

    # ---- 覆盖与身份 -----------------------------------------------------

    def covered_intervals(self) -> list[tuple[int, int]]:
        """返回排序后的不交半开覆盖区间。"""
        merged: list[tuple[int, int]] = []
        for a, b in sorted(self.intervals):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        return merged

    def missing_intervals(self) -> list[tuple[int, int]]:
        """相对完整收缩轴 ``[0, k)`` 尚未覆盖的半开区间。"""
        covered = self.covered_intervals()
        missing: list[tuple[int, int]] = []
        cursor = 0
        for lo, hi in covered:
            if lo > cursor:
                missing.append((cursor, lo))
            cursor = max(cursor, hi)
        if cursor < self.k:
            missing.append((cursor, self.k))
        return missing

    def is_complete(self) -> bool:
        return not self.missing_intervals()

    def identity(self) -> tuple[str, str, str]:
        return self.revision, self.left_id, self.right_id

    # ---- 合并 -----------------------------------------------------------

    def merged(self, other: "ShardComponent") -> "ShardComponent":
        """返回合并后的新部件；本对象不被修改。

        检查顺序固定为：数值版本/输入指纹 -> 区间身份（严格重送/重叠）。
        任何冲突都显式报错，绝不靠数值求和掩盖。
        """
        if self.identity() != other.identity():
            raise VersionConflictError(
                "贡献版本冲突: "
                f"本部件 {self.identity()} vs 传入 {other.identity()}"
            )
        if self.shape != other.shape or self.k != other.k:
            raise LayoutSegmentError(
                f"布局段不一致: {self.shape}/{self.k} vs {other.shape}/{other.k}"
            )

        existing_receipts = list(self.receipts)
        existing_intervals = list(self.intervals)
        new_cells = {key: Cell(c.acc, c.nan, c.inf_pos, c.inf_neg)
                     for key, c in self.cells.items()}
        new_intervals = list(self.intervals)

        for receipt in other.receipts:
            _, _, _, lo, hi = receipt
            same = [r for r in existing_receipts if r == receipt]
            if same:
                # 严格重送：凭据五元组完全相同。承载内容必须逐位一致。
                if not self._same_payload(other, lo, hi):
                    raise RedeliveryMismatchError(
                        f"严格重送凭据 {receipt} 的数值内容与首次送达不一致"
                    )
                continue
            if any(_intervals_overlap((lo, hi), iv) for iv in existing_intervals):
                raise CoverageOverlapError(
                    f"分片 [{lo},{hi}) 与已覆盖区间相交，"
                    "重叠覆盖不能通过求和合并"
                )
            existing_receipts.append(receipt)
            existing_intervals.append((lo, hi))
            new_intervals.append((lo, hi))
            for key, cell in other.cells.items():
                if key not in new_cells:
                    raise LayoutSegmentError(f"传入部件缺少输出格 {key} 的布局段")
                new_cells[key] = new_cells[key].merged(cell)

        for key in other.cells:
            if key not in self.cells:
                raise LayoutSegmentError(f"传入部件携带未知输出格 {key}")

        return ShardComponent(
            shape=self.shape,
            k=self.k,
            revision=self.revision,
            left_id=self.left_id,
            right_id=self.right_id,
            cells=new_cells,
            intervals=new_intervals,
            receipts=existing_receipts,
        )

    def _same_payload(self, other: "ShardComponent", lo: int, hi: int) -> bool:
        # 重送合法性按凭据判定；两个部件在该区间上的格状态必须逐位相同。
        if set(self.cells) != set(other.cells):
            return False
        for key in self.cells:
            a = self.cells[key]
            b = other.cells[key]
            if (a.acc, a.nan, a.inf_pos, a.inf_neg) != (b.acc, b.nan, b.inf_pos, b.inf_neg):
                return False
        return True

    # ---- 定稿 -----------------------------------------------------------

    def finalize(self) -> list[int]:
        """完整覆盖后每个输出格只舍入一次，返回行主序 binary64 位模式。"""
        missing = self.missing_intervals()
        if missing:
            raise MissingCoverageError(
                f"收缩轴仍缺片 {_fmt_intervals(missing)}，不能定稿"
            )
        batch, m, n = self.shape
        out: list[int] = []
        for bi in range(batch):
            for i in range(m):
                for j in range(n):
                    out.append(self._finalize_cell(self.cells[(bi, i, j)]))
        return out

    @staticmethod
    def _finalize_cell(cell: Cell) -> int:
        if cell.nan:
            # NaN、0×∞、双向无穷同现 -> 固定安静 NaN。
            return QNAN_BITS
        if cell.inf_pos or cell.inf_neg:
            if cell.inf_pos and cell.inf_neg:
                return QNAN_BITS
            return 0xFFF0000000000000 if cell.inf_neg else 0x7FF0000000000000
        # 精确有限和直接映射到 binary64 网格，全程只做这一次 RNE 舍入。
        return finalize_acc_sum(cell.acc, TIES_TO_EVEN)


def _fmt_intervals(intervals: list[tuple[int, int]]) -> str:
    return ", ".join(f"[{lo}:{hi})" for lo, hi in intervals)
