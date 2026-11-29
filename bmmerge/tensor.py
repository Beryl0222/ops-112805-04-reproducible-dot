"""非连续张量描述与输入指纹。

布局严格按资料：元素位置 = ``offset + sum(index[d] * strides[d])``，
允许只读负步长、零步长（广播）和跨维重叠。``bits`` 是底层缓冲的十六进制
无符号 binary64 位模式，逻辑张量只持有描述符，不复制缓冲。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .ieee754 import classify_bits, finite_to_scaled, is_inf_bits, is_nan_bits


@dataclass(frozen=True)
class TensorDesc:
    """一个只读张量的完整描述。

    :param shape: 逻辑形状，A 为 ``(batch, row, k)``，B 为 ``(batch, k, col)``。
    :param offset: 逻辑原点 (0,0,0) 在底层缓冲中的元素下标。
    :param strides: 每维元素步长，可为负或零。
    :param bits: 底层缓冲，每个元素是 16 个字符的十六进制 binary64 位模式。
    """

    shape: tuple[int, ...]
    offset: int
    strides: tuple[int, ...]
    bits: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.shape) != 3 or len(self.strides) != 3:
            raise ValueError("batch 矩阵乘描述符必须是三维 (batch, ..., ...)")
        if any(s < 0 for s in self.shape):
            raise ValueError("shape 维度必须非负")
        n = len(self.bits)
        # 枚举所有角点组合，校验全部可达下标落在缓冲内（含负/零步长）。
        if all(s > 0 for s in self.shape):
            for idx0 in (0, self.shape[0] - 1):
                for idx1 in (0, self.shape[1] - 1):
                    for idx2 in (0, self.shape[2] - 1):
                        pos = self.offset + (
                            idx0 * self.strides[0]
                            + idx1 * self.strides[1]
                            + idx2 * self.strides[2]
                        )
                        if not 0 <= pos < n:
                            raise ValueError(
                                f"逻辑下标 ({idx0},{idx1},{idx2}) -> 缓冲位置 {pos} 越界"
                                f"（缓冲长度 {n}）"
                            )
        # 位模式合法性提前失败，避免计算中途才暴露坏资料。
        for h in self.bits:
            if len(h) != 16:
                raise ValueError(f"位模式必须是 16 个十六进制字符: {h!r}")
            int(h, 16)

    # ---- 构造帮助 -------------------------------------------------------

    @classmethod
    def from_dict(cls, d: dict) -> "TensorDesc":
        return cls(
            shape=tuple(int(x) for x in d["shape"]),
            offset=int(d["offset"]),
            strides=tuple(int(x) for x in d["strides"]),
            bits=tuple(d["bits"]),
        )

    def to_dict(self) -> dict:
        return {
            "shape": list(self.shape),
            "offset": self.offset,
            "strides": list(self.strides),
            "bits": list(self.bits),
        }

    # ---- 访问 -----------------------------------------------------------

    def buffer_pos(self, idx: tuple[int, int, int]) -> int:
        return (
            self.offset
            + idx[0] * self.strides[0]
            + idx[1] * self.strides[1]
            + idx[2] * self.strides[2]
        )

    def raw_bits(self, idx: tuple[int, int, int]) -> int:
        return int(self.bits[self.buffer_pos(idx)], 16)

    def classify(self, idx: tuple[int, int, int]) -> str:
        return classify_bits(self.raw_bits(idx))

    def is_nan(self, idx: tuple[int, int, int]) -> bool:
        return is_nan_bits(self.raw_bits(idx))

    def is_inf(self, idx: tuple[int, int, int]) -> bool:
        return is_inf_bits(self.raw_bits(idx))

    def scaled_finite(self, idx: tuple[int, int, int]) -> int:
        """有限元素 -> 带符号 unit-scale 整数；非有限元素调用方需先分流。"""
        return finite_to_scaled(self.raw_bits(idx))

    # ---- 指纹 -----------------------------------------------------------

    def fingerprint(self) -> str:
        """对完整描述（布局 + 全部位模式）计算稳定的 SHA-256 指纹。"""
        h = hashlib.sha256()
        h.update(repr((self.shape, self.offset, self.strides)).encode("utf-8"))
        for token in self.bits:
            h.update(bytes.fromhex(token))
        return h.hexdigest()
