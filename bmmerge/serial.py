"""跨进程交换的确定性 JSON 序列化。

凭据语义不随进程边界改变：同一部件序列化后反序列化、乱序合并、被不同
切分方式消费，结果一致。大整数累加器用带符号十六进制字符串承载，避免
JSON 数字精度损失；所有键顺序固定，负载可直接做内容指纹比对。
"""

from __future__ import annotations

import json

from .monitor import BoundRegistry, CellInterval, EarlyReading
from .shard import Cell, ShardComponent

SCHEMA = "bmmerge-exchange/1"


def _cell_key(key: tuple[int, int, int]) -> str:
    return f"{key[0]}:{key[1]}:{key[2]}"


def _parse_cell_key(token: str) -> tuple[int, int, int]:
    a, b, c = token.split(":")
    return int(a), int(b), int(c)


def component_to_dict(comp: ShardComponent) -> dict:
    return {
        "schema": SCHEMA,
        "shape": list(comp.shape),
        "k": comp.k,
        "revision": comp.revision,
        "left_id": comp.left_id,
        "right_id": comp.right_id,
        "intervals": [list(iv) for iv in comp.intervals],
        "receipts": [list(r) for r in comp.receipts],
        "cells": {
            _cell_key(key): comp.cells[key].to_dict()
            for key in sorted(comp.cells)
        },
    }


def component_from_dict(d: dict) -> ShardComponent:
    if d.get("schema") != SCHEMA:
        raise ValueError(f"不支持的交换 schema: {d.get('schema')!r}，期望 {SCHEMA!r}")
    cells = {
        _parse_cell_key(token): Cell.from_dict(payload)
        for token, payload in d["cells"].items()
    }
    receipts = [tuple(r) for r in d["receipts"]]
    intervals = [tuple(iv) for iv in d["intervals"]]
    return ShardComponent(
        shape=tuple(d["shape"]),
        k=int(d["k"]),
        revision=str(d["revision"]),
        left_id=str(d["left_id"]),
        right_id=str(d["right_id"]),
        cells=cells,
        intervals=intervals,
        receipts=receipts,
    )


def dumps_component(comp: ShardComponent) -> str:
    return json.dumps(component_to_dict(comp), sort_keys=True, separators=(",", ":"))


def loads_component(text: str) -> ShardComponent:
    return component_from_dict(json.loads(text))


def registry_to_dict(registry: BoundRegistry) -> dict:
    return {
        "name": registry.name,
        "threshold": registry.threshold,
        "max_abs_missing": {
            f"{lo}:{hi}": bound for (lo, hi), bound in sorted(registry.bounds.items())
        },
        "finite_only": registry.finite_only,
    }


def registry_from_dict(d: dict) -> BoundRegistry:
    return BoundRegistry(
        name=str(d["name"]),
        threshold=float(d["threshold"]),
        bounds={
            tuple(map(int, key.split(":"))): float(value)
            for key, value in d["max_abs_missing"].items()
        },
        finite_only=bool(d.get("finite_only", True)),
    )


def reading_to_dict(reading: EarlyReading) -> dict:
    return {
        "schema": SCHEMA,
        "monitor": registry_to_dict(reading.monitor),
        "component": component_to_dict(reading.component),
        "missing": [list(iv) for iv in reading.missing],
        "invalidated": reading.invalidated,
        "invalidation": reading.invalidation,
        "intervals": {
            _cell_key(key): {
                "lower": f"0x{reading.intervals[key].lower_bits:016x}",
                "upper": f"0x{reading.intervals[key].upper_bits:016x}",
                "classification": reading.intervals[key].classification,
                "reason": reading.intervals[key].reason,
            }
            for key in sorted(reading.intervals)
        },
    }


def reading_from_dict(d: dict) -> EarlyReading:
    if d.get("schema") != SCHEMA:
        raise ValueError(f"不支持的交换 schema: {d.get('schema')!r}，期望 {SCHEMA!r}")
    registry = registry_from_dict(d["monitor"])
    component = component_from_dict(d["component"])
    reading = EarlyReading(
        monitor=registry,
        component=component,
        missing=[tuple(iv) for iv in d.get("missing", [])],
        invalidated=bool(d.get("invalidated", False)),
        invalidation=d.get("invalidation"),
    )
    reading.intervals = {
        _parse_cell_key(token): CellInterval(
            lower_bits=int(payload["lower"], 16),
            upper_bits=int(payload["upper"], 16),
            classification=payload["classification"],
            reason=payload["reason"],
        )
        for token, payload in d.get("intervals", {}).items()
    }
    return reading


def dumps_reading(reading: EarlyReading) -> str:
    return json.dumps(reading_to_dict(reading), sort_keys=True, separators=(",", ":"))


def loads_reading(text: str) -> EarlyReading:
    return reading_from_dict(json.loads(text))
