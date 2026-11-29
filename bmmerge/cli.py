"""命令行入口：分片、合并、定稿、早期判读。

所有交换载荷都是确定性 JSON（见 :mod:`bmmerge.serial`），因此跨进程可以
直接用管道/文件传递；本地库调用与 CLI 走完全相同的语义检查。
"""

from __future__ import annotations

import argparse
import json
import sys

from .monitor import BoundRegistry, BoundVerifier, EarlyReading
from .serial import (
    component_from_dict,
    dumps_component,
    dumps_reading,
    loads_component,
)
from .shard import ComponentError, compute_shard
from .tensor import TensorDesc


def _load_case(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_tensors(path: str) -> tuple[TensorDesc, TensorDesc]:
    data = _load_case(path)
    return TensorDesc.from_dict(data["A"]), TensorDesc.from_dict(data["B"])


def cmd_shard(args: argparse.Namespace) -> int:
    a, b = _load_tensors(args.input)
    comp = compute_shard(
        a,
        b,
        (args.lo, args.hi),
        revision=args.revision,
        left_id=args.left_id,
        right_id=args.right_id,
        receipt_name=args.receipt,
    )
    sys.stdout.write(dumps_component(comp))
    sys.stdout.write("\n")
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    comp = None
    for path in args.components:
        with open(path, "r", encoding="utf-8") as fh:
            nxt = loads_component(fh.read())
        comp = nxt if comp is None else comp.merged(nxt)
    sys.stdout.write(dumps_component(comp))
    sys.stdout.write("\n")
    return 0


def cmd_finalize(args: argparse.Namespace) -> int:
    with open(args.component, "r", encoding="utf-8") as fh:
        comp = loads_component(fh.read())
    bits = comp.finalize()
    payload = {
        "schema": "bmmerge-exchange/1",
        "bits": [f"0x{x:016x}" for x in bits],
        "shape": list(comp.shape),
    }
    sys.stdout.write(json.dumps(payload, sort_keys=True))
    sys.stdout.write("\n")
    return 0


def cmd_reading(args: argparse.Namespace) -> int:
    data = _load_case(args.input)
    a, b = TensorDesc.from_dict(data["A"]), TensorDesc.from_dict(data["B"])
    with open(args.component, "r", encoding="utf-8") as fh:
        comp = component_from_dict(json.load(fh))
    monitor = next(m for m in data["monitors"] if m["name"] == args.monitor)
    registry = BoundRegistry.from_monitor(monitor)
    reading = EarlyReading(monitor=registry, component=comp).build()
    if args.verify:
        verifier = BoundVerifier(a, b)
        verifier.verify(registry, comp.covered_intervals())
    sys.stdout.write(dumps_reading(reading))
    sys.stdout.write("\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m bmmerge", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("shard", help="计算一个 K 轴半开区间分片")
    p.add_argument("input", help="含 A/B 张量描述的 JSON")
    p.add_argument("lo", type=int)
    p.add_argument("hi", type=int)
    p.add_argument("--revision", default="r1")
    p.add_argument("--left-id", default=None)
    p.add_argument("--right-id", default=None)
    p.add_argument("--receipt", default=None)
    p.set_defaults(func=cmd_shard)

    p = sub.add_parser("merge", help="按凭据语义合并若干部件 JSON")
    p.add_argument("components", nargs="+")
    p.set_defaults(func=cmd_merge)

    p = sub.add_parser("finalize", help="完整覆盖后单次 RNE 定稿")
    p.add_argument("component")
    p.set_defaults(func=cmd_finalize)

    p = sub.add_parser("reading", help="构造缺片区间早期判读")
    p.add_argument("input", help="含 monitors 的 JSON")
    p.add_argument("component")
    p.add_argument("--monitor", required=True)
    p.add_argument("--verify", action="store_true", help="用原始输入核验登记上界")
    p.set_defaults(func=cmd_reading)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ComponentError as exc:
        sys.stderr.write(f"[bmmerge] {type(exc).__name__}: {exc}\n")
        return 2
    except (ValueError, KeyError) as exc:
        sys.stderr.write(f"[bmmerge] 资料错误: {type(exc).__name__}: {exc}\n")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
