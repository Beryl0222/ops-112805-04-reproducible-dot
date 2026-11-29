"""凭据、覆盖判定、合并冲突与序列化语义。"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bmmerge import (
    CoverageOverlapError,
    LayoutSegmentError,
    MissingCoverageError,
    RedeliveryMismatchError,
    ShardComponent,
    TensorDesc,
    VersionConflictError,
    compute_shard,
    component_from_dict,
    loads_component,
    dumps_component,
)


def sample_tensors():
    with open(Path(__file__).resolve().parents[1] / "examples" / "cases.json",
              encoding="utf-8") as fh:
        data = json.load(fh)
    return TensorDesc.from_dict(data["A"]), TensorDesc.from_dict(data["B"]), data


class CoverageTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.data = sample_tensors()

    def test_different_partitions_cover_same_logical_axis(self):
        original = [compute_shard(self.a, self.b, tuple(iv), "r1", "left-A", "right-A")
                    for iv in self.data["plans"]["original"]]
        alternate = [compute_shard(self.a, self.b, tuple(iv), "r1", "left-A", "right-A")
                     for iv in self.data["plans"]["alternate"]]

        merged_alt = alternate[0].merged(alternate[1])
        merged_orig = original[0]
        for s in original[1:]:
            merged_orig = merged_orig.merged(s)

        # 不同切分（按通道 vs 按特征等价场景），并集相同即逐位等价。
        self.assertEqual(merged_orig.finalize(), merged_alt.finalize())
        self.assertEqual(merged_orig.covered_intervals(), [(0, 6)])
        self.assertEqual(merged_alt.covered_intervals(), [(0, 6)])
        self.assertEqual(merged_orig.missing_intervals(), [])

    def test_out_of_order_merge_is_associative_and_commutative(self):
        shards = [compute_shard(self.a, self.b, tuple(iv), "r1", "left-A", "right-A")
                  for iv in self.data["plans"]["original"]]
        order_a = shards[2].merged(shards[0]).merged(shards[1])
        order_b = shards[1].merged(shards[2]).merged(shards[0])
        self.assertEqual(order_a.finalize(), order_b.finalize())
        # 合并是纯函数，原部件不被修改。
        self.assertEqual(len(shards[0].receipts), 1)

    def test_strict_redelivery_is_idempotent(self):
        s1 = compute_shard(self.a, self.b, (0, 1), "r1", "left-A", "right-A", receipt_name="r1")
        s1_again = compute_shard(self.a, self.b, (0, 1), "r1", "left-A", "right-A", receipt_name="r1")
        merged = s1.merged(s1_again)  # 严格重送：同一五元组
        self.assertEqual(merged.covered_intervals(), [(0, 1)])
        # 数值未被重复累加：重送后的格状态与首次送达完全相同。
        self.assertEqual(merged.cells[(0, 0, 0)].acc, s1.cells[(0, 0, 0)].acc)

    def test_redelivery_with_different_payload_rejected(self):
        s1 = compute_shard(self.a, self.b, (0, 1), "r1", "left-A", "right-A", receipt_name="r1")
        s2 = compute_shard(self.a, self.b, (1, 3), "r1", "left-A", "right-A", receipt_name="r1")
        # 手工伪造同凭据但不同区间/内容的部件。
        forged = ShardComponent(
            shape=s2.shape, k=s2.k, revision=s2.revision,
            left_id=s2.left_id, right_id=s2.right_id,
            cells=s2.cells, intervals=[(0, 1)],
            receipts=[("r1", "left-A", "right-A", 0, 1)],
        )
        with self.assertRaises(RedeliveryMismatchError):
            s1.merged(forged)

    def test_overlapping_coverage_is_rejected_not_summed(self):
        ov = [compute_shard(self.a, self.b, tuple(iv), "r1", "left-A", "right-A")
              for iv in self.data["plans"]["overlap"]]
        with self.assertRaises(CoverageOverlapError):
            ov[0].merged(ov[1])

    def test_version_conflict_rejected(self):
        s1 = compute_shard(self.a, self.b, (0, 1), "r1", "left-A", "right-A")
        s2 = compute_shard(self.a, self.b, (1, 3), "r2", "left-A", "right-A")
        with self.assertRaises(VersionConflictError):
            s1.merged(s2)
        s3 = compute_shard(self.a, self.b, (1, 3), "r1", "left-X", "right-A")
        with self.assertRaises(VersionConflictError):
            s1.merged(s3)

    def test_out_of_bounds_interval_rejected(self):
        with self.assertRaises(LayoutSegmentError):
            compute_shard(self.a, self.b, (5, 9), "r1", "left-A", "right-A")

    def test_finalize_requires_full_coverage(self):
        partial = compute_shard(self.a, self.b, (0, 3), "r1", "left-A", "right-A")
        self.assertEqual(partial.missing_intervals(), [(3, 6)])
        with self.assertRaises(MissingCoverageError):
            partial.finalize()

    def test_receipts_from_sample_are_classified(self):
        # 资料 receipts：0 与 2 是严格重送；3 是版本冲突；其余按区间身份。
        receipts = self.data["receipts"]
        self.assertEqual(receipts[0], receipts[2])
        self.assertNotEqual(receipts[0][0], receipts[3][0])


class SerializationTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.data = sample_tensors()

    def test_roundtrip_preserves_bit_exact_semantics(self):
        comp = compute_shard(self.a, self.b, (1, 3), "r1", "left-A", "right-A")
        text = dumps_component(comp)
        restored = loads_component(text)
        self.assertEqual(restored.cells, comp.cells)
        self.assertEqual(restored.receipts, comp.receipts)
        self.assertEqual(restored.covered_intervals(), comp.covered_intervals())
        # dict 形式往返也等价。
        via_dict = component_from_dict(json.loads(text))
        self.assertEqual(via_dict.receipts, comp.receipts)
        self.assertEqual(via_dict.cells, comp.cells)

    def test_serialized_shards_merge_after_roundtrip_and_shuffle(self):
        shards = [compute_shard(self.a, self.b, tuple(iv), "r1", "left-A", "right-A")
                  for iv in self.data["plans"]["original"]]
        texts = [dumps_component(s) for s in shards]
        rebuilt = [loads_component(t) for t in reversed(texts)]  # 乱序 + 跨进程
        merged = rebuilt[0]
        for s in rebuilt[1:]:
            merged = merged.merged(s)
        direct = shards[0].merged(shards[1]).merged(shards[2])
        self.assertEqual(merged.finalize(), direct.finalize())

    def test_large_accumulator_hex_has_no_precision_loss(self):
        # 构造会产生超大整数累加器的输入（max * max 量级），确认 hex 往返不丢位。
        dbl_max = "7fefffffffffffff"
        a = TensorDesc((1, 1, 4), 0, (4, 4, 1), (dbl_max, dbl_max, dbl_max, dbl_max))
        b = TensorDesc((1, 4, 1), 0, (4, 1, 0),
                       ("3ff0000000000000",) * 4)
        comp = compute_shard(a, b, (0, 4), "r1")
        restored = loads_component(dumps_component(comp))
        self.assertEqual(restored.cells[(0, 0, 0)].acc, comp.cells[(0, 0, 0)].acc)
        self.assertEqual(restored.finalize(), comp.finalize())


if __name__ == "__main__":
    unittest.main()
