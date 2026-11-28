"""保存在交换资料中的输入关系。"""

import json
from pathlib import Path
import unittest

import numpy as np


SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cases.json"


class ExchangeTest(unittest.TestCase):
    def test_sample_contract(self):
        d = json.loads(SAMPLE.read_text(encoding="utf-8"))
        for t in (d["A"], d["B"]):
            for h in t["bits"]:
                self.assertEqual(len(bytes.fromhex(h)), 8)
        self.assertLess(d["A"]["strides"][-1], 0)
        self.assertEqual(d["receipts"][0], d["receipts"][2])
        self.assertNotEqual(d["receipts"][0][0], d["receipts"][3][0])
        self.assertGreater(d["plans"]["overlap"][0][1], d["plans"]["overlap"][1][0])
