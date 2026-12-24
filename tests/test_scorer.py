"""Run with python tests/test_scorer.py. Requires the downloaded offline files."""
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "local/models/bert-base-int8"
SERVER = ROOT / "server/bert_server.py"


class ScorerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys, "argv", [str(SERVER), str(MODEL), "0"]):
            cls.scorer = runpy.run_path(str(SERVER))

    def test_decoder(self):
        # Reference full-vocabulary inference with a padded row and a filled prefix.
        rows = [("想在去", 1, 2, ""), ("去芮氏旅行", 1, 3, ""), ("去芮氏旅行", 1, 3, "瑞")]
        masked = self.scorer["run_masked"]
        optimized = masked("昨天", rows)
        if self.scorer["masked_only"]:
            stock = ort.InferenceSession(str(MODEL / "model_int8.onnx"),
                                         self.scorer["options"], providers=["CPUExecutionProvider"])
            with patch.dict(masked.__globals__, masked_only=False, session=stock):
                reference = masked("昨天", rows)
            for actual, expected in zip(optimized, reference):
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-4)
        else:
            print("Stock model only. Run server/optimize_model.py for decoder parity.")
        self.assertEqual([len(p) for p in optimized], [1, 2, 2])
        for scores in optimized:
            np.testing.assert_allclose(np.exp(scores).sum(axis=-1), 1, atol=1e-5)

    def test_protected_options(self):
        for original, other in [("老闆", "老板"), ("這裡", "這里"), ("下週", "下周"),
                                ("你好", "妳好"), ("她們", "他們")]:
            q = {"keep": "keep", "criteria": {"keep": original, "other": other}}
            answer = self.scorer["answer"]("", {"p": q})["p"]
            self.assertEqual(answer["choice"], "keep")
            self.assertAlmostEqual(answer["probabilities"]["keep"], 1)
        self.assertFalse(self.scorer["protected"]("周", "週"))
        self.assertFalse(self.scorer["protected"]("木板", "木版"))

    def test_invalid_length(self):
        q = {"keep": "a", "criteria": {"a": "原句", "b": "多一字"}}
        with self.assertRaisesRegex(ValueError, "equal length"):
            self.scorer["answer"]("", {"p": q})

    def test_early_exit_still_requests_a_page(self):
        suspects = self.scorer["suspects"]
        with patch.dict(suspects.__globals__, run_masked=self.fake_scores):
            self.calls = 0
            offsets, better = suspects("", "在")
            self.assertEqual((offsets, better, self.calls), ([0], "再", 1))
            self.calls = 0
            offsets, better = suspects("", "在在")
            self.assertEqual(offsets, [0, 1])
            self.assertGreater(self.calls, 1)

    def test_budget_keeps_first_scan_and_stops_rescanning(self):
        suspects = self.scorer["suspects"]
        with patch.dict(suspects.__globals__, run_masked=self.fake_scores, SCAN_BUDGET=1):
            self.calls = 0
            offsets, better = suspects("", "在在")
            # Single masks / adjacent pairs in one batch, then conditional second characters.
            self.assertEqual((offsets, better, self.calls), ([0, 1], "再再", 2))

    def fake_scores(self, context, rows):
        self.calls += 1
        scores = np.zeros((2, len(self.scorer["vocab"])), dtype=np.float32)
        scores[:, self.scorer["vocab"]["再"]] = 5
        return [scores[:end - start] for _, start, end, _ in rows]


if __name__ == "__main__":
    unittest.main()
