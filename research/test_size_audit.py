import json
from pathlib import Path
import unittest

from size_audit import audit


class SizeAuditTest(unittest.TestCase):
    def test_each_variant_evaluates_the_same_held_out_items(self):
        path = Path(__file__).parent / "results" / "images-features.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        results = audit(rows)
        self.assertEqual({r["generator"] for r in results}, {"FLUX.1-schnell", "SD3-medium"})
        for result in results:
            self.assertEqual(result["sample_counts"], {"train": 60, "calibration": 30, "test": 30})
            for name in ("baseline", "size_only", "without_size"):
                metrics = result[name]
                self.assertEqual((metrics["human"], metrics["generated"]), (15, 15))
                self.assertIn("false_positives", metrics)
                self.assertIn("inconclusive_rate", metrics)
            self.assertGreater(result["size_only"]["roc_auc"], result["without_size"]["roc_auc"])
