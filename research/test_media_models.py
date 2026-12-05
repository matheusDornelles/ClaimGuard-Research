import unittest

import numpy as np
from media_models import ABSTAIN, AI, HUMAN, decisions, grouped_split, included


class MediaModelTest(unittest.TestCase):
    def test_generator_holdout_keeps_related_items_together(self):
        rows = [
            {"group": str(group), "generator": generator}
            for group in range(8)
            for generator in ("human", "seen", "heldout")
        ]
        split = grouped_split(rows)
        for row in rows:
            row["split"] = split[row["group"]]

        for partition in ("train", "calibration", "test"):
            generators = {r["generator"] for r in rows if included(r, partition, "heldout")}
            self.assertEqual(generators, {"human", "heldout" if partition == "test" else "seen"})
        self.assertFalse(included({"split": "excluded_duplicate"}, "excluded_duplicate", "heldout"))

    def test_ambiguous_and_out_of_range_inputs_abstain(self):
        predictions = decisions(
            np.array([0.01, 0.5, 0.99, 0.99]), 0.10, np.array([True, True, True, False])
        )
        self.assertEqual(list(predictions), [HUMAN, ABSTAIN, AI, ABSTAIN])
