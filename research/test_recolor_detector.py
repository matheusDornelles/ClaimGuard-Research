import unittest

import numpy as np
from recolor_detector import pair_features


class RecolorFeaturesTest(unittest.TestCase):
    def test_color_change_separates_from_unchanged_pair(self):
        original = np.zeros((32, 32, 3))
        recolored = original.copy()
        recolored[8:24, 8:24, 2] = 1
        self.assertEqual(pair_features(original, original), [0] * 9)
        color_change, strongest_change, *_ = pair_features(original, recolored)
        self.assertGreater(color_change, 0)
        self.assertGreater(strongest_change, color_change)
