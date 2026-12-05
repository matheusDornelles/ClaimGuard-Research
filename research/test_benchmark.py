import itertools
import unittest

import numpy as np

from benchmark import neighbor_iqr, repetition


class RepetitionTest(unittest.TestCase):
    def test_neighbor_iqr(self):
        vectors = [[2, 0], [3, 0], [0, 4], [0, 5], [0, 0]]
        edges = [(0, 1), (1, 2), (2, 3), (3, 4)]
        # Adjacent cosine similarities are 1, 0, 1, 0.
        self.assertAlmostEqual(neighbor_iqr(vectors, edges), 1)
        self.assertAlmostEqual(neighbor_iqr(np.ones((5, 2)), edges), 0)

    def test_exact_shuffle_expectation(self):
        vectors = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])
        edges = [(0, 1), (1, 2), (2, 3)]
        observed = np.mean([vectors[i] @ vectors[j] for i, j in edges])
        shuffled = np.mean([
            vectors[p[i]] @ vectors[p[j]]
            for p in itertools.permutations(range(len(vectors)))
            for i, j in edges
        ])
        self.assertAlmostEqual(repetition(vectors, edges), observed - shuffled)
        self.assertAlmostEqual(repetition(np.ones((4, 2)), edges), 0)


if __name__ == "__main__":
    unittest.main()
