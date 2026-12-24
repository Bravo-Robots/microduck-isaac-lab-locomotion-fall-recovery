import unittest

import numpy as np

from lab.sampling import assignments, support_score


class SamplingTest(unittest.TestCase):
    def test_keep_all_original_replicas(self):
        group, candidate = assignments(1536, True)
        for k, count in enumerate([8, 8, 8, 24]):
            np.testing.assert_array_equal(
                np.bincount(candidate[group == k]), np.full(32, count)
            )
        for before, after in zip(assignments(1024, False), (group, candidate)):
            np.testing.assert_array_equal(before, after[:1024])
        self.assertTrue(np.all(group[1024:] == 3))

    def test_drag_penalized_per_loaded_foot(self):
        trace = np.zeros((151, 12))
        trace[:, 5] = 1
        trace[:, 10] = 1
        self.assertEqual(support_score(trace, 0), 7)
        trace[:4, 9] = 0.05
        brief = support_score(trace, 0)
        trace[4, 9] = 0.05
        self.assertLess(support_score(trace, 0), brief - 2)
        trace[:, 5] = 0
        self.assertEqual(support_score(trace, 0), 0)
