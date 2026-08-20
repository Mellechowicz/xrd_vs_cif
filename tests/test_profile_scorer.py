import unittest

import numpy as np

from scoring import ProfileScorer


def gaussian_profile(grid, centers, heights, sigma=0.12):
    prof = np.zeros_like(grid)
    for c, h in zip(centers, heights):
        prof += h * np.exp(-0.5 * ((grid - c) / sigma) ** 2)
    return prof


class TestProfileScorer(unittest.TestCase):
    def setUp(self):
        self.grid = np.arange(13.0, 100.0, 0.02)
        self.centers = np.array([18.3, 29.5, 35.8, 44.2, 58.1, 72.9, 88.4])
        self.heights = np.array([30.0, 100.0, 55.0, 40.0, 25.0, 18.0, 12.0])
        self.calc = gaussian_profile(self.grid, self.centers, self.heights)
        self.raw = 9000.0 + 800.0 * self.calc  # counts scale, Poisson-weight source
        self.scorer = ProfileScorer(n_cheb=4)

    def test_self_match_rwp_near_zero(self):
        net = 800.0 * self.calc
        self.assertLess(self.scorer.rwp(net, self.raw, self.calc), 1e-6)

    def test_scale_invariance_of_calc(self):
        net = 800.0 * self.calc
        a = self.scorer.rwp(net, self.raw, self.calc)
        b = self.scorer.rwp(net, self.raw, 17.0 * self.calc)
        self.assertAlmostEqual(a, b, places=9)

    def test_wrong_positions_score_high_rwp(self):
        net = 800.0 * self.calc
        wrong = gaussian_profile(self.grid, self.centers + 1.5, self.heights)
        self.assertGreater(self.scorer.rwp(net, self.raw, wrong), 0.8)

    def test_smooth_residual_background_absorbed_by_chebyshev(self):
        pedestal = 300.0 + 4.0 * (self.grid - 13.0)  # sloping leftover background
        net = 800.0 * self.calc + pedestal
        with_bg = ProfileScorer(n_cheb=4).rwp(net, self.raw, self.calc)
        without_bg = ProfileScorer(n_cheb=0).rwp(net, self.raw, self.calc)
        self.assertLess(with_bg, 0.05)
        self.assertGreater(without_bg, with_bg + 0.02)

    def test_anticorrelated_calc_clamped_to_no_match(self):
        net = 800.0 * self.calc
        inverted = self.calc.max() - self.calc
        r = ProfileScorer(n_cheb=0).rwp(net, self.raw, inverted)
        self.assertGreaterEqual(r, 0.99)

    def test_score_bounds(self):
        net = 800.0 * self.calc
        self.assertLessEqual(self.scorer.score(net, self.raw, self.calc), 1.0)
        self.assertGreaterEqual(self.scorer.score(net, self.raw, np.zeros_like(net)), 0.0)


if __name__ == "__main__":
    unittest.main()
