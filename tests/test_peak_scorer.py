import unittest

import numpy as np

from scoring import PeakScorer, q_of_twotheta


def cubic_sticks(n=12, lo=15.0, hi=95.0, seed=7):
    rng = np.random.default_rng(seed)
    tt = np.sort(rng.uniform(lo, hi, n))
    intensity = rng.uniform(5.0, 100.0, n)
    return tt, intensity


class TestPeakScorer(unittest.TestCase):
    def setUp(self):
        self.scorer = PeakScorer()
        self.tt, self.intensity = cubic_sticks()

    def test_self_match_is_one(self):
        s = self.scorer.score(self.tt, self.intensity, self.tt, self.intensity)
        self.assertAlmostEqual(s, 1.0, places=6)

    def test_lattice_error_decays_strictly_monotonically(self):
        """The legacy score was flat to 4 decimals for 0-0.3 deg shifts. The v2
        kernel must decay for every increase in relative lattice error."""
        exp = self.scorer.prepare_exp(self.tt, self.intensity)
        q0 = q_of_twotheta(self.tt, self.scorer.wavelength)
        scores = [self.scorer.score_prepared(exp, q0 / (1.0 + eps), self.intensity)
                  for eps in (0.0, 0.001, 0.002, 0.004, 0.008)]
        for a, b in zip(scores, scores[1:]):
            self.assertGreater(a, b + 1e-4)
        self.assertAlmostEqual(scores[0], 1.0, places=6)

    def test_one_to_one_prevents_double_counting(self):
        """Two experimental peaks may not both claim the same theoretical stick
        (the legacy matcher let all 38 ref peaks collapse onto 22 sim peaks)."""
        exp_tt = np.array([40.00, 40.02])
        exp_int = np.array([50.0, 50.0])
        s = self.scorer.score(exp_tt, exp_int, np.array([40.0]), np.array([100.0]))
        # numerator can use at most one pairing: sqrt(50*100); den = sqrt(100)*sqrt(100)
        self.assertLess(s, 0.72)
        self.assertGreater(s, 0.68)

    def test_spurious_theoretical_peak_costs_score(self):
        base = self.scorer.score(self.tt, self.intensity, self.tt, self.intensity)
        extra_tt = np.append(self.tt, 55.5)
        extra_int = np.append(self.intensity, 80.0)
        s = self.scorer.score(self.tt, self.intensity, extra_tt, extra_int)
        self.assertLess(s, base - 0.02)

    def test_missing_strong_reflection_costs_score(self):
        strongest = int(np.argmax(self.intensity))
        keep = np.ones(len(self.tt), dtype=bool)
        keep[strongest] = False
        s = self.scorer.score(self.tt, self.intensity, self.tt[keep], self.intensity[keep])
        self.assertLess(s, 0.93)

    def test_high_angle_more_tolerant_of_fixed_2theta_error(self):
        """A fixed 0.2 deg error corresponds to a smaller relative lattice error
        at high angle (d2theta = 2 tan(theta) dd/d), so it must cost less there."""
        low = self.scorer.score([20.0], [100.0], [20.2], [100.0])
        high = self.scorer.score([90.0], [100.0], [90.2], [100.0])
        self.assertGreater(high, low)

    def test_near_symmetry(self):
        tt_shift = self.tt * 1.0005
        ab = self.scorer.score(self.tt, self.intensity, tt_shift, self.intensity)
        ba = self.scorer.score(tt_shift, self.intensity, self.tt, self.intensity)
        self.assertLess(abs(ab - ba), 0.02)

    def test_empty_sides_score_zero(self):
        self.assertEqual(self.scorer.score([], [], self.tt, self.intensity), 0.0)
        self.assertEqual(self.scorer.score(self.tt, self.intensity, [], []), 0.0)


if __name__ == "__main__":
    unittest.main()
