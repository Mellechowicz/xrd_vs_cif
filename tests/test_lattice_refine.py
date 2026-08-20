import unittest

import numpy as np

from scoring import PeakScorer, m20, q_of_twotheta, refine_scale


def scaled_twotheta(tt, s, wavelength=1.540598):
    """Peak positions after every d-spacing is multiplied by s."""
    sin_theta = np.sin(np.radians(np.asarray(tt) / 2.0)) / s
    return 2.0 * np.degrees(np.arcsin(np.clip(sin_theta, -1.0, 1.0)))


class TestLatticeRefine(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(23)
        self.tt = np.sort(rng.uniform(15.0, 95.0, 15))
        self.intensity = rng.uniform(5.0, 100.0, 15)
        self.scorer = PeakScorer()

    def test_recovers_planted_scale(self):
        for s_true in (0.987, 1.0, 1.013):
            exp_tt = scaled_twotheta(self.tt, s_true)
            exp = self.scorer.prepare_exp(exp_tt, self.intensity)
            s, score = refine_scale(self.scorer, exp, self.tt, self.intensity)
            self.assertLess(abs(s - s_true), 1e-3, msg=f"planted {s_true}, got {s}")
            self.assertGreater(score, 0.99)

    def test_refined_beats_unrefined(self):
        exp_tt = scaled_twotheta(self.tt, 1.008)
        exp = self.scorer.prepare_exp(exp_tt, self.intensity)
        unrefined = self.scorer.score_prepared(
            exp, q_of_twotheta(self.tt, self.scorer.wavelength), self.intensity)
        _, refined = refine_scale(self.scorer, exp, self.tt, self.intensity)
        self.assertGreater(refined, unrefined + 0.2)

    def test_m20_separates_right_from_wrong_lattice(self):
        rng = np.random.default_rng(5)
        obs = self.tt + rng.normal(0.0, 0.01, len(self.tt))
        good = m20(obs, self.tt, 1.540598)
        bad = m20(obs, scaled_twotheta(self.tt, 1.03), 1.540598)
        self.assertGreater(good, 10.0)
        self.assertGreater(good, 5.0 * bad)


if __name__ == "__main__":
    unittest.main()
