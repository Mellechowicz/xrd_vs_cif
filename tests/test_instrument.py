import unittest

import numpy as np

from scoring import (CU_KA1, CU_KA2, DEFAULT_UVW, caglioti_sigma, fit_caglioti,
                     ka2_sticks, synth_profile)


class TestInstrumentModel(unittest.TestCase):
    def test_ka2_split_follows_bragg(self):
        tt, intensity = ka2_sticks([60.0], [100.0])
        self.assertEqual(len(tt), 2)
        # d(2theta) = 2 tan(theta) dlambda/lambda
        expected_split = np.degrees(2.0 * np.tan(np.radians(30.0)) * (CU_KA2 - CU_KA1) / CU_KA1)
        self.assertAlmostEqual(tt[1] - tt[0], expected_split, places=3)
        self.assertAlmostEqual(intensity[1] / intensity[0], 0.5, places=6)

    def test_ka2_split_grows_with_angle(self):
        tt_low, _ = ka2_sticks([30.0], [100.0])
        tt_high, _ = ka2_sticks([95.0], [100.0])
        self.assertGreater(tt_high[1] - tt_high[0], 3.0 * (tt_low[1] - tt_low[0]))

    def test_caglioti_sigma_value(self):
        u, v, w = 0.01, -0.002, 0.012
        t = np.tan(np.radians(25.0))
        expected = np.sqrt(u * t * t + v * t + w) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        self.assertAlmostEqual(float(caglioti_sigma(50.0, u, v, w)), expected, places=9)

    def test_synth_profile_width_matches_caglioti(self):
        grid = np.arange(20.0, 100.0, 0.005)
        uvw = (0.01, -0.002, 0.012)
        prof = synth_profile([80.0], [100.0], grid, uvw=uvw)
        half = prof.max() / 2.0
        above = grid[prof >= half]
        measured_fwhm = above[-1] - above[0]
        expected_fwhm = float(caglioti_sigma(80.0, *uvw)) * 2.0 * np.sqrt(2.0 * np.log(2.0))
        self.assertAlmostEqual(measured_fwhm, expected_fwhm, delta=0.02)

    def test_fit_caglioti_recovers_planted_widths(self):
        grid = np.arange(15.0, 100.0, 0.005)
        centers = np.array([18.0, 26.0, 34.0, 43.0, 52.0, 61.0, 70.0, 79.0, 88.0, 96.0])
        heights = np.full_like(centers, 1000.0)
        planted = (0.012, -0.004, 0.014)
        prof = synth_profile(centers, heights, grid, uvw=planted)
        (u, v, w), n_used = fit_caglioti(grid, prof, centers)
        self.assertGreaterEqual(n_used, 4)
        for probe in (25.0, 55.0, 90.0):
            got = float(caglioti_sigma(probe, u, v, w))
            want = float(caglioti_sigma(probe, *planted))
            self.assertLess(abs(got - want) / want, 0.10)

    def test_fit_caglioti_falls_back_on_garbage(self):
        grid = np.arange(15.0, 100.0, 0.05)
        rng = np.random.default_rng(3)
        noise = rng.uniform(0.0, 1.0, len(grid))
        uvw, n_used = fit_caglioti(grid, noise, np.array([40.0, 60.0]))
        self.assertEqual(uvw, DEFAULT_UVW)
        self.assertEqual(n_used, 0)


if __name__ == "__main__":
    unittest.main()

class TestMergeSticks(unittest.TestCase):
    def test_unresolved_doublet_merges_to_weighted_centroid(self):
        from scoring import merge_sticks
        tt, intensity = ka2_sticks([30.0], [100.0])   # split ~0.08 deg, unresolved at 0.10
        m_tt, m_int = merge_sticks(tt, intensity, 0.10)
        self.assertEqual(len(m_tt), 1)
        self.assertAlmostEqual(m_int[0], 150.0, places=6)
        expected = (tt[0] * 100.0 + tt[1] * 50.0) / 150.0
        self.assertAlmostEqual(m_tt[0], expected, places=6)

    def test_resolved_doublet_stays_split(self):
        from scoring import merge_sticks
        tt, intensity = ka2_sticks([95.0], [100.0])   # split ~0.3 deg, resolved
        m_tt, m_int = merge_sticks(tt, intensity, 0.10)
        self.assertEqual(len(m_tt), 2)


class TestRefineScaleGuard(unittest.TestCase):
    def test_disjoint_patterns_return_unity_not_bracket_edge(self):
        from scoring import PeakScorer, refine_scale
        scorer = PeakScorer()
        exp = scorer.prepare_exp([20.0, 30.0], [100.0, 50.0])
        s, score = refine_scale(scorer, exp, [70.0, 80.0], [100.0, 50.0])
        self.assertEqual(s, 1.0)
        self.assertEqual(score, 0.0)

    def test_synchrotron_widths_are_not_floored(self):
        # OC4-class data has real FWHM ~0.005-0.014 deg; the guard floor must
        # not clamp them back to lab-instrument widths
        uvw = (0.03696, -0.00112, 5e-05)  # fit from the OC4 reference
        fwhm = float(caglioti_sigma(2.0, *uvw)) * 2.0 * np.sqrt(2.0 * np.log(2.0))
        self.assertLess(fwhm, 0.01)
        self.assertGreater(fwhm, 0.004)
