import os
import unittest

import numpy as np

from scoring import extract_exp_sticks, load_reference, rolling_background

CU8_XY = os.path.join(os.path.dirname(__file__), "..", "CuSiSe", "Cu8SiS3Se3_long.xy")


def synthetic_scan(step=0.005, seed=11):
    grid = np.arange(13.0, 100.0, step)
    # decaying low-angle tail + mid hump, like the measured CuSiSe background
    background = 8000.0 + 1300.0 * np.exp(-(grid - 13.0) / 3.0) \
        + 800.0 * np.exp(-0.5 * ((grid - 38.0) / 6.0) ** 2)
    centers = np.array([18.3, 29.5, 35.8, 44.2, 58.1, 72.9, 88.4])
    heights = np.array([12000.0, 60000.0, 30000.0, 22000.0, 15000.0, 9000.0, 6000.0])
    peaks = np.zeros_like(grid)
    for c, h in zip(centers, heights):
        peaks += h * np.exp(-0.5 * ((grid - c) / 0.06) ** 2)
    rng = np.random.default_rng(seed)
    noisy = rng.poisson(background + peaks).astype(float)
    return grid, noisy, background, centers


class TestPreprocessing(unittest.TestCase):
    def test_rolling_background_tracks_structured_baseline(self):
        grid, counts, true_bg, centers = synthetic_scan()
        bg = rolling_background(counts, step_deg=0.005)
        off_peak = np.all(np.abs(grid[:, None] - centers[None, :]) > 1.0, axis=1)
        rel_err = np.abs(bg[off_peak] - true_bg[off_peak]) / true_bg[off_peak]
        self.assertLess(np.median(rel_err), 0.02)

    def test_extraction_finds_planted_peaks_and_no_noise(self):
        grid, counts, _, centers = synthetic_scan()
        net = np.clip(counts - rolling_background(counts, step_deg=0.005), 0, None)
        tt, heights = extract_exp_sticks(grid, net)
        self.assertEqual(len(tt), len(centers))
        for c in centers:
            self.assertLess(np.min(np.abs(tt - c)), 0.02)

    def test_min_distance_is_grid_independent(self):
        """The legacy distance=5 meant 0.026 deg on the experimental grid but
        0.25 deg on the simulated grid; degrees must mean degrees everywhere."""
        counts_by_step = {}
        for step in (0.005, 0.02):
            grid, counts, _, _ = synthetic_scan(step=step)
            net = np.clip(counts - rolling_background(counts, step_deg=step), 0, None)
            tt, _ = extract_exp_sticks(grid, net, min_dist_deg=0.1)
            counts_by_step[step] = len(tt)
        self.assertEqual(counts_by_step[0.005], counts_by_step[0.02])

    @unittest.skipUnless(os.path.exists(CU8_XY), "CuSiSe reference data not present")
    def test_real_reference_extraction_includes_doublets(self):
        tt, counts = load_reference(CU8_XY, tt_max=100.874)
        net = np.clip(counts - rolling_background(counts, step_deg=float(np.median(np.diff(tt)))), 0, None)
        peaks_tt, _ = extract_exp_sticks(tt, net, min_dist_deg=0.05)
        # 22 distinct reflections plus resolved Ka2 satellites from ~29.5 deg up
        self.assertGreater(len(peaks_tt), 25)
        self.assertLess(len(peaks_tt), 55)


if __name__ == "__main__":
    unittest.main()
