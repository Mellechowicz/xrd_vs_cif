import unittest
from argparse import Namespace

from screening import resolve_instrument
from scoring import CU_KA1


def args(**overrides):
    base = {"wavelength": None, "no_ka2": False, "peak_min_dist": None, "pos_tol_inst": None}
    base.update(overrides)
    return Namespace(**base)


class TestResolveInstrument(unittest.TestCase):
    def test_default_is_cu_calibration(self):
        a = resolve_instrument(args())
        self.assertEqual(a.wavelength, 1.54059)
        self.assertFalse(a.no_ka2)
        self.assertEqual(a.peak_min_dist, 0.10)
        self.assertEqual(a.pos_tol_inst, 0.02)

    def test_cu_band_wavelengths_keep_cu_defaults_exactly(self):
        """Bit-identical historical behavior for Ka1, Ka2, and the weighted
        average — no rescaling inside the band."""
        for wl in (1.540598, 1.544426, 1.54185, 1.54059):
            a = resolve_instrument(args(wavelength=wl))
            self.assertFalse(a.no_ka2, wl)
            self.assertEqual(a.peak_min_dist, 0.10, wl)
            self.assertEqual(a.pos_tol_inst, 0.02, wl)

    def test_synchrotron_wavelength_disables_ka2_and_scales(self):
        a = resolve_instrument(args(wavelength=0.1652))
        self.assertTrue(a.no_ka2)
        scale = 0.1652 / CU_KA1
        self.assertAlmostEqual(a.peak_min_dist, 0.10 * scale, places=6)
        self.assertAlmostEqual(a.pos_tol_inst, 0.02 * scale, places=6)

    def test_mo_ka_scales_too(self):
        a = resolve_instrument(args(wavelength=0.7107))
        self.assertTrue(a.no_ka2)
        self.assertAlmostEqual(a.peak_min_dist, 0.10 * 0.7107 / CU_KA1, places=6)

    def test_explicit_flags_always_win(self):
        a = resolve_instrument(args(wavelength=0.1652, peak_min_dist=0.05, pos_tol_inst=0.01))
        self.assertTrue(a.no_ka2)  # ka2 still auto-off: simulating Cu Ka2 at 0.1652 A is never right
        self.assertEqual(a.peak_min_dist, 0.05)
        self.assertEqual(a.pos_tol_inst, 0.01)

    def test_explicit_no_ka2_in_cu_band_is_respected(self):
        a = resolve_instrument(args(wavelength=1.5406, no_ka2=True))
        self.assertTrue(a.no_ka2)
        self.assertEqual(a.peak_min_dist, 0.10)


if __name__ == "__main__":
    unittest.main()
