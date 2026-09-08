import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from screening import _read_ledger, _ref_list  # noqa: E402

CIF = os.path.join(REPO, "CuSiSe", "Cu8SiS3Se3_refined.cif")
XY = os.path.join(REPO, "CuSiSe", "Cu8SiS3Se3_long.xy")
HAS_DATA = os.path.exists(CIF) and os.path.exists(XY)


class TestRefList(unittest.TestCase):
    def test_string_and_list(self):
        self.assertEqual(_ref_list("a.xy"), ["a.xy"])
        self.assertEqual(_ref_list(["a.xy", "b.xy"]), ["a.xy", "b.xy"])


class TestMultiRefLedger(unittest.TestCase):
    def test_read_multi_ref_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ledger.txt")
            with open(path, "w") as f:
                f.write("# rsfc screen ledger v2\n")
                f.write('# config: {"score": "v2"}\n')
                f.write("# columns: seed  status  overall  s_prof  s_peak  ref  per_ref_overall  formula\n")
                f.write("# refs: 0=a.xy 1=b.xy\n")
                f.write("     3  ok    0.800000  0.700000  0.900000  b.xy  0.500000,0.800000  Cu4 Si1\n")
                f.write("     4  fail  -  -  -  -\n")
            done, ok_rows, stamp = _read_ledger(path)
            self.assertEqual(done, {3, 4})
            self.assertEqual(len(ok_rows), 1)
            overall, seed, prof, peak, formula = ok_rows[0]
            self.assertEqual((overall, seed, prof, peak), (0.8, 3, 0.7, 0.9))
            self.assertEqual(formula, "Cu4 Si1")  # ref columns must not leak in

    def test_read_single_ref_rows_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ledger.txt")
            with open(path, "w") as f:
                f.write("# columns: seed  status  overall  s_prof  s_peak  formula\n")
                f.write("     7  ok    0.600000  0.500000  0.700000  Cu4 Si1\n")
            _, ok_rows, _ = _read_ledger(path)
            self.assertEqual(ok_rows[0], (0.6, 7, 0.5, 0.7, "Cu4 Si1"))


@unittest.skipUnless(HAS_DATA, "CuSiSe input data not present")
class TestMultiRefScreen(unittest.TestCase):
    def test_two_references_best_wins(self):
        """A shifted copy of the reference must lose to the original for every
        candidate, and the ledger must record per-reference scores + winner."""
        with tempfile.TemporaryDirectory() as tmp:
            data = np.loadtxt(XY)
            shifted = data.copy()
            shifted[:, 0] += 1.5  # 1.5 deg shift: clearly worse positions
            shifted_path = os.path.join(tmp, "shifted.xy")
            np.savetxt(shifted_path, shifted, fmt="%.6f")

            cmd = [sys.executable, os.path.join(REPO, "main.py"),
                   "--mode", "screen", "--input", CIF,
                   "--reference", XY, shifted_path,
                   "--wavelength", "1.54185", "--target_comp", "Cu32Si4S12Se12",
                   "--comp_dev", "0.5", "--nproc", "2", "--num_gen", "6",
                   "--num_keep", "2", "--out_dir", tmp, "--output", "m"]
            r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

            with open(os.path.join(tmp, "m_screen_scores.txt")) as f:
                lines = f.readlines()
            self.assertTrue(any(l.startswith("# refs: 0=") for l in lines))
            ok = [l.split() for l in lines if not l.startswith("#") and " ok " in f" {l} "]
            self.assertGreater(len(ok), 0)
            for parts in ok:
                # columns: seed ok overall prof peak ref per_ref formula...
                self.assertEqual(parts[5], os.path.basename(XY))
                s0, s1 = (float(x) for x in parts[6].split(","))
                self.assertGreater(s0, s1)
                self.assertAlmostEqual(float(parts[2]), max(s0, s1), places=6)

            # resume path parses the multi-ref rows back
            done, ok_rows, _ = _read_ledger(os.path.join(tmp, "m_screen_scores.txt"))
            self.assertEqual(len(ok_rows), len(ok))
            for row in ok_rows:
                self.assertNotIn(".xy", row[4])


if __name__ == "__main__":
    unittest.main()
