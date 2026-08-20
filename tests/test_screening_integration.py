import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CIF = os.path.join(REPO, "CuSiSe", "Cu8SiS3Se3_refined.cif")
XY = os.path.join(REPO, "CuSiSe", "Cu8SiS3Se3_long.xy")
HAS_DATA = os.path.exists(CIF) and os.path.exists(XY)


def screen_cmd(out_dir, *extra):
    return [sys.executable, os.path.join(REPO, "main.py"),
            "--mode", "screen", "--input", CIF, "--reference", XY,
            "--wavelength", "1.54185", "--target_comp", "Cu32Si4S12Se12",
            "--comp_dev", "0.5", "--nproc", "2", "--num_keep", "2",
            "--out_dir", out_dir, "--output", "t", *extra]


def ledger_rows(out_dir):
    path = os.path.join(out_dir, "t_screen_scores.txt")
    with open(path) as f:
        return [line.split() for line in f if not line.startswith("#") and line.strip()]


@unittest.skipUnless(HAS_DATA, "CuSiSe input data not present")
class TestScreeningIntegration(unittest.TestCase):
    def test_killed_worker_does_not_hang_or_lose_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.Popen(screen_cmd(tmp, "--num_gen", "120"),
                                    cwd=REPO, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            time.sleep(8)  # past forkserver startup, workers busy
            children = subprocess.run(
                ["pgrep", "-P", str(proc.pid)], capture_output=True, text=True
            ).stdout.split()
            grandchildren = []
            for child in children:
                grandchildren += subprocess.run(
                    ["pgrep", "-P", child], capture_output=True, text=True
                ).stdout.split()
            victim = int((grandchildren or children)[-1])
            os.kill(victim, signal.SIGKILL)
            out, _ = proc.communicate(timeout=180)  # the old Pool hung forever here
            self.assertEqual(proc.returncode, 0, out)
            rows = ledger_rows(tmp)
            self.assertEqual(len(rows), 120)
            self.assertEqual(len({r[0] for r in rows}), 120)

    def test_resume_completes_and_regen_matches_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            r1 = subprocess.run(screen_cmd(tmp, "--num_gen", "8"), cwd=REPO,
                                capture_output=True, text=True, timeout=180)
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            r2 = subprocess.run(screen_cmd(tmp, "--num_gen", "16", "--resume"), cwd=REPO,
                                capture_output=True, text=True, timeout=180)
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            self.assertIn("Resuming: 8 of 16", r2.stdout)
            rows = ledger_rows(tmp)
            self.assertEqual(len({r[0] for r in rows}), 16)

            ok_rows = sorted((r for r in rows if r[1] == "ok"),
                             key=lambda r: -float(r[2]))
            best_seed = ok_rows[0][0]
            r3 = subprocess.run(screen_cmd(tmp, "--num_gen", "16", "--regen_seed", best_seed),
                                cwd=REPO, capture_output=True, text=True, timeout=180)
            self.assertEqual(r3.returncode, 0, r3.stdout + r3.stderr)
            with open(os.path.join(tmp, f"POSCAR_t_seed{best_seed}.vasp")) as f:
                regen = f.read()
            with open(os.path.join(tmp, "POSCAR_t_rank01.vasp")) as f:
                rank01 = f.read()
            self.assertEqual(regen, rank01)


if __name__ == "__main__":
    unittest.main()
