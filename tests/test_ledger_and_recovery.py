import os
import tempfile
import unittest

from screening import _read_ledger, _run_pool


class TestReadLedger(unittest.TestCase):
    def test_v2_rows(self):
        content = (
            "# rsfc screen ledger v2\n"
            '# config: {"score": "v2"}\n'
            "# columns: seed  status  overall  s_prof  s_peak  formula\n"
            "    10  ok    0.510600  0.312000  0.709300  Si4 Cu32 Se12 S12\n"
            "    11  fail  -  -  -  -\n"
            "    12  err   -  -  -  ValueError\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(content)
        try:
            done, ok_rows, stamp = _read_ledger(f.name)
        finally:
            os.unlink(f.name)
        self.assertEqual(done, {10, 11, 12})
        self.assertEqual(len(ok_rows), 1)
        self.assertEqual(ok_rows[0][1], 10)
        self.assertEqual(ok_rows[0][4], "Si4 Cu32 Se12 S12")
        self.assertEqual(stamp, '{"score": "v2"}')

    def test_legacy_rows_are_restored_not_dropped(self):
        """Pre-ledger-v2 campaigns wrote 'seed overall prof peak formula' with no
        status column; resuming one must restore those results, not silently mark
        every seed done with nothing in the heap."""
        content = (
            "# seed  overall  profile_cos  peak_score  formula\n"
            "    15  0.646039  0.710249  0.549671  Si4 Cu32 Se12 S12\n"
            "     2  0.640299  0.725500  0.512497  Si4 Cu32 Se12 S12\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(content)
        try:
            done, ok_rows, stamp = _read_ledger(f.name)
        finally:
            os.unlink(f.name)
        self.assertEqual(done, {15, 2})
        self.assertEqual(len(ok_rows), 2)
        self.assertEqual(ok_rows[0], (0.646039, 15, 0.710249, 0.549671, "Si4 Cu32 Se12 S12"))
        self.assertIsNone(stamp)


class TestZeroProgressCircuitBreaker(unittest.TestCase):
    def test_permanently_failing_initializer_aborts_instead_of_burning_seeds(self):
        """An empty cfg makes _screen_init raise in every worker; recovery must
        abort after two zero-progress rebuilds rather than erroring every seed."""
        results = []
        with self.assertRaises(RuntimeError):
            _run_pool({}, range(50), nproc=1, handle_result=results.append)
        self.assertLess(len(results), 10)  # circuit broke long before 50 seeds burned


if __name__ == "__main__":
    unittest.main()
