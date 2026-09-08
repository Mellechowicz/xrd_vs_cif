import os
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from cli import CLIParser  # noqa: E402


def write_toml(tmp, text):
    path = os.path.join(tmp, "screen.toml")
    with open(path, "w") as f:
        f.write(text)
    return path


class TestConfigFile(unittest.TestCase):
    def test_file_supplies_required_and_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = write_toml(tmp, '\n'.join([
                'mode = "screen"',
                'input = "a.cif"',
                'reference = ["a.xy", "b.xy"]',
                'num_gen = 30000',
                'wavelength = 0.1652',
                'min_dist = [["Cu-Cu", 1.85]]',
            ]))
            args = CLIParser().parse_args(["--config", cfg])
            self.assertEqual(args.mode, "screen")
            self.assertEqual(args.input, ["a.cif"])  # bare string becomes a list
            self.assertEqual(args.reference, ["a.xy", "b.xy"])
            self.assertEqual(args.num_gen, 30000)
            self.assertEqual(args.wavelength, 0.1652)
            self.assertEqual(args.min_dist, [["Cu-Cu", 1.85]])
            self.assertEqual(args.comp_dev, 0.0)  # untouched default

    def test_cli_overrides_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = write_toml(tmp, 'mode = "screen"\ninput = "a.cif"\nnum_gen = 100\n')
            args = CLIParser().parse_args(["--config", cfg, "--num_gen", "7"])
            self.assertEqual(args.num_gen, 7)
            self.assertEqual(args.mode, "screen")

    def test_unknown_key_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = write_toml(tmp, 'mode = "screen"\ninput = "a.cif"\nnum_gne = 5\n')
            with self.assertRaises(SystemExit):
                CLIParser().parse_args(["--config", cfg])

    def test_invalid_choice_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = write_toml(tmp, 'mode = "screeen"\ninput = "a.cif"\n')
            with self.assertRaises(SystemExit):
                CLIParser().parse_args(["--config", cfg])

    def test_no_config_still_requires_mode(self):
        with self.assertRaises(SystemExit):
            CLIParser().parse_args(["--input", "a.cif"])


if __name__ == "__main__":
    unittest.main()
