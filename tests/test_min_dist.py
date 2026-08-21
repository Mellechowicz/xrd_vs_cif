import os
import unittest

import numpy as np

from screening import _generate_candidate, _violates_min_dist, parse_min_dist

CIF = os.path.join(os.path.dirname(__file__), "..", "examples", "Cu6.4Te2.2S1.8_refined.cif")


class TestParseMinDist(unittest.TestCase):
    def test_parses_pairs_order_insensitively(self):
        rules = parse_min_dist([["Cu-Cu", "1.85"], ["Te-Cu", "2.0"]])
        self.assertEqual(rules[("Cu", "Cu")], 1.85)
        self.assertEqual(rules[("Cu", "Te")], 2.0)

    def test_none_passthrough(self):
        self.assertIsNone(parse_min_dist(None))

    def test_malformed_pair_raises(self):
        with self.assertRaises(ValueError):
            parse_min_dist([["CuCu", "1.85"]])


class TestViolatesMinDist(unittest.TestCase):
    def _cell(self, second_frac):
        from pymatgen.core import Lattice, Structure
        return Structure(Lattice.cubic(10.0), ["Cu", "Cu", "Te"],
                         [[0, 0, 0], second_frac, [0.5, 0.5, 0.5]])

    def test_short_pair_detected(self):
        struct = self._cell([0.15, 0.0, 0.0])  # Cu-Cu 1.5 A
        self.assertTrue(_violates_min_dist(struct, {("Cu", "Cu"): 1.85}))

    def test_ok_pair_passes(self):
        struct = self._cell([0.20, 0.0, 0.0])  # Cu-Cu 2.0 A
        self.assertFalse(_violates_min_dist(struct, {("Cu", "Cu"): 1.85}))

    def test_periodic_image_counts(self):
        struct = self._cell([0.85, 0.0, 0.0])  # 1.5 A via the periodic image
        self.assertTrue(_violates_min_dist(struct, {("Cu", "Cu"): 1.85}))

    def test_cross_pair_rule(self):
        struct = self._cell([0.20, 0.0, 0.0])
        self.assertTrue(_violates_min_dist(struct, {("Cu", "Te"): 9.0}))


@unittest.skipUnless(os.path.exists(CIF), "example CIF not present")
class TestGenerationHonorsMinDist(unittest.TestCase):
    def test_generated_cells_have_no_short_cu_cu_contacts(self):
        from io_utils import StructureIO
        base = StructureIO.read_cif(CIF)
        cfg = {"base": base, "target": None, "comp_dev": 0.0, "max_thresh": 2.0,
               "max_attempts": 20, "min_pair_dist": {("Cu", "Cu"): 1.85}}
        for seed in (0, 1):
            cand = _generate_candidate(cfg, seed)
            self.assertIsNotNone(cand)
            cu = [i for i, site in enumerate(cand) if site.specie.symbol == "Cu"]
            dmat = cand.distance_matrix[np.ix_(cu, cu)] + np.eye(len(cu)) * 1e6
            self.assertGreaterEqual(dmat.min(), 1.85)


if __name__ == "__main__":
    unittest.main()
