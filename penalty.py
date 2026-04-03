from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

class PenaltyCalculator:
    def __init__(self, structure: Structure):
        self.structure = structure

    def calc_symmetry_penalty(self) -> float:
        """Higher symmetry operations yield a lower penalty."""
        sga = SpacegroupAnalyzer(self.structure)
        ops = len(sga.get_symmetry_operations())
        # Example penalty: Inverse of number of symmetry operations
        return 1.0 / ops if ops > 0 else 100.0

    def calc_distance_penalty(self, min_allowed_dist: float = 1.5) -> float:
        """Penalty increases if atoms are closer than the minimum allowed distance."""
        dist_matrix = self.structure.distance_matrix
        penalty = 0.0
        n = len(self.structure)
        for i in range(n):
            for j in range(i + 1, n):
                if dist_matrix[i, j] < min_allowed_dist:
                    penalty += (dist_matrix[i, j]) ** (-2)
        return penalty

    def calc_total_penalty(self, sym_weight=1.0, dist_weight=1.0, external_func=None) -> float:
        total = 0.0
        total += sym_weight * self.calc_symmetry_penalty()
        total += dist_weight * self.calc_distance_penalty()
        if external_func:
            total += external_func(self.structure)
        return total

