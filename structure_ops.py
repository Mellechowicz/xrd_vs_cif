import os
import random
import copy
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

class StructureOps:
    @staticmethod
    def resolve_occupancies(structure: Structure) -> Structure:
        """Moved from __main__.py to centralize structure logic."""
        new_struct = structure.copy()
        sites_to_remove = []

        for i, site in enumerate(new_struct):
            comp_dict = site.species.as_dict()
            elements, probs = list(comp_dict.keys()), list(comp_dict.values())
            
            total_occ = sum(probs)
            if total_occ < 1.0:
                elements.append("VACANCY")
                probs.append(1.0 - total_occ)

            chosen_el = random.choices(elements, weights=probs, k=1)[0]
            if chosen_el == "VACANCY":
                sites_to_remove.append(i)
            else:
                new_struct.replace(i, chosen_el)

        for i in sorted(sites_to_remove, reverse=True):
            new_struct.remove_sites([i])
        return new_struct

    @staticmethod
    def randomize_structure(structure: Structure, site_probabilities: dict, conserve_atoms: bool = True) -> Structure:
        new_struct = copy.deepcopy(structure)
        species_list, weights = list(site_probabilities.keys()), list(site_probabilities.values())
        num_sites = len(new_struct)

        if conserve_atoms:
            counts = [int(round(w * num_sites)) for w in weights]
            if (diff := num_sites - sum(counts)) != 0: counts[0] += diff
            assigned = [spec for spec, count in zip(species_list, counts) for _ in range(count)]
            random.shuffle(assigned)
            for i, _ in enumerate(new_struct): new_struct.replace(i, assigned[i])
        else:
            for i, _ in enumerate(new_struct):
                new_struct.replace(i, random.choices(species_list, weights=weights, k=1)[0])
        return new_struct

class StructureAnalyzer:
    @staticmethod
    def calc_penalties(structure: Structure, min_allowed_dist: float = 1.5):
        sga = SpacegroupAnalyzer(structure)
        ops = len(sga.get_symmetry_operations())
        sym_pen = 1.0 / ops if ops > 0 else 100.0

        dist_pen = 0.0
        dist_matrix = structure.distance_matrix
        for i in range(len(structure)):
            for j in range(i + 1, len(structure)):
                if dist_matrix[i, j] < min_allowed_dist:
                    dist_pen += (dist_matrix[i, j]) ** (-2)

        return {"symmetry": sym_pen, "distance": dist_pen, "total": sym_pen + dist_pen}

    @staticmethod
    def extract_volume_evolution(vasprun_data: dict) -> list:
        return [step["structure"].volume for step in vasprun_data["steps"]]

