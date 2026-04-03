import random
import copy
from pymatgen.core import Structure

class StructureRandomizer:
    def __init__(self, structure: Structure, site_probabilities: dict, conserve_atoms: bool = True):
        """
        site_probabilities: dict mapping species string to probability, e.g., {'Fe': 0.8, 'Ni': 0.2}
        """
        self.structure = copy.deepcopy(structure)
        self.probs = site_probabilities
        self.conserve_atoms = conserve_atoms

    def generate(self) -> Structure:
        species_list = list(self.probs.keys())
        weights = list(self.probs.values())
        num_sites = len(self.structure)

        if self.conserve_atoms:
            # Calculate exact number of each atom to conserve ratio
            counts = [int(round(w * num_sites)) for w in weights]
            # Fix rounding errors to match total sites
            diff = num_sites - sum(counts)
            if diff != 0:
                counts[0] += diff

            assigned_species = []
            for spec, count in zip(species_list, counts):
                assigned_species.extend([spec] * count)
            random.shuffle(assigned_species)

            for i, site in enumerate(self.structure):
                self.structure.replace(i, assigned_species[i])
        else:
            # Pure probabilistic assignment per site (number of atoms may fluctuate)
            for i, site in enumerate(self.structure):
                chosen_species = random.choices(species_list, weights=weights, k=1)[0]
                self.structure.replace(i, chosen_species)

        return self.structure

