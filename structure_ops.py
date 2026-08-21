import os
import random
import copy
from pymatgen.core import Structure, Element
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

class StructureOps:
    @staticmethod
    def resolve_occupancies(structure: Structure, target_comp: dict = None, max_thresh: float = 2.0,
                            min_pair_dist: dict = None) -> Structure:
        """Resolves partial occupancies while respecting a dynamic budget based on target composition and distance constraints.

        min_pair_dist maps an element pair (sorted symbol tuple, e.g.
        ("Cu", "Cu")) to a minimum separation in Angstroms that overrides the
        default 0.5*(r_i+r_j) floor whenever it is stricter.
        """
        new_struct = structure.copy()
        sites_to_remove = []

        ignore_indices = set()
        for idx, s in enumerate(new_struct):
            if s.species.num_atoms < 0.99 or len(s.species) > 1:
                ignore_indices.add(idx)

        # Create a dynamic budget from the target composition
        budget = {str(el): count for el, count in target_comp.items()} if target_comp else {}

        # Shuffle site indices to prevent spatial bias
        site_indices = list(range(len(new_struct)))
        random.shuffle(site_indices)

        for i in site_indices:
            site = new_struct[i]
            comp_dict = site.species.as_dict()

            occ_sum = sum(comp_dict.values())
            if occ_sum < 0.999: # Account for slight floating point errors
                comp_dict["VACANCY"] = 1.0 - occ_sum

            elements, probs = list(comp_dict.keys()), list(comp_dict.values())

            # Dynamic probability: weight each element by its remaining budget
            if budget:
                adj_probs = []
                for el, p in zip(elements, probs):
                    if el == "VACANCY":
                        adj_probs.append(p) # Vacancies are unrestricted
                    else:
                        # Multiply base probability by remaining budget.
                        # Drops to 0 if we have placed all allowed atoms of this element.
                        rem = max(0, budget.get(str(el), 0))
                        adj_probs.append(p * rem)

                sum_adj = sum(adj_probs)
                if sum_adj > 0:
                    probs = [p / sum_adj for p in adj_probs]
                elif "VACANCY" in elements:
                    # If all element budgets are full, force a vacancy
                    probs = [1.0 if el == "VACANCY" else 0.0 for el in elements]

            valid_placement = False
            retries = 0
            max_retries = 500
            while not valid_placement and retries < max_retries:
                chosen_el = random.choices(elements, weights=probs, k=1)[0]
                if chosen_el == "VACANCY":
                    valid_placement = True
                else:
                    if StructureOps._is_placement_valid(site.coords, chosen_el, new_struct, max_thresh,
                                                        ignore_indices, min_pair_dist):
                        valid_placement = True
                retries += 1

            if not valid_placement:
                # normal fallback under tight geometry (e.g. --min_dist rules):
                # the site goes vacant; candidate-level accounting covers failures
                chosen_el = "VACANCY"

            if chosen_el == "VACANCY":
                sites_to_remove.append(i)
                ignore_indices.add(i) # Ensure it stays ignored
            else:
                new_struct.replace(i, chosen_el)
                ignore_indices.discard(i) # It's now a solid atom, future placements must respect it!

                # Deduct from budget
                if budget and str(chosen_el) in budget:
                    budget[str(chosen_el)] -= 1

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

    @staticmethod
    def _is_placement_valid(coords, species, current_struct, max_thresh, ignore_indices=None,
                            min_pair_dist=None):
        """Validates placement against variable cutoff and max distance bounds."""
        if ignore_indices is None:
            ignore_indices = set()

        if len(current_struct) == 0:
            return True # First atom is always valid

        r_i = Element(species).atomic_radius or 1.0
        # the search sphere must reach at least as far as the strictest pair rule,
        # or violations beyond max_thresh would go unseen
        search_radius = max_thresh
        if min_pair_dist:
            search_radius = max(search_radius, max(min_pair_dist.values()))
        neighbors = current_struct.get_sites_in_sphere(coords, search_radius)

        # Upper bound constraint: Ensures output distance is not larger than provided threshold
        if not any(n.nn_distance <= max_thresh for n in neighbors):
            return False

        # Lower bound constraint: Ensures variable minimum distance (using 0.7 scaling factor)
        for n in neighbors:
            if n.nn_distance < 1e-3: # Avoid zero distance issues
                continue
            if n.index in ignore_indices: # Ignore sites that are unresolved or removed, they don't block valid placements
                continue
            r_j = max([(el.atomic_radius or 1.0) for el in n.species.elements], default=1.0)
            floor = 0.5 * (r_i + r_j)
            if min_pair_dist:
                for el in n.species.elements:
                    rule = min_pair_dist.get(tuple(sorted((species, el.symbol))))
                    if rule is not None:
                        floor = max(floor, rule)
            if n.nn_distance < floor:
                return False
        return True

class StructureAnalyzer:
    @staticmethod
    def calc_penalties(structure: Structure, min_allowed_dist: float = 1.5):
        if len(structure) == 0:
            return {"symmetry": 1e3, "distance": 1e6, "total": 1e6}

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

