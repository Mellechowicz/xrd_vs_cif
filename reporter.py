import os
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from structure_io import VaspIO
from penalty import PenaltyCalculator

class Reporter:
    def __init__(self, filepaths: list, out_dir: str, norm_to: float = 1.0):
        """
        filepaths: List of paths to POSCAR files.
        out_dir: Directory where report.txt will be saved.
        norm_to: Number to normalize the composition to (1.0 for fractional, or a custom number of atoms).
        """
        self.filepaths = filepaths
        self.out_dir = out_dir
        self.norm_to = norm_to

    def generate_report(self):
        # Ensure the output directory exists
        if not os.path.exists(self.out_dir):
            os.makedirs(self.out_dir)

        report_path = os.path.join(self.out_dir, "report.txt")
        lines = []

        # Header
        lines.append("=== STRUCTURE REPORT ===")
        lines.append(f"Number of files analyzed: {len(self.filepaths)}")
        lines.append(f"Composition normalized to: {self.norm_to}")
        lines.append("-" * 50)

        for fp in self.filepaths:
            try:
                # Read structure
                struct = VaspIO.read_poscar(fp)

                # 1. Composition Calculation
                comp = struct.composition
                if self.norm_to == 1.0:
                    # Fractional composition (sums to 1)
                    norm_comp = comp.fractional_composition
                else:
                    # Normalize to a specific number of atoms
                    factor = self.norm_to / comp.num_atoms
                    norm_comp = {el: amt * factor for el, amt in comp.items()}

                comp_str = ", ".join([f"{el.symbol}: {amt:.3f}" for el, amt in norm_comp.items()])

                # 2. Symmetry Calculation
                sga = SpacegroupAnalyzer(struct)
                sg_symbol = sga.get_space_group_symbol()
                sg_number = sga.get_space_group_number()

                # 3. Penalty Calculation (Decomposed)
                calc = PenaltyCalculator(struct)
                sym_pen = calc.calc_symmetry_penalty()
                dist_pen = calc.calc_distance_penalty()
                total_pen = calc.calc_total_penalty() # Assumes weights are 1.0

                # Append data to report
                lines.append(f"File: {os.path.basename(fp)}")
                lines.append(f"  Composition:  {comp_str}")
                lines.append(f"  Symmetry:     {sg_symbol} (Int. No. {sg_number})")
                lines.append(f"  Penalty Components:")
                lines.append(f"    - Symmetry: {sym_pen:.4f}")
                lines.append(f"    - Distance: {dist_pen:.4f}")
                lines.append(f"    - Total:    {total_pen:.4f}")
                lines.append("-" * 50)

            except Exception as e:
                lines.append(f"File: {os.path.basename(fp)}")
                lines.append(f"  [ERROR] Could not process file: {e}")
                lines.append("-" * 50)

        report_content = "\n".join(lines)

        # Output to stdout
        print(report_content)

        # Output to file
        with open(report_path, "w") as f:
            f.write(report_content)

        print(f"\n=> Report successfully saved to {report_path}")

