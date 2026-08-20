import argparse

class CLIParser:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description="Pymatgen Crystal & VASP Toolkit")

        self.parser.add_argument("--mode", type=str, choices=["randomize", "parse", "plot", "report", "xrd_stat", "xrd_compare", "screen"], required=True,
                                 help="Mode of operation: randomize (CIF), parse (VASP), plot (VASP), report (POSCAR), xrd (POSCAR), sort (POSCAR), compare_xrd.")

        self.parser.add_argument("--input", type=str, nargs='+', required=True,
                                 help="Input file(s). E.g., input.cif, POSCAR, or vasprun.xml")

        self.parser.add_argument("--output", type=str, default="output",
                                 help="Output file prefix/path.")

        self.parser.add_argument("--out_dir", type=str, default=None,
                                 help="Output directory for generated files (default: current directory).")

        self.parser.add_argument("--num_gen", type=int, default=1,
                                 help="Number of randomized structures to generate (default: 1).")

        self.parser.add_argument("--out_format", type=str, choices=["cif", "poscar"], default="cif",
                                 help="Output format for randomized structures (default: cif).")

        self.parser.add_argument("--wavelength", type=float, default=1.54059,
                                 help="X-ray wavelength in Angstroms for XRD calculation (default: 1.54059).")

        self.parser.add_argument("--reference", type=str, default=None,
                                 help="Reference text/csv file (2Theta, Intensity) for compare_xrd mode.")

        self.parser.add_argument("--opt_vol", action="store_true",
                                 help="Enable volume optimization to match experimental data during compare_xrd.")

        self.parser.add_argument("--max_2theta", type=float, default=None,
                                 help="Maximum 2-theta angle. If not set, it is calculated dynamically based on wavelength to maintain a constant minimum d-spacing.")

        self.parser.add_argument("--step_size", type=float, default=0.05,
                                 help="Grid step size in degrees for the smeared XRD profile. Larger values compute faster (default: 0.05).")

        self.parser.add_argument("--opt_tol", type=float, default=1e-3,
                                 help="Tolerance for volume optimization. Looser tolerance (e.g., 1e-2) computes faster (default: 1e-3).")

        self.parser.add_argument("--sigma", type=float, default=0.15,
                                 help="Gaussian smearing width (sigma) for the XRD profile. Larger values create broader peaks (default: 0.15).")

        self.parser.add_argument("-v", "--vis", action="store_true",
                                 help="Trigger visualizer output (e.g., to visualize the sorting process in 'sort' mode).")

        self.parser.add_argument("--bg_sub", type=float, default=None,
                                 help="Constant to subtract from reference XRD (clips at 0). Auto-calculated if not set.")

        self.parser.add_argument("--target_comp", type=str, default=None,
                                 help="Target stoichiometric constraint (e.g., 'Cu2O').")

        self.parser.add_argument("--comp_dev", type=float, default=0.0,
                                 help="Allowed deviation range per atom count (e.g., 0.5 allows +/- 0.5 atoms).")

        self.parser.add_argument('--max_thresh', type=float, default=2.0,
                                 help='Maximum allowed interatomic distance threshold for structure generation.')

        self.parser.add_argument("--num_keep", type=int, default=10,
                                 help="Number of best-scoring structures to keep in screen mode (default: 10).")

        self.parser.add_argument("--nproc", type=int, default=None,
                                 help="Worker processes for screen mode (default: all cores but one, capped so estimated usage stays below 90%% of RAM).")


    def parse_args(self):
        return self.parser.parse_args()

