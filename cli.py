import argparse

class CLIParser:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description="Pymatgen Crystal & VASP Toolkit")

        self.parser.add_argument("--config", type=str, default=None,
                                 help="TOML file with any of the long options as keys (e.g. mode = \"screen\", num_gen = 30000). Flags given on the command line override the file.")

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

        self.parser.add_argument("--wavelength", type=float, default=None,
                                 help="X-ray wavelength in Angstroms (default: Cu K-alpha 1.54059). A value outside the Cu band (1.50-1.60) automatically disables Ka2 synthesis and rescales the angular preprocessing defaults.")

        self.parser.add_argument("--reference", type=str, nargs='+', default=None,
                                 help="Reference text/csv file(s) (2Theta, Intensity). screen mode (v2) accepts several: each candidate is scored against all and ranked by its best match; xrd_compare uses the first.")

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

        self.parser.add_argument("--min_dist", action="append", nargs=2, default=None, metavar=("PAIR", "ANGSTROM"),
                                 help="Generation: minimum allowed distance for an element pair, e.g. --min_dist Cu-Cu 1.85. Repeatable; overrides the atomic-radius floor where stricter, and cells violating it are rejected.")

        self.parser.add_argument('--max_thresh', type=float, default=2.0,
                                 help='Maximum allowed interatomic distance threshold for structure generation.')

        self.parser.add_argument("--num_keep", type=int, default=10,
                                 help="Number of best-scoring structures to keep in screen mode (default: 10).")

        self.parser.add_argument("--score", type=str, choices=["v2", "legacy"], default="v2",
                                 help="Scoring engine for screen/xrd_compare: 'v2' (Q-space stick matching + Rwp) or 'legacy' (cosine + binary peak window). Default: v2.")

        self.parser.add_argument("--pos_tol", type=float, default=0.003,
                                 help="v2: relative lattice-mismatch tolerance for the peak position kernel (default: 0.003 = 0.3%%).")

        self.parser.add_argument("--pos_tol_inst", type=float, default=None,
                                 help="v2: constant instrumental 2-theta tolerance in degrees added to the position kernel (default: 0.02 for Cu, scaled by wavelength/1.5406 otherwise).")

        self.parser.add_argument("--w_pos", type=float, default=0.5,
                                 help="v2: weight of the peak-position score in the composite (default: 0.5).")

        self.parser.add_argument("--w_prof", type=float, default=0.5,
                                 help="v2: weight of the profile (1-Rwp) score in the composite (default: 0.5).")

        self.parser.add_argument("--fwhm_uvw", type=float, nargs=3, default=None, metavar=("U", "V", "W"),
                                 help="v2: explicit Caglioti U V W (deg^2). Default: fit from the reference peaks.")

        self.parser.add_argument("--no_fit_fwhm", action="store_true",
                                 help="v2: skip fitting Caglioti U,V,W from the reference; use built-in defaults.")

        self.parser.add_argument("--no_ka2", action="store_true",
                                 help="v2: disable K-alpha-2 doublet synthesis (then --wavelength is used directly).")

        self.parser.add_argument("--bg_cheb", type=int, default=4,
                                 help="v2: number of Chebyshev background terms refined inside Rwp; 0 disables (default: 4).")

        self.parser.add_argument("--peak_min_dist", type=float, default=None,
                                 help="v2: minimum experimental peak separation in DEGREES (default: 0.10 for Cu, scaled by wavelength/1.5406 otherwise).")

        self.parser.add_argument("--peak_prominence", type=float, default=0.02,
                                 help="v2: experimental peak prominence as a fraction of the strongest net peak (default: 0.02).")

        self.parser.add_argument("--peak_height", type=float, default=0.01,
                                 help="v2: experimental peak height floor as a fraction of the strongest net peak (default: 0.01).")

        self.parser.add_argument("--no_opt_scale", action="store_true",
                                 help="v2 screen: skip the one-time parent-side lattice-scale refinement against the reference.")

        self.parser.add_argument("--rwp_decimate", type=int, default=4,
                                 help="v2: decimation factor for the experimental grid used in Rwp (default: 4).")

        self.parser.add_argument("--nproc", type=int, default=None,
                                 help="Worker processes for screen mode (default: all cores but one, capped by the memory admission check).")

        self.parser.add_argument("--worker_mem_mb", type=int, default=None,
                                 help="Estimated per-worker footprint in MB for pool sizing before the measured value takes over (default: 350).")

        self.parser.add_argument("--no_mem_guard", action="store_true",
                                 help="Disable the RAM budget: no admission cap, no per-worker RLIMIT_AS, no watchdog.")

        self.parser.add_argument("--task_timeout", type=int, default=120,
                                 help="Per-candidate wall-clock limit in seconds inside each worker; 0 disables (default: 120).")

        self.parser.add_argument("--resume", action="store_true",
                                 help="Screen: skip seeds already recorded in the ledger and rebuild the top-K from it.")

        self.parser.add_argument("--seed_offset", type=int, default=0,
                                 help="Screen: first seed of the campaign, so follow-up runs can sample new candidates (default: 0).")

        self.parser.add_argument("--regen_seed", type=int, default=None,
                                 help="Screen: regenerate the structure for one ledger seed and exit (same input/flags as the campaign).")

        self.parser.add_argument("--keep_per_comp", action="store_true",
                                 help="Screen: keep --num_keep best structures PER composition instead of one global list.")

        self.parser.add_argument("--no_dedup", action="store_true",
                                 help="Screen: skip StructureMatcher dedup of the final top-K (dedup is on by default).")


    def parse_args(self, argv=None):
        # A config file only supplies DEFAULTS: the values are installed with
        # set_defaults before the real parse, so anything typed on the command
        # line wins without any merge logic of its own.
        pre = argparse.ArgumentParser(add_help=False)
        pre.add_argument("--config", type=str, default=None)
        known, _ = pre.parse_known_args(argv)
        if known.config:
            self._apply_config(known.config)
        args = self.parser.parse_args(argv)
        # nargs='+' options read from TOML as bare strings would be indexed
        # character by character downstream
        for dest in ("input", "reference"):
            if isinstance(getattr(args, dest, None), str):
                setattr(args, dest, [getattr(args, dest)])
        return args

    def _apply_config(self, path):
        import tomllib
        with open(path, "rb") as f:
            data = tomllib.load(f)
        values = {k.replace("-", "_"): v for k, v in data.items()}

        by_dest = {a.dest: a for a in self.parser._actions}
        unknown = sorted(set(values) - set(by_dest))
        if unknown:
            self.parser.error(f"unknown option(s) in {path}: {', '.join(unknown)}")
        for dest, value in values.items():
            action = by_dest[dest]
            # set_defaults bypasses argparse's own validation, so re-check the
            # constrained options here (a typo'd mode must not survive to runtime)
            if action.choices is not None and value not in action.choices:
                self.parser.error(f"{path}: {dest} = {value!r} not in {sorted(action.choices)}")
            action.required = False
        self.parser.set_defaults(**values)

