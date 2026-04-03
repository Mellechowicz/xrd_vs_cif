import os
import random
import numpy as np
from cli import CLIParser
from structure_io import CifIO, VaspIO, VasprunParser
from randomizer import StructureRandomizer
from penalty import PenaltyCalculator
from visualizer import Visualizer
from reporter import Reporter
from xrd_calc import XRDAnalyzer
from xrd_compare import XRDSpectrum, XRDComparator, XRDCompareVisualizer

def resolve_occupancies(structure):
    new_struct = structure.copy()
    sites_to_remove = []

    for i, site in enumerate(new_struct):
        comp_dict = site.species.as_dict()
        elements = list(comp_dict.keys())
        probs = list(comp_dict.values())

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


def main():
    cli = CLIParser()
    args = cli.parse_args()

    # Create output directory if it doesn't exist
    if args.out_dir and not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir)

    if args.mode == "randomize":
        print(f"Reading CIF: {args.input[0]}")
        base_struct = CifIO.read_cif(args.input[0])
        print(f"Generating {args.num_gen} randomized structure(s)...")

        for n in range(args.num_gen):
            ordered_struct = resolve_occupancies(base_struct)
            calc = PenaltyCalculator(ordered_struct)
            penalty = calc.calc_total_penalty()

            out_prefix = f"{args.output}_{n+1:03d}"

            if args.out_format == "cif":
                if args.out_dir:
                    out_file = os.path.join(args.out_dir, f"{out_prefix}.cif")
                else:
                    out_file = f"{out_prefix}.cif"
                CifIO.write_cif(ordered_struct, out_file)

            elif args.out_format == "poscar":
                if args.out_dir:
                    out_file = f"{args.out_dir}/POSCAR_{out_prefix}"
                else:
                    out_file = f"POSCAR_{out_prefix}"
                VaspIO.write_poscar(ordered_struct, out_file)

            print(f"[{n+1}/{args.num_gen}] Saved {out_file} | Penalty: {penalty:.4f}")

    elif args.mode == "report":
        print(f"Generating report for {len(args.input)} POSCAR files...")
        out_dir = args.out_dir if args.out_dir else args.output
        reporter = Reporter(filepaths=args.input, out_dir=out_dir, norm_to=args.norm_to)
        reporter.generate_report()

    elif args.mode == "parse":
        print(f"Parsing vasprun files: {args.input}")
        parser = VasprunParser(args.input)
        data = parser.parse()
        for i, run in enumerate(data):
            print(f"Run {i}: {len(run['steps'])} ionic steps. Final Energy: {run['final_energy']:.4f} eV")

    elif args.mode == "plot":
        print(f"Plotting data from: {args.input}")
        parser = VasprunParser(args.input)
        data = parser.parse()

        Visualizer.plot_energy_convergence(data, save_path=f"{args.output}_energy.png")
        if data[0]["dos"]:
            Visualizer.plot_dos(data[0]["dos"], save_path=f"{args.output}_dos.png")
        print("Plots generated successfully.")

    elif args.mode == "xrd":
        print(f"Calculating XRD patterns for {len(args.input)} file(s) at {args.wavelength} A...")
        analyzer = XRDAnalyzer(wavelength=args.wavelength)

        if args.max_2theta is not None:
            max_2theta = args.max_2theta
        else:
            d_min = 1.0
            ratio = args.wavelength / (2.0 * d_min)
            if ratio >= 1.0:
                max_2theta = 180.0
            else:
                max_2theta = np.degrees(np.arcsin(ratio)) * 2.0

        all_intensities = []
        twotheta_grid = None

        for fp in args.input:
            struct = VaspIO.read_poscar(fp)
            grid, intensity = analyzer.get_smeared_profile(
                struct,
                two_theta_range=(0, max_2theta),
                step=args.step_size,
                sigma=args.sigma
            )

            if twotheta_grid is None:
                twotheta_grid = grid
            all_intensities.append(intensity)

        # Calculate Average
        avg_intensity = np.mean(all_intensities, axis=0)

        reference_data = None
        if getattr(args, 'reference', None):
            ref_raw = np.loadtxt(args.reference)
            ref_raw = ref_raw[ref_raw[:, 0] <= max_2theta]
            max_ref = np.max(ref_raw[:, 1])
            if max_ref > 0:
                ref_raw[:, 1] = (ref_raw[:, 1] / max_ref) * 100
            reference_data = (ref_raw[:, 0], ref_raw[:, 1])

        # Save visual plot
        plot_path = os.path.join(args.out_dir if args.out_dir else ".", f"{args.output}_xrd.png")
        Visualizer.plot_average_xrd(twotheta_grid, avg_intensity, individual_intensities=all_intensities, reference_data=reference_data, save_path=plot_path)

        # Save raw data to txt
        data_path = os.path.join(args.out_dir if args.out_dir else ".", f"{args.output}_xrd_avg.txt")
        np.savetxt(data_path, np.column_stack((twotheta_grid, avg_intensity)), header="2Theta   Avg_Intensity", fmt="%.4f")

        print(f"XRD calculations complete. Plot saved to {plot_path} and data to {data_path}")

    elif args.mode == "compare_xrd":
        from xrd_compare import XRDSpectrum, XRDComparator, XRDCompareVisualizer

        if not getattr(args, 'reference', None):
            print("Error: --reference file required for compare_xrd.")
            return

        # Dynamically calculate max_2theta if not provided
        if args.max_2theta is not None:
            max_2theta = args.max_2theta
        else:
            # Standard Cu K-alpha (1.54A) up to 90 degrees corresponds to d_min ~ 1.089 A.
            # We enforce a baseline d_min = 1.0 A to prevent excessive calculations at low wavelengths.
            d_min = 1.0
            ratio = args.wavelength / (2.0 * d_min)
            if ratio >= 1.0:
                max_2theta = 180.0
            else:
                max_2theta = np.degrees(np.arcsin(ratio)) * 2.0
            print(f"Dynamic max 2-theta set to {max_2theta:.2f}° (for d_min ~ {d_min} Å)")

        print(f"Comparing {args.input[0]} against reference {args.reference}...")

        ref_data = np.loadtxt(args.reference)
        # Filter reference data to not exceed max_2theta
        ref_data = ref_data[ref_data[:, 0] <= max_2theta]
        ref_spec = XRDSpectrum(ref_data[:, 0], ref_data[:, 1], label="Reference/Experiment")

        struct = VaspIO.read_poscar(args.input[0])
        analyzer = XRDAnalyzer(wavelength=args.wavelength)

        # Apply the speed-up parameters here
        sim_twotheta, sim_intensity = analyzer.get_smeared_profile(
                struct,
                two_theta_range=(0, max_2theta),
                step=args.step_size,
                sigma=args.sigma
                )
        sim_spec = XRDSpectrum(sim_twotheta, sim_intensity, label="Calculated")

        comparator = XRDComparator(tolerance_2theta=0.5)

        opt_vol_ratio = None

        if getattr(args, 'opt_vol', False):
            print(f"Optimizing lattice volume (tolerance={args.opt_tol})...")
            # Pass the tolerance to the optimization function
            opt_data = comparator.optimize_lattice_scale(ref_spec, sim_spec, tol=args.opt_tol)
            sim_spec = opt_data['optimized_spectrum']
            results = opt_data['metrics']
            opt_vol_ratio = opt_data['optimal_volume_ratio']
            print(f"Optimal Linear Scale (a'/a): {opt_data['optimal_linear_scale']:.4f}")
            print(f"Optimal Volume Ratio (V'/V): {opt_vol_ratio:.4f}")
        else:
            results = comparator.assess_probability(ref_spec, sim_spec)

        print("\n--- Comparison Results ---")
        print(f"Profile Similarity:   {results['profile_cosine_similarity']:.4f}")
        print(f"Peak Match Score:     {results['peak_matching_score']:.4f}")
        print(f"Overall Probability:  {results['overall_match_probability']:.2%}")

        plot_path = os.path.join(args.out_dir if args.out_dir else ".", f"{args.output}_comparison.png")
        XRDCompareVisualizer.plot_comparison(ref_spec, sim_spec, results, save_path=plot_path, opt_vol_ratio=opt_vol_ratio)
        print(f"Saved comparison plot to {plot_path}")

    elif args.mode == "sort":
        from pymatgen.analysis.structure_matcher import StructureMatcher

        if not args.input:
            print("Error: Input POSCAR file required for 'sort'.")
            return

        print(f"Reading and Sorting POSCAR: {args.input[0]}")
        original_struct = VaspIO.read_poscar(args.input[0])

        # get_sorted_structure groups identical atomic species perfectly
        sorted_struct = original_struct.get_sorted_structure()

        out_file = os.path.join(args.out_dir if args.out_dir else ".", f"{args.output}_sorted.vasp")
        VaspIO.write_poscar(sorted_struct, out_file)
        print(f"Sorted POSCAR successfully saved to {out_file}")

        print("Verifying structural integrity...")
        # attempt_supercell=False, primitive_cell=False to force exact cell matching
        matcher = StructureMatcher(primitive_cell=False, scale=False, attempt_supercell=False)
        is_same = matcher.fit(original_struct, sorted_struct)

        if is_same:
            print("=> Verification SUCCESS: The original and sorted POSCARs physically represent the exact same supercell.")
        else:
            print("=> [ERROR] Verification FAILED: The structures are physically different.")

        # Trigger Visualizer if flag is present
        if getattr(args, 'vis', False):
            print("Generating sort visualization...")
            plot_path = os.path.join(args.out_dir if args.out_dir else ".", f"{args.output}_sort_vis.png")
            Visualizer.plot_sort_visualization(original_struct, sorted_struct, save_path=plot_path)
            print(f"Sort visualization saved to {plot_path}")

if __name__ == "__main__":
    main()

