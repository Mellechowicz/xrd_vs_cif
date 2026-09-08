import os

# OpenBLAS fixes its thread-pool size when the library loads, and pool workers
# inherit the loaded library through fork, so this must run before the first
# numpy import anywhere in the process.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import scoring
from cli import CLIParser
from io_utils import StructureIO, VasprunParser
from screening import _ref_list, dyn_max_2theta, parse_min_dist, prepare_v2, resolve_instrument, run_regen, run_screen
from structure_ops import StructureOps, StructureAnalyzer
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from visualization import Visualizer
from xrd import XRDAnalyzer, XRDSpectrum, XRDComparator
from pymatgen.core import Composition
import matplotlib.pyplot as plt

def main():
    cli = CLIParser()
    args = cli.parse_args()
    resolve_instrument(args)

    # Create output directory if it doesn't exist
    if args.out_dir and not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir)

    if args.mode == "randomize":
        print(f"Reading CIF: {args.input[0]}")
        base_struct = StructureIO.read_cif(args.input[0])
        print(f"Generating {args.num_gen} randomized structure(s)...")

        for n in range(args.num_gen):
            target = Composition(args.target_comp) if getattr(args, 'target_comp', None) else None
            while True:
                # Pass the target as a dictionary so the dynamic probabilities can use it
                target_dict = target.as_dict() if target else None
                ordered_struct = StructureOps.resolve_occupancies(base_struct, target_comp=target_dict, max_thresh=args.max_thresh,
                                                                   min_pair_dist=parse_min_dist(args.min_dist))

                # The check remains exactly the same
                if not target or all(abs(ordered_struct.composition.get(el, 0) - target.get(el, 0)) <= args.comp_dev for el in set(target).union(ordered_struct.composition)):
                    break

            penalties = StructureAnalyzer.calc_penalties(ordered_struct)

            out_prefix = f"{args.output}_{n+1:03d}"

            if args.out_format == "cif":
                out_file = os.path.join(args.out_dir if args.out_dir else ".", f"{out_prefix}.cif")
                StructureIO.write_cif(ordered_struct, out_file)
            elif args.out_format == "poscar":
                out_file = os.path.join(args.out_dir if args.out_dir else ".", f"POSCAR_{out_prefix}")
                StructureIO.write_poscar(ordered_struct, out_file)

            print(f"[{n+1}/{args.num_gen}] Saved {out_file} | Penalty: {penalties['total']:.4f}")

    elif args.mode == "report":
        out_d = args.out_dir or "."
        for fp in args.input:
            print(f"\n+--- Report for {fp} ---+")

            # Parse Input & Convert CIF
            if fp.lower().endswith(".cif"):
                struct = StructureIO.read_cif(fp)
                base_name = os.path.basename(fp).rsplit('.', 1)[0]
                poscar_path = os.path.join(out_d, f"POSCAR_{base_name}.vasp")
                StructureIO.write_poscar(struct, poscar_path)
                print(f"[*] Converted CIF to VASP format: {poscar_path}")
            elif fp.lower().endswith(".xml"):
                struct = VasprunParser([fp]).parse()[0]["steps"][-1]["structure"]
            else:
                struct = StructureIO.read_poscar(fp)

            # Generate Data Report
            sga = SpacegroupAnalyzer(struct)

            lattice = struct.lattice
            dist_mat = struct.distance_matrix
            min_dist = np.min(dist_mat[dist_mat > 0.1]) if len(struct) > 1 else 0.0

            print(f"Formula:        {struct.composition.formula}")
            print(f"Reduced Comp:   {struct.composition.reduced_formula}")
            print(f"Density:        {struct.density:.3f} g/cm³")
            print(f"Num Sites:      {struct.num_sites}")
            print(f"Symmetry Group: {sga.get_space_group_symbol()} (IT: {sga.get_space_group_number()})")
            print(f"Crystal System: {sga.get_crystal_system().title()}")
            print(f"Point Group:    {sga.get_point_group_symbol()}")
            print(f"Volume:         {lattice.volume:.4f} Å³")
            print(f"Lattice Params: a={lattice.a:.3f}, b={lattice.b:.3f}, c={lattice.c:.3f} Å")
            print(f"                α={lattice.alpha:.2f}°, β={lattice.beta:.2f}°, γ={lattice.gamma:.2f}°")
            print(f"Min Distance:   {min_dist:.3f} Å")
            print(f"Positions (Fractional):")
            for site in struct:
                print(f"  {site.species_string:3s} : {site.frac_coords}")

            # Optional Visualization (-v flag)
            if args.vis:
                twotheta, intensity = XRDAnalyzer(wavelength=args.wavelength).get_smeared_profile(
                    struct, two_theta_range=(0, args.max_2theta or 120.0), step=args.step_size, sigma=args.sigma)
                plot_path = os.path.join(out_d, f"{os.path.basename(fp)}_report_vis.png")
                Visualizer.plot_average_xrd(twotheta, intensity, save_path=plot_path)
                print(f"[*] Saved Structure XRD Visualization to: {plot_path}")

                plt.figure(figsize=(8, 4))
                # Extract upper triangle of distance matrix (ignoring self-distances)
                distances = dist_mat[np.triu_indices_from(dist_mat, k=1)]
                plt.hist(distances, bins=50, color='#4d9677', alpha=0.8, edgecolor='black')
                plt.title(f"Pair Distance Distribution - {struct.composition.reduced_formula}")
                plt.xlabel("Interatomic Distance (Å)")
                plt.ylabel("Counts")
                plt.grid(axis='y', alpha=0.3)

                dist_path = os.path.join(out_d, f"{os.path.basename(fp)}_report_distances.png")
                plt.savefig(dist_path, dpi=300, bbox_inches='tight')
                plt.close()
                print(f"[*] Saved Pair Distance Histogram to: {dist_path}")

    elif args.mode == "parse":
        print(f"Parsing vasprun files: {args.input}")
        parser = VasprunParser(args.input)
        data = parser.parse()
        for i, run in enumerate(data):
            print(f"Run {i}: {len(run['steps'])} ionic steps. Final Energy: {run['final_energy']:.4f} eV")

    elif args.mode == "plot":
        print(f"Plotting data from: {args.input}")
        data = VasprunParser(args.input).parse()
        Visualizer.plot_energy_convergence(data, save_path=f"{args.output}_energy.png")
        if data[0]["dos"]:
            Visualizer.plot_dos(data[0]["dos"], save_path=f"{args.output}_dos.png")
        print("Plots generated successfully.")

    elif args.mode == "xrd_stat":
        print(f"Calculating XRD patterns for {len(args.input)} file(s) at {args.wavelength} A...")
        analyzer = XRDAnalyzer(wavelength=args.wavelength)
        all_intensities = []
        twotheta_grid = None
        d_min = 1.0
        ratio = args.wavelength / (2.0 * d_min)
        max_2theta = args.max_2theta if args.max_2theta is not None else (180.0 if ratio >= 1.0 else np.degrees(np.arcsin(ratio)) * 2.0)
        print(f"Dynamic max 2-theta set to {max_2theta:.2f}°")

        for fp in args.input:
            struct = StructureIO.read_poscar(fp)
            grid, intensity = analyzer.get_smeared_profile(
                    struct,
                    two_theta_range=(0, max_2theta),
                    step=args.step_size, sigma=args.sigma
                    )
            if twotheta_grid is None:
                twotheta_grid = grid
            all_intensities.append(intensity)

        avg_intensity = np.mean(all_intensities, axis=0)

        if getattr(args, 'reference', None):
            ref_data = np.loadtxt(_ref_list(args.reference)[0])
            ref_data = ref_data[ref_data[:, 0] <= max_2theta]
            # Auto-detect baseline using the 5th percentile if not provided by user
            bg_val = args.bg_sub if args.bg_sub is not None else np.percentile(ref_data[:, 1], 5)
            if args.bg_sub is None:
                print(f"Auto-detected background level: {bg_val:.4f}")
            ref_spec = XRDSpectrum(ref_data[:, 0], np.clip(ref_data[:, 1] - bg_val, 0, None), label="Reference/Experiment")


        plot_path = os.path.join(args.out_dir if args.out_dir else ".", f"{args.output}_xrd.png")
        Visualizer.plot_average_xrd(twotheta_grid, avg_intensity, individual_intensities=all_intensities, save_path=plot_path, reference_data=(ref_spec.twotheta,ref_spec.intensity) if getattr(args, 'reference', None) else None)

        data_path = os.path.join(args.out_dir if args.out_dir else ".", f"{args.output}_xrd_avg.txt")
        np.savetxt(data_path, np.column_stack((twotheta_grid, avg_intensity)), header="2Theta   Avg_Intensity", fmt="%.4f")
        print(f"XRD calculations complete. Plot saved to {plot_path} and data to {data_path}")

    elif args.mode == "xrd_compare":
        if not getattr(args, 'reference', None):
            print("Error: --reference file required for compare_xrd.")
            return

        ref_path = _ref_list(args.reference)[0]
        if len(_ref_list(args.reference)) > 1:
            print(f"xrd_compare uses one reference at a time; taking the first ({ref_path}).")

        print("+"+"-"*60+"+")
        print(f"Comparing XRD patterns for {args.input[0]} against reference {ref_path} at {args.wavelength} A...")

        max_2theta = dyn_max_2theta(args)
        print(f"Dynamic max 2-theta set to {max_2theta:.2f}°")

        struct = StructureIO.read_poscar(args.input[0])
        opt_vol_ratio = None

        if args.score == "v2":
            v2 = prepare_v2(args, max_2theta)
            calc = XRDCalculator(wavelength=v2["lam"])
            scorer = scoring.PeakScorer(wavelength=v2["lam"], pos_tol_rel=v2["pos_tol"],
                                        pos_tol_inst_deg=v2["pos_tol_inst"])
            prep = scorer.prepare_exp(v2["exp_peaks_tt"], v2["exp_peaks_int"])

            if getattr(args, 'opt_vol', False):
                tt0, int0 = scoring.theoretical_sticks(struct, calc, v2["window"], ka2=v2["ka2"],
                                                       merge_below=v2["merge_below"])
                s_opt, s_score = scoring.refine_scale(scorer, prep, tt0, int0)
                if s_score > 0.0:
                    struct.scale_lattice(struct.volume * s_opt ** 3)
                    opt_vol_ratio = s_opt ** 3
                    print(f"Optimal Linear Scale (a'/a): {s_opt:.4f}")
                    print(f"Optimal Volume Ratio (V'/V): {opt_vol_ratio:.4f}")
                else:
                    print("WARNING: no lattice scale in [0.95, 1.05] overlaps the reference; skipping.")

            tt_sticks, int_sticks = scoring.theoretical_sticks(struct, calc, v2["window"], ka2=v2["ka2"])
            m_tt, m_int = scoring.merge_sticks(tt_sticks, int_sticks, v2["merge_below"])
            s_peak = scorer.score_prepared(prep, scoring.q_of_twotheta(m_tt, v2["lam"]), m_int)
            calc_prof = scoring.synth_profile(tt_sticks, int_sticks, v2["grid_tt"], uvw=v2["uvw"])
            rwp = scoring.ProfileScorer(n_cheb=v2["bg_cheb"]).rwp(v2["net"], v2["raw"], calc_prof)
            results = {"overall_match_probability": v2["w_pos"] * s_peak + v2["w_prof"] * (1.0 - rwp),
                       "profile_cosine_similarity": 1.0 - rwp,
                       "peak_matching_score": s_peak}

            print("\n--- Comparison Results (score v2) ---")
            print(f"Peak Position Score:  {s_peak:.4f}")
            print(f"Rwp:                  {rwp:.4f}")
            print(f"Overall Score:        {results['overall_match_probability']:.2%}")

            if args.vis:
                ref_spec = XRDSpectrum(v2["grid_tt"], v2["net"], label="Reference/Experiment")
                sim_spec = XRDSpectrum(v2["grid_tt"], calc_prof, label="Calculated")
                ref_spec.peaks_2theta = v2["exp_peaks_tt"]
                ref_spec.peaks_intensity = v2["exp_peaks_height"] * (100.0 / max(v2["net"].max(), 1e-9))
                sim_spec.peaks_2theta = tt_sticks
                sim_spec.peaks_intensity = np.interp(tt_sticks, v2["grid_tt"],
                                                     calc_prof * (100.0 / max(calc_prof.max(), 1e-9)))
        else:
            ref_data = np.loadtxt(ref_path)
            ref_data = ref_data[ref_data[:, 0] <= max_2theta]

            # Auto-detect baseline using the 5th percentile if not provided by user
            bg_val = args.bg_sub if args.bg_sub is not None else np.percentile(ref_data[:, 1], 5)
            if args.bg_sub is None:
                print(f"Auto-detected background level: {bg_val:.4f}")

            ref_spec = XRDSpectrum(ref_data[:, 0], np.clip(ref_data[:, 1] - bg_val, 0, None), label="Reference/Experiment")

            sim_twotheta, sim_intensity = XRDAnalyzer(wavelength=args.wavelength).get_smeared_profile(
                    struct, two_theta_range=(0, max_2theta), step=args.step_size, sigma=args.sigma
                    )
            sim_spec = XRDSpectrum(sim_twotheta, sim_intensity, label="Calculated")

            comparator = XRDComparator(tolerance_2theta=0.5)

            if getattr(args, 'opt_vol', False):
                print(f"Optimizing lattice volume (tolerance={args.opt_tol})...")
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

        if args.vis:
            plot_path = os.path.join(args.out_dir if args.out_dir else ".", f"{args.output}_comparison.png")
            Visualizer.plot_xrd_comparison(ref_spec, sim_spec, results, save_path=plot_path, opt_vol_ratio=opt_vol_ratio)
            print(f"Saved comparison plot to {plot_path}")

    elif args.mode == "screen":
        if args.regen_seed is not None:
            run_regen(args)
        else:
            run_screen(args)

if __name__ == "__main__":
    main()

