"""Parallel screening engine: generate ordered candidates from a partially
occupied CIF and score each against an experimental XRD reference."""
import os

# OpenBLAS fixes its thread-pool size when the library loads, and pool workers
# inherit the loaded library through fork, so this must run before the first
# numpy import anywhere in the process.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import heapq
import random
import signal
import time
from multiprocessing import Pool, cpu_count

import numpy as np

import scoring
from io_utils import StructureIO
from structure_ops import StructureOps
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.core import Composition
from xrd import XRDAnalyzer, XRDComparator, XRDSpectrum

_SCR = None  # per-worker screening config, set by _screen_init


def _screen_init(cfg):
    global _SCR
    try:  # env vars alone are unreliable under fork: numpy is already loaded
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass
    _SCR = cfg
    if cfg.get("score") == "v2":
        _SCR["scorer"] = scoring.PeakScorer(wavelength=cfg["lam"], pos_tol_rel=cfg["pos_tol"],
                                            pos_tol_inst_deg=cfg["pos_tol_inst"])
        _SCR["exp_prep"] = _SCR["scorer"].prepare_exp(cfg["exp_peaks_tt"], cfg["exp_peaks_int"])
        _SCR["profiler"] = scoring.ProfileScorer(n_cheb=cfg["bg_cheb"])
        _SCR["calc"] = XRDCalculator(wavelength=cfg["lam"])
    else:
        _SCR["analyzer"] = XRDAnalyzer(wavelength=cfg["wavelength"])


def _generate_candidate(cfg, seed):
    """Seed-deterministic candidate generation; None if constraints never met."""
    random.seed(seed)
    target = cfg["target"]
    for _ in range(cfg["max_attempts"]):
        target_dict = target.as_dict() if target else None
        cand = StructureOps.resolve_occupancies(cfg["base"], target_comp=target_dict,
                                                max_thresh=cfg["max_thresh"])
        if len(cand) == 0:  # every site drawn vacant; get_pattern would raise
            continue
        if not target or all(abs(cand.composition.get(el, 0) - target.get(el, 0)) <= cfg["comp_dev"]
                             for el in set(target).union(cand.composition)):
            return cand
    return None


def _screen_worker(seed):
    """Generate one candidate structure and score its XRD match against the reference.

    Never raises: one pathological candidate must not kill a multi-hour campaign.
    Returns ("ok", seed, ...), ("fail", seed) or ("err", seed, exc_name, detail).
    """
    try:
        cfg = _SCR
        struct = _generate_candidate(cfg, seed)
        if struct is None:
            return ("fail", seed)

        if cfg.get("score") == "v2":
            tt_sticks, int_sticks = scoring.theoretical_sticks(
                struct, cfg["calc"], cfg["window"], ka2=cfg["ka2"])
            s_peak = cfg["scorer"].score_prepared(
                cfg["exp_prep"], scoring.q_of_twotheta(tt_sticks, cfg["lam"]), int_sticks)
            calc_prof = scoring.synth_profile(tt_sticks, int_sticks, cfg["grid_tt"], uvw=cfg["uvw"])
            s_prof = cfg["profiler"].score(cfg["net"], cfg["raw"], calc_prof)
            overall = cfg["w_pos"] * s_peak + cfg["w_prof"] * s_prof
            return ("ok", seed, overall, s_prof, s_peak,
                    struct.composition.formula, StructureIO.poscar_str(struct))

        grid, intensity = cfg["analyzer"].get_smeared_profile(
            struct, two_theta_range=(0, cfg["max_2theta"]), step=cfg["step"], sigma=cfg["sigma"])
        sim_spec = XRDSpectrum(grid, intensity, label="Calculated")
        res = cfg["comparator"].assess_probability(cfg["ref"], sim_spec)
        return ("ok", seed, res["overall_match_probability"], res["profile_cosine_similarity"],
                res["peak_matching_score"], struct.composition.formula, StructureIO.poscar_str(struct))
    except Exception as exc:
        import traceback
        detail = traceback.format_exc(limit=3)
        return ("err", seed, type(exc).__name__, detail)


def _mem_total_kb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal"):
                return int(line.split()[1])
    return None


def dyn_max_2theta(args, d_min=1.0):
    ratio = args.wavelength / (2.0 * d_min)
    if args.max_2theta is not None:
        return args.max_2theta
    return 180.0 if ratio >= 1.0 else np.degrees(np.arcsin(ratio)) * 2.0


def prepare_v2(args, max_2theta):
    """Preprocess the experimental reference once for v2 scoring.

    Returns the config fragment shared by every worker: extracted experimental
    sticks, the (decimated) Rwp grid with net and raw counts, the Caglioti
    U,V,W, and the comparison window restricted to what was actually measured.
    """
    tt, raw = scoring.load_reference(args.reference, tt_max=max_2theta)
    step = float(np.median(np.diff(tt)))
    net = np.clip(raw - scoring.rolling_background(raw, step), 0.0, None)
    peaks_tt, peaks_int = scoring.extract_exp_sticks(
        tt, net, min_dist_deg=args.peak_min_dist,
        prominence_frac=args.peak_prominence, height_frac=args.peak_height)

    if args.fwhm_uvw is not None:
        uvw, n_fit = tuple(args.fwhm_uvw), -1
    elif args.no_fit_fwhm:
        uvw, n_fit = scoring.DEFAULT_UVW, 0
    else:
        uvw, n_fit = scoring.fit_caglioti(tt, net, peaks_tt)

    ka2 = not args.no_ka2
    dec = max(1, args.rwp_decimate)
    return {
        "score": "v2",
        "lam": scoring.CU_KA1 if ka2 else args.wavelength,
        "ka2": ka2,
        "window": (float(tt[0]), float(tt[-1])),
        "exp_peaks_tt": peaks_tt, "exp_peaks_int": peaks_int,
        "grid_tt": tt[::dec], "net": net[::dec], "raw": raw[::dec],
        "uvw": uvw, "n_fit": n_fit,
        "pos_tol": args.pos_tol, "pos_tol_inst": args.pos_tol_inst,
        "w_pos": args.w_pos, "w_prof": args.w_prof, "bg_cheb": args.bg_cheb,
    }


def run_screen(args):
    if not getattr(args, 'reference', None):
        print("Error: --reference file required for screen mode.")
        return

    base_struct = StructureIO.read_cif(args.input[0])
    target = Composition(args.target_comp) if getattr(args, 'target_comp', None) else None
    max_2theta = dyn_max_2theta(args)

    cfg = {"base": base_struct, "target": target, "comp_dev": args.comp_dev, "max_thresh": args.max_thresh,
           "wavelength": args.wavelength, "max_2theta": max_2theta, "step": args.step_size, "sigma": args.sigma,
           "max_attempts": 200, "score": args.score}

    if args.score == "v2":
        v2 = prepare_v2(args, max_2theta)
        fit_note = {-1: "user-supplied", 0: "defaults (fit unavailable)"}.get(
            v2["n_fit"], f"fit from {v2['n_fit']} reference peaks")
        print(f"v2 scoring | window {v2['window'][0]:.2f}-{v2['window'][1]:.2f} deg | "
              f"{len(v2['exp_peaks_tt'])} reference peaks | Ka2 {'on' if v2['ka2'] else 'off'} | "
              f"Caglioti U,V,W = {v2['uvw'][0]:.4f},{v2['uvw'][1]:.4f},{v2['uvw'][2]:.4f} ({fit_note})")

        calc = XRDCalculator(wavelength=v2["lam"])
        ka1_tt, _ = scoring.theoretical_sticks(base_struct, calc, v2["window"], ka2=False)
        m20_val = scoring.m20(v2["exp_peaks_tt"], ka1_tt, v2["lam"])
        print(f"M20 indexing diagnostic: {m20_val:.1f} (>10 means the CIF lattice indexes the reference)")

        if not args.no_opt_scale:
            scorer = scoring.PeakScorer(wavelength=v2["lam"], pos_tol_rel=v2["pos_tol"],
                                        pos_tol_inst_deg=v2["pos_tol_inst"])
            prep = scorer.prepare_exp(v2["exp_peaks_tt"], v2["exp_peaks_int"])
            full_tt, full_int = scoring.theoretical_sticks(base_struct, calc, v2["window"], ka2=v2["ka2"])
            s_opt, s_score = scoring.refine_scale(scorer, prep, full_tt, full_int)
            # d -> s*d for every reflection means a -> s*a in real space; all
            # candidates inherit this cell, so refine once, here, not per worker.
            base_struct.scale_lattice(base_struct.volume * s_opt ** 3)
            print(f"Lattice scale refined once against reference: a'/a = {s_opt:.5f} "
                  f"(virtual-crystal S_peak {s_score:.4f})")
        cfg.update(v2)
    else:
        ref_data = np.loadtxt(args.reference)
        ref_data = ref_data[ref_data[:, 0] <= max_2theta]
        bg_val = args.bg_sub if args.bg_sub is not None else np.percentile(ref_data[:, 1], 5)
        ref_spec = XRDSpectrum(ref_data[:, 0], np.clip(ref_data[:, 1] - bg_val, 0, None), label="Reference/Experiment")
        ref_spec.extract_peaks()
        cfg.update({"ref": ref_spec, "comparator": XRDComparator(tolerance_2theta=0.5)})

    nproc = args.nproc if args.nproc else max(1, cpu_count() - 1)
    # Keep estimated worker footprint (~500 MB each) below 90% of physical RAM
    mem_kb = _mem_total_kb()
    if mem_kb:
        nproc = min(nproc, max(1, int(mem_kb * 0.9 / 500_000)))

    out_d = args.out_dir or "."
    scores_path = os.path.join(out_d, f"{args.output}_screen_scores.txt")
    print(f"Screening {args.num_gen} candidates from {args.input[0]} against {args.reference}")
    print(f"Wavelength: {args.wavelength} A | max 2-theta: {max_2theta:.2f} deg | target: {target} | workers: {nproc}")

    errors_path = os.path.join(out_d, f"{args.output}_screen.errors")
    lbl_a, lbl_b = ("s_prof", "s_peak") if args.score == "v2" else ("profile_cos", "peak_score")
    best, n_fail, n_err, n_done, t0 = [], 0, 0, 0, time.time()

    def _sigterm(_sig, _frame):  # cluster/timeout kills take the same graceful path as Ctrl-C
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _sigterm)

    try:
        with open(scores_path, "w") as score_log, \
             Pool(nproc, initializer=_screen_init, initargs=(cfg,), maxtasksperchild=500) as pool:
            score_log.write(f"# seed  overall  {lbl_a}  {lbl_b}  formula\n")
            for n_done, res in enumerate(pool.imap_unordered(_screen_worker, range(args.num_gen), chunksize=4), 1):
                if res[0] == "fail":
                    n_fail += 1
                elif res[0] == "err":
                    n_err += 1
                    if n_err <= 5:
                        with open(errors_path, "a") as ef:
                            ef.write(f"--- seed {res[1]}: {res[2]}\n{res[3]}\n")
                else:
                    _, seed, overall, prof, peak, formula, poscar = res
                    heapq.heappush(best, (overall, seed, prof, peak, formula, poscar))
                    if len(best) > args.num_keep:
                        heapq.heappop(best)
                    score_log.write(f"{seed:6d}  {overall:.6f}  {prof:.6f}  {peak:.6f}  {formula}\n")
                if n_done % 500 == 0 or n_done == args.num_gen:
                    score_log.flush()
                    rate = n_done / (time.time() - t0)
                    eta_min = (args.num_gen - n_done) / rate / 60.0
                    top = max(best)[0] if best else float('nan')
                    print(f"[{n_done}/{args.num_gen}] best={top:.4f} failed={n_fail} errors={n_err} rate={rate:.1f}/s ETA={eta_min:.1f} min", flush=True)

        print(f"\nScreening done: {args.num_gen - n_fail - n_err} scored, {n_fail} failed composition/geometry constraints, {n_err} errored.")
        if n_err:
            print(f"First error tracebacks in {errors_path}")
    except KeyboardInterrupt:
        print(f"\nInterrupted after {n_done}/{args.num_gen} candidates; writing best-so-far structures.", flush=True)
    finally:
        print(f"All scores written to {scores_path}. Top {len(best)} structures:")
        for rank, (overall, seed, prof, peak, formula, poscar) in enumerate(sorted(best, reverse=True), 1):
            fp = os.path.join(out_d, f"POSCAR_{args.output}_rank{rank:02d}.vasp")
            with open(fp, "w") as f:
                f.write(poscar)
            print(f"  rank {rank:02d}: overall={overall:.4f} ({lbl_a}={prof:.4f}, {lbl_b}={peak:.4f}) seed={seed} {formula} -> {fp}")
