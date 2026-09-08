"""Parallel screening engine: generate ordered candidates from a partially
occupied CIF and score each against an experimental XRD reference."""
import os

# OpenBLAS fixes its thread-pool size when the library loads, and pool workers
# inherit the loaded library through fork, so this must run before the first
# numpy import anywhere in the process.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import heapq
import multiprocessing as mp
import random
import signal
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import cpu_count

import numpy as np

import scoring
from io_utils import StructureIO
from structure_ops import StructureOps
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.core import Composition
from xrd import XRDAnalyzer, XRDComparator, XRDSpectrum

_SCR = None  # per-worker screening config, set by _screen_init


def _alarm_to_timeout(_sig, _frame):
    raise TimeoutError("task exceeded the per-candidate time limit")


def _screen_init(cfg):
    global _SCR
    try:  # env vars alone are unreliable under fork: numpy is already loaded
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass
    limit = cfg.get("worker_as_limit")
    if limit:
        # Kernel-enforced ceiling: a runaway allocation gets a synchronous,
        # catchable MemoryError inside this worker instead of an OOM SIGKILL.
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    if cfg.get("task_timeout"):
        # In-worker alarm: a future-level timeout would abandon the future but
        # leave the worker wedged; this unwedges the worker itself.
        signal.signal(signal.SIGALRM, _alarm_to_timeout)
    _SCR = cfg
    if cfg.get("score") == "v2":
        _SCR["scorer"] = scoring.PeakScorer(wavelength=cfg["lam"], pos_tol_rel=cfg["pos_tol"],
                                            pos_tol_inst_deg=cfg["pos_tol_inst"])
        _SCR["ref_preps"] = [_SCR["scorer"].prepare_exp(r["exp_peaks_tt"], r["exp_peaks_int"])
                             for r in cfg["refs"]]
        _SCR["profiler"] = scoring.ProfileScorer(n_cheb=cfg["bg_cheb"])
        _SCR["calc"] = XRDCalculator(wavelength=cfg["lam"])
    else:
        _SCR["analyzer"] = XRDAnalyzer(wavelength=cfg["wavelength"])


def parse_min_dist(pairs):
    """CLI pairs [["Cu-Cu", "1.85"], ...] -> {("Cu", "Cu"): 1.85, ...}."""
    if not pairs:
        return None
    rules = {}
    for pair, dist in pairs:
        a, _, b = pair.partition("-")
        if not b:
            raise ValueError(f"--min_dist pair must look like El1-El2, got {pair!r}")
        rules[tuple(sorted((a.strip(), b.strip())))] = float(dist)
    return rules


def _violates_min_dist(struct, min_pair_dist):
    """Post-generation check of the finished cell against every pair rule.

    The placement check already steers around violations; this is the
    belt-and-braces guarantee on what actually gets emitted and scored.
    """
    dmat = struct.distance_matrix
    symbols = [site.specie.symbol for site in struct]
    for (el_a, el_b), rule in min_pair_dist.items():
        idx_a = [i for i, s in enumerate(symbols) if s == el_a]
        idx_b = [i for i, s in enumerate(symbols) if s == el_b]
        if not idx_a or not idx_b:
            continue
        sub = dmat[np.ix_(idx_a, idx_b)]
        if el_a == el_b:
            sub = sub + np.eye(len(idx_a)) * 1e6  # a site is not its own contact
        if sub.min() < rule:
            return True
    return False


def _generate_candidate(cfg, seed):
    """Seed-deterministic candidate generation; None if constraints never met."""
    random.seed(seed)
    target = cfg["target"]
    rules = cfg.get("min_pair_dist")
    for _ in range(cfg["max_attempts"]):
        target_dict = target.as_dict() if target else None
        cand = StructureOps.resolve_occupancies(cfg["base"], target_comp=target_dict,
                                                max_thresh=cfg["max_thresh"],
                                                min_pair_dist=rules)
        if len(cand) == 0:  # every site drawn vacant; get_pattern would raise
            continue
        if rules and _violates_min_dist(cand, rules):
            continue
        if not target or all(abs(cand.composition.get(el, 0) - target.get(el, 0)) <= cfg["comp_dev"]
                             for el in set(target).union(cand.composition)):
            return cand
    return None


def _screen_worker(seed):
    """Absolute no-raise boundary around _screen_task.

    The SIGALRM can fire inside _screen_task's own except handler or just
    before its finally disarms it (a task expiring in the same instant it
    completes), and SystemExit bypasses `except Exception`; anything escaping
    here would take down the whole pool run instead of costing one seed.
    """
    try:
        return _screen_task(seed)
    except BaseException as exc:
        signal.alarm(0)
        return ("err", seed, type(exc).__name__, f"escaped the task boundary: {exc!r}\n")


def _screen_task(seed):
    """Generate one candidate structure and score its XRD match against the reference.

    Returns ("ok", seed, ...), ("fail", seed) or ("err", seed, exc_name, detail).
    """
    try:
        cfg = _SCR
        if cfg.get("task_timeout"):
            signal.alarm(cfg["task_timeout"])
        struct = _generate_candidate(cfg, seed)
        if struct is None:
            return ("fail", seed)

        if cfg.get("score") == "v2":
            # one diffraction calculation over the union of all reference
            # windows; each reference then sees its own angular slice
            tt_sticks, int_sticks = scoring.theoretical_sticks(
                struct, cfg["calc"], cfg["union_window"], ka2=cfg["ka2"])
            best, per_ref = None, []
            for idx, (ref, prep) in enumerate(zip(cfg["refs"], cfg["ref_preps"])):
                lo, hi = ref["window"]
                mask = (tt_sticks >= lo) & (tt_sticks <= hi)
                # merged sticks mirror what the exp peak extraction can resolve, but
                # ONLY for matching: the smeared profile represents the doublet exactly
                m_tt, m_int = scoring.merge_sticks(tt_sticks[mask], int_sticks[mask],
                                                   ref["merge_below"])
                s_peak = cfg["scorer"].score_prepared(
                    prep, scoring.q_of_twotheta(m_tt, cfg["lam"]), m_int)
                calc_prof = scoring.synth_profile(tt_sticks[mask], int_sticks[mask],
                                                  ref["grid_tt"], uvw=ref["uvw"])
                s_prof = cfg["profiler"].score(ref["net"], ref["raw"], calc_prof)
                overall = cfg["w_pos"] * s_peak + cfg["w_prof"] * s_prof
                per_ref.append(overall)
                if best is None or overall > best[0]:
                    best = (overall, s_prof, s_peak, idx)
            return ("ok", seed, best[0], best[1], best[2],
                    struct.composition.formula, StructureIO.poscar_str(struct),
                    best[3], per_ref)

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
    finally:
        if _SCR.get("task_timeout"):
            signal.alarm(0)


def _read_meminfo():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            parts = line.split()
            info[parts[0].rstrip(":")] = int(parts[1])
    return info  # values in kB


def _pss_kb(pid):
    """Proportional set size of a process — correct under fork/COW sharing."""
    try:
        with open(f"/proc/{pid}/smaps_rollup") as f:
            for line in f:
                if line.startswith("Pss:"):
                    return int(line.split()[1])
    except OSError:
        pass
    try:  # RSS fallback over-counts shared pages but never under-reports
        with open(f"/proc/{pid}/statm") as f:
            return int(f.read().split()[1]) * (os.sysconf("SC_PAGE_SIZE") // 1024)
    except (OSError, ValueError, IndexError):
        return None


class MemoryWatchdog(threading.Thread):
    """Adaptive layer of the RAM budget: polls MemAvailable every 2 s.

    Below `soft` (fraction of MemTotal) it pauses task submission; in-flight
    tasks drain and _run_pool's pause deadline rebuilds the pool if pressure
    never lifts (idle workers retain their peak heap, so waiting alone is not
    guaranteed to recover). Below `hard` it SIGKILLs the fattest worker; the
    broken-pool recovery in _run_pool then rebuilds with fewer workers.
    Submission resumes above `resume` (hysteresis). The unconditional
    per-process ceiling is RLIMIT_AS, set in _screen_init.
    """

    def __init__(self, soft=0.10, hard=0.05, resume=0.15, interval=2.0):
        super().__init__(daemon=True)
        self.soft, self.hard, self.resume_at, self.interval = soft, hard, resume, interval
        self.paused = False
        self.kills = 0
        self._executor = None
        self._halt = threading.Event()

    def attach(self, executor):
        self._executor = executor

    def worker_pids(self):
        processes = getattr(self._executor, "_processes", None) or {}
        return list(processes)

    def run(self):
        while not self._halt.wait(self.interval):
            try:
                mem = _read_meminfo()
                frac = mem["MemAvailable"] / mem["MemTotal"]
            except (OSError, KeyError, ZeroDivisionError):
                continue
            if frac < self.hard:
                sized = [(pss, pid) for pid in self.worker_pids()
                         if (pss := _pss_kb(pid)) is not None]
                if sized:
                    pss, pid = max(sized)
                    # re-validate against the live process table right before the
                    # kill: a reaped worker's pid could be recycled by the OS, and
                    # SIGKILLing a recycled pid would hit an unrelated process
                    processes = getattr(self._executor, "_processes", None) or {}
                    proc = processes.get(pid)
                    if proc is not None and proc.is_alive():
                        print(f"Memory watchdog: {frac:.0%} available < {self.hard:.0%}; "
                              f"killing fattest worker (pid {pid}, {pss // 1024} MB).", flush=True)
                        try:
                            os.kill(pid, signal.SIGKILL)
                            self.kills += 1
                        except OSError:
                            pass
                self.paused = True
            elif frac < self.soft:
                if not self.paused:
                    print(f"Memory watchdog: {frac:.0%} available < {self.soft:.0%}; "
                          f"pausing submission.", flush=True)
                self.paused = True
            elif frac > self.resume_at and self.paused:
                print(f"Memory watchdog: {frac:.0%} available; resuming submission.", flush=True)
                self.paused = False

    def halt(self):
        self._halt.set()


CU_BAND = (1.50, 1.60)  # Ka1 1.5406, Ka2 1.5444, weighted average 1.54185
_CU_DEFAULT_WAVELENGTH = 1.54059
_CU_PEAK_MIN_DIST = 0.10
_CU_POS_TOL_INST = 0.02


def resolve_instrument(args):
    """Resolve wavelength-dependent preprocessing defaults in place.

    The angular defaults (peak separation, instrumental tolerance) and the
    Ka1/Ka2 doublet are Cu-tube calibrations. Inside the Cu band they apply
    verbatim, keeping historical results bit-identical. Any other wavelength
    automatically disables Ka2 synthesis — so the given wavelength is what
    actually gets simulated — and rescales the angular defaults by
    wavelength/Ka1, since peak positions compress proportionally (sin(theta)
    scales with lambda). Explicitly passed flags always win, and every
    adjustment is announced.
    """
    if args.wavelength is None:
        args.wavelength = _CU_DEFAULT_WAVELENGTH
    cu_like = CU_BAND[0] <= args.wavelength <= CU_BAND[1]
    scale = 1.0 if cu_like else args.wavelength / scoring.CU_KA1

    notes = []
    if not cu_like and not args.no_ka2:
        args.no_ka2 = True
        notes.append("Ka2 synthesis off")
    if args.peak_min_dist is None:
        args.peak_min_dist = _CU_PEAK_MIN_DIST * scale
        if not cu_like:
            notes.append(f"peak_min_dist -> {args.peak_min_dist:.4f} deg")
    if args.pos_tol_inst is None:
        args.pos_tol_inst = _CU_POS_TOL_INST * scale
        if not cu_like:
            notes.append(f"pos_tol_inst -> {args.pos_tol_inst:.4f} deg")
    if notes:
        print(f"Non-Cu wavelength {args.wavelength} A: " + ", ".join(notes)
              + " (auto-calibrated; pass the flags to override).")
    return args


def dyn_max_2theta(args, d_min=1.0):
    ratio = args.wavelength / (2.0 * d_min)
    if args.max_2theta is not None:
        return args.max_2theta
    return 180.0 if ratio >= 1.0 else np.degrees(np.arcsin(ratio)) * 2.0


def _ref_list(reference):
    """--reference is nargs='+' now, but tolerate a bare string from old callers."""
    return [reference] if isinstance(reference, str) else list(reference)


def prepare_v2(args, max_2theta, reference=None):
    """Preprocess one experimental reference for v2 scoring.

    Returns the config fragment shared by every worker: extracted experimental
    sticks, the (decimated) Rwp grid with net and raw counts, the Caglioti
    U,V,W, and the comparison window restricted to what was actually measured.
    """
    path = reference if reference is not None else _ref_list(args.reference)[0]
    tt, raw = scoring.load_reference(path, tt_max=max_2theta)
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

    # extract_exp_sticks returns peak HEIGHTS, but pymatgen sticks are
    # INTEGRATED intensities; height * width is the area up to a constant, so
    # weight by the instrumental sigma or high-angle lines are underweighted
    # by the FWHM growth (measured 1.66x across 15-95 deg on CuSiSe)
    peaks_height = peaks_int
    peaks_int = peaks_int * scoring.caglioti_sigma(peaks_tt, *uvw)

    ka2 = not args.no_ka2
    dec = max(1, args.rwp_decimate)
    return {
        "score": "v2",
        "lam": scoring.CU_KA1 if ka2 else args.wavelength,
        "ka2": ka2,
        "window": (float(tt[0]), float(tt[-1])),
        "exp_peaks_tt": peaks_tt, "exp_peaks_int": peaks_int,
        "exp_peaks_height": peaks_height,  # display units, for plots only
        "grid_tt": tt[::dec], "net": net[::dec], "raw": raw[::dec],
        "uvw": uvw, "n_fit": n_fit, "merge_below": args.peak_min_dist,
        "pos_tol": args.pos_tol, "pos_tol_inst": args.pos_tol_inst,
        "w_pos": args.w_pos, "w_prof": args.w_prof, "bg_cheb": args.bg_cheb,
    }


def _run_pool(cfg, seeds, nproc, handle_result, window_mult=4, watchdog=None,
              max_tasks_per_child=500, max_strikes=3, pause_deadline=300.0):
    """Drive workers through a bounded in-flight window; survive worker death.

    A SIGKILLed worker (OOM killer, memory watchdog) breaks the whole
    ProcessPoolExecutor; instead of hanging forever the way Pool.imap_unordered
    did, in-flight seeds are requeued and the pool is rebuilt with 25% fewer
    workers. After the first 2*nproc completions the workers' measured PSS
    replaces the admission estimate and the pool shrinks if it does not fit
    the RAM budget. Returns the final worker count.

    Robustness rules, each earned by a reviewed failure mode:
    - a seed is abandoned only after being in flight through max_strikes pool
      breaks (a poisonous seed re-kills its worker reliably; innocent bystanders
      sharing the window do not accumulate strikes as fast);
    - two consecutive rebuilds with zero completions abort the run: a
      permanently failing initializer must not burn every seed as an error;
    - any unwind cancels the merely-queued 3/4 of the window, so Ctrl-C or
      SIGTERM waits only for the ~nproc tasks actually running;
    - a submission pause with no progress for pause_deadline seconds forces a
      pool rebuild: recycling cannot drain memory while nothing runs, and fresh
      workers actually return retained heap to the OS.
    """
    ctx = mp.get_context("forkserver")
    pending = deque(seeds)
    strikes = {}
    in_flight = {}
    handled = 0
    handled_at_break = 0
    zero_progress_breaks = 0
    warmed_up = False
    while pending or in_flight:
        in_flight = {}
        try:
            with ProcessPoolExecutor(max_workers=nproc, mp_context=ctx,
                                     initializer=_screen_init, initargs=(cfg,),
                                     max_tasks_per_child=max_tasks_per_child) as executor:
                if watchdog is not None:
                    watchdog.attach(executor)
                paused_since = None
                try:
                    while pending or in_flight:
                        while pending and len(in_flight) < nproc * window_mult \
                                and not (watchdog is not None and watchdog.paused):
                            seed = pending.popleft()
                            in_flight[executor.submit(_screen_worker, seed)] = seed
                        if not in_flight:
                            if paused_since is None:
                                paused_since = time.time()
                            elif time.time() - paused_since > pause_deadline:
                                print(f"Submission paused {pause_deadline:.0f}s with no "
                                      f"progress; rebuilding the pool to release worker "
                                      f"memory.", flush=True)
                                if watchdog is not None:
                                    watchdog.paused = False
                                raise _ShrinkPool
                            time.sleep(1.0)  # submission paused; wait for memory to recover
                            continue
                        paused_since = None
                        done, _ = wait(in_flight, timeout=5.0, return_when=FIRST_COMPLETED)
                        for future in done:
                            # pop only after result() succeeds: a future whose worker
                            # was killed raises here, and its seed must stay in
                            # in_flight so the recovery path requeues it
                            result = future.result()
                            del in_flight[future]
                            handle_result(result)
                            handled += 1
                        if not warmed_up and handled >= 2 * nproc:
                            warmed_up = True
                            fits = _measured_admission(executor)
                            if fits is not None and fits < nproc:
                                print(f"Measured worker footprint admits only {fits} workers "
                                      f"in the RAM budget; shrinking pool from {nproc}.", flush=True)
                                # drain in-flight work first so nothing completes
                                # unobserved in the dying executor and double-runs
                                for future in list(in_flight):
                                    result = future.result()
                                    del in_flight[future]
                                    handle_result(result)
                                    handled += 1
                                nproc = fits
                                raise _ShrinkPool
                except BaseException:
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise
            return nproc
        except _ShrinkPool:
            for seed in in_flight.values():
                pending.append(seed)  # nothing died; plain resubmit into the new pool
            handled_at_break = handled
        except BrokenProcessPool:
            if handled == handled_at_break:
                zero_progress_breaks += 1
                if zero_progress_breaks >= 2:
                    raise RuntimeError(
                        "worker pool broke twice with zero completed tasks — the "
                        "initializer is likely failing in every worker (its traceback "
                        "is on stderr above); aborting instead of burning seeds"
                    ) from None
            else:
                zero_progress_breaks = 0
            handled_at_break = handled
            abandoned = 0
            for seed in in_flight.values():
                strikes[seed] = strikes.get(seed, 0) + 1
                if strikes[seed] >= max_strikes:
                    abandoned += 1
                    handle_result(("err", seed, "WorkerLost",
                                   f"worker died with this seed in flight {strikes[seed]} "
                                   f"times; abandoned\n"))
                else:
                    pending.append(seed)
            nproc = max(1, nproc * 3 // 4)
            print(f"Worker pool broke (killed worker?); rebuilding with {nproc} workers, "
                  f"{len(pending)} seeds requeued"
                  + (f", {abandoned} abandoned" if abandoned else "") + ".", flush=True)
    return nproc

class _ShrinkPool(Exception):
    """Internal: rebuild the executor with fewer workers, nothing was lost."""


def _measured_admission(executor, budget_frac=0.8):
    """Workers that fit the budget, from measured PSS instead of the estimate."""
    pss = [kb for pid in (getattr(executor, "_processes", None) or {})
           if (kb := _pss_kb(pid)) is not None]
    if not pss:
        return None
    try:
        avail_kb = _read_meminfo()["MemAvailable"]
    except (OSError, KeyError):
        return None
    used_now = sum(pss)
    return max(1, int((avail_kb + used_now) * budget_frac / max(pss)))


def _build_cfg(args):
    """Load inputs and preprocess the reference into the shared worker config."""
    base_struct = StructureIO.read_cif(args.input[0])
    target = Composition(args.target_comp) if getattr(args, 'target_comp', None) else None
    max_2theta = dyn_max_2theta(args)

    cfg = {"base": base_struct, "target": target, "comp_dev": args.comp_dev, "max_thresh": args.max_thresh,
           "wavelength": args.wavelength, "max_2theta": max_2theta, "step": args.step_size, "sigma": args.sigma,
           "max_attempts": 200, "score": args.score, "task_timeout": args.task_timeout,
           "min_pair_dist": parse_min_dist(args.min_dist)}

    if args.score == "v2":
        refs = []
        for path in _ref_list(args.reference):
            v2 = prepare_v2(args, max_2theta, reference=path)
            v2["name"] = os.path.basename(path).replace(" ", "")
            refs.append(v2)
            fit_note = {-1: "user-supplied", 0: "defaults (fit unavailable)"}.get(
                v2["n_fit"], f"fit from {v2['n_fit']} reference peaks")
            print(f"v2 scoring | ref {v2['name']} | window {v2['window'][0]:.2f}-{v2['window'][1]:.2f} deg | "
                  f"{len(v2['exp_peaks_tt'])} reference peaks | Ka2 {'on' if v2['ka2'] else 'off'} | "
                  f"Caglioti U,V,W = {v2['uvw'][0]:.4f},{v2['uvw'][1]:.4f},{v2['uvw'][2]:.4f} ({fit_note})")

        calc = XRDCalculator(wavelength=refs[0]["lam"])
        for v2 in refs:
            # the same doublet/merge treatment the exp peak list got, so the
            # diagnostic compares like with like
            full_tt, full_int = scoring.theoretical_sticks(
                base_struct, calc, v2["window"], ka2=v2["ka2"], merge_below=v2["merge_below"])
            m20_val = scoring.m20(v2["exp_peaks_tt"], full_tt, v2["lam"])
            print(f"M20 indexing diagnostic ({v2['name']}): {m20_val:.1f} "
                  f"(>10 means the CIF lattice indexes the reference)")

        if not args.no_opt_scale:
            # with several references the lattice scale is refined against the
            # FIRST one only: all candidates share one cell, so order the
            # references with the trusted pattern first
            v2 = refs[0]
            full_tt, full_int = scoring.theoretical_sticks(
                base_struct, calc, v2["window"], ka2=v2["ka2"], merge_below=v2["merge_below"])
            scorer = scoring.PeakScorer(wavelength=v2["lam"], pos_tol_rel=v2["pos_tol"],
                                        pos_tol_inst_deg=v2["pos_tol_inst"])
            prep = scorer.prepare_exp(v2["exp_peaks_tt"], v2["exp_peaks_int"])
            s_opt, s_score = scoring.refine_scale(scorer, prep, full_tt, full_int)
            if s_score > 0.0:
                # d -> s*d for every reflection means a -> s*a in real space; all
                # candidates inherit this cell, so refine once, here, not per worker.
                base_struct.scale_lattice(base_struct.volume * s_opt ** 3)
                print(f"Lattice scale refined once against {v2['name']}: a'/a = {s_opt:.5f} "
                      f"(virtual-crystal S_peak {s_score:.4f})")
            else:
                print("WARNING: no lattice scale in [0.95, 1.05] overlaps the reference "
                      "at all; leaving the cell unscaled. Check wavelength and phase.")
        cfg["refs"] = refs
        cfg["union_window"] = (min(r["window"][0] for r in refs),
                               max(r["window"][1] for r in refs))
        cfg.update({k: refs[0][k] for k in ("score", "lam", "ka2", "pos_tol", "pos_tol_inst",
                                            "w_pos", "w_prof", "bg_cheb")})
    else:
        if len(_ref_list(args.reference)) > 1:
            raise SystemExit("legacy scoring supports a single --reference; use --score v2 for several.")
        ref_data = np.loadtxt(_ref_list(args.reference)[0])
        ref_data = ref_data[ref_data[:, 0] <= max_2theta]
        bg_val = args.bg_sub if args.bg_sub is not None else np.percentile(ref_data[:, 1], 5)
        ref_spec = XRDSpectrum(ref_data[:, 0], np.clip(ref_data[:, 1] - bg_val, 0, None), label="Reference/Experiment")
        ref_spec.extract_peaks()
        cfg.update({"ref": ref_spec, "comparator": XRDComparator(tolerance_2theta=0.5)})
    return cfg


def run_regen(args):
    """Regenerate one candidate from its ledger seed (generation is
    seed-deterministic; scoring consumes no randomness)."""
    cfg = _build_cfg(args)
    struct = _generate_candidate(cfg, args.regen_seed)
    if struct is None:
        print(f"Seed {args.regen_seed} never met the composition/geometry constraints.")
        return
    fp = os.path.join(args.out_dir or ".", f"POSCAR_{args.output}_seed{args.regen_seed}.vasp")
    StructureIO.write_poscar(struct, fp)
    print(f"Regenerated seed {args.regen_seed}: {struct.composition.formula} -> {fp}")


def _config_stamp(args):
    import json
    keys = ["reference", "score", "wavelength", "max_2theta", "target_comp", "comp_dev", "max_thresh", "min_dist",
            "sigma", "step_size", "pos_tol", "pos_tol_inst", "w_pos", "w_prof", "bg_cheb",
            "no_ka2", "no_fit_fwhm", "fwhm_uvw", "no_opt_scale", "peak_min_dist",
            "peak_prominence", "peak_height", "rwp_decimate", "seed_offset"]
    return json.dumps({k: getattr(args, k, None) for k in keys}, sort_keys=True)


def _read_ledger(path):
    """Parse a ledger: (done seeds, ok rows as heap tuples sans POSCAR, config stamp)."""
    done, ok_rows, stamp = set(), [], None
    formula_col = 5  # multi-reference ledgers insert ref + per-ref columns
    with open(path) as f:
        for line in f:
            if line.startswith("# config:"):
                stamp = line[len("# config:"):].strip()
                continue
            if line.startswith("# columns:") and " ref " in line:
                formula_col = 7
                continue
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) < 2 or not parts[0].isdigit():
                continue
            seed, status = int(parts[0]), parts[1]
            done.add(seed)
            if status == "ok" and len(parts) > formula_col:
                ok_rows.append((float(parts[2]), seed, float(parts[3]), float(parts[4]),
                                " ".join(parts[formula_col:])))
            elif status not in ("fail", "err") and len(parts) >= 5:
                # pre-ledger-v2 row: "seed overall prof peak formula", no status
                # column — those campaigns only logged successes, so restore them
                # rather than silently marking the seed done with no result
                try:
                    ok_rows.append((float(parts[1]), seed, float(parts[2]), float(parts[3]),
                                    " ".join(parts[4:])))
                except ValueError:
                    done.discard(seed)
    return done, ok_rows, stamp


def _write_topk(heaps, out_d, output, lbl_a, lbl_b, num_keep, cfg=None,
                announce=True, dedup=False):
    """Atomically write the ranked POSCARs, per composition group.

    Regenerates resume-restored entries (POSCAR None) from their seed when cfg
    is given. With dedup, symmetry-equivalent decorations are collapsed with
    StructureMatcher and only the best-scoring representative of each class is
    emitted — DFT-ing duplicates is the most expensive mistake this pipeline
    can make. The heaps hold extra depth (see run_screen) so dedup can backfill.
    """
    if not any(heaps.values()):
        return
    os.makedirs(out_d, exist_ok=True)
    matcher = None
    if dedup:
        from pymatgen.analysis.structure_matcher import StructureMatcher
        matcher = StructureMatcher()

    for key in sorted(heaps, key=lambda k: -max(heaps[k])[0] if heaps[k] else 0.0):
        if announce and key:
            print(f"  --- {key} ---")
        kept, n_dup, rank = [], 0, 0
        for overall, seed, prof, peak, formula, poscar in sorted(heaps[key], reverse=True):
            if rank >= num_keep:
                break
            if poscar is None:
                if cfg is None:
                    continue  # cheap checkpoint pass; the final write regenerates
                struct = _generate_candidate(cfg, seed)
                if struct is None:
                    continue
                poscar = StructureIO.poscar_str(struct)
            if matcher is not None:
                from pymatgen.core import Structure
                struct = Structure.from_str(poscar, fmt="poscar")
                if any(matcher.fit(struct, prev) for prev in kept):
                    n_dup += 1
                    continue
                kept.append(struct)
            rank += 1
            tag = f"_{key.replace(' ', '')}" if key else ""
            fp = os.path.join(out_d, f"POSCAR_{output}{tag}_rank{rank:02d}.vasp")
            with open(fp + ".tmp", "w") as f:
                f.write(poscar)
            os.replace(fp + ".tmp", fp)
            if announce:
                print(f"  rank {rank:02d}: overall={overall:.4f} ({lbl_a}={prof:.4f}, "
                      f"{lbl_b}={peak:.4f}) seed={seed} {formula} -> {fp}")
        if announce and n_dup:
            print(f"  ({n_dup} symmetry-equivalent duplicate(s) skipped)")


def run_screen(args):
    if not getattr(args, 'reference', None):
        print("Error: --reference file required for screen mode.")
        return
    cfg = _build_cfg(args)

    nproc = args.nproc if args.nproc else max(1, cpu_count() - 1)
    try:
        mem = _read_meminfo()
    except OSError:
        mem = {}
    if not args.no_mem_guard:
        # Admission: size the pool from what is allocatable NOW, not MemTotal
        # (the old cap assumed 500 MB/worker against total RAM and never bound).
        est_kb = (args.worker_mem_mb or 350) * 1024
        if "MemAvailable" in mem:
            admitted = max(1, int(mem["MemAvailable"] * 0.8 / est_kb))
            if admitted < nproc:
                print(f"MemAvailable admits {admitted} workers at ~{est_kb // 1024} MB "
                      f"each; capping (was {nproc}).")
                nproc = admitted
        if "MemTotal" in mem:
            cfg["worker_as_limit"] = int(max(2 * 2 ** 30, mem["MemTotal"] * 1024 * 0.9 / nproc))

    out_d = args.out_dir or "."
    scores_path = os.path.join(out_d, f"{args.output}_screen_scores.txt")
    errors_path = os.path.join(out_d, f"{args.output}_screen.errors")
    lbl_a, lbl_b = ("s_prof", "s_peak") if args.score == "v2" else ("profile_cos", "peak_score")
    stamp = _config_stamp(args)

    heaps = {}
    # dedup backfills from below the cut, so the heaps hold 3x depth internally
    heap_depth = args.num_keep if args.no_dedup else 3 * args.num_keep
    group_of = (lambda formula: formula) if args.keep_per_comp else (lambda formula: "")

    def push(row):
        heap = heaps.setdefault(group_of(row[4]), [])
        heapq.heappush(heap, row)
        if len(heap) > heap_depth:
            heapq.heappop(heap)

    all_seeds = range(args.seed_offset, args.seed_offset + args.num_gen)
    seeds = list(all_seeds)
    resuming = args.resume and os.path.exists(scores_path)
    if resuming:
        done_seeds, ok_rows, old_stamp = _read_ledger(scores_path)
        if old_stamp is not None and old_stamp != stamp:
            print("WARNING: resuming with a different configuration than the ledger "
                  "records; old and new scores may not be comparable.")
        for row in ok_rows:
            push(row + (None,))
        seeds = [s for s in all_seeds if s not in done_seeds]
        print(f"Resuming: {len(all_seeds) - len(seeds)} of {args.num_gen} seeds already "
              f"in the ledger; {len(seeds)} to go.")

    n_total = len(seeds)
    ref_names = [r["name"] for r in cfg["refs"]] if args.score == "v2" else _ref_list(args.reference)
    multi_ref = len(ref_names) > 1
    print(f"Screening {n_total} candidates from {args.input[0]} against {', '.join(ref_names)}")
    print(f"Wavelength: {args.wavelength} A | max 2-theta: {cfg['max_2theta']:.2f} deg | "
          f"target: {cfg['target']} | workers: {nproc}")

    state = {"done": 0, "fail": 0, "err": 0}
    t0 = time.time()

    def _sigterm(_sig, _frame):  # cluster/timeout kills take the same graceful path as Ctrl-C
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _sigterm)

    watchdog = None
    if not args.no_mem_guard:
        watchdog = MemoryWatchdog()
        watchdog.start()

    try:
        with open(scores_path, "a" if resuming else "w", buffering=1) as score_log:
            if not resuming:
                score_log.write("# rsfc screen ledger v2\n")
                score_log.write(f"# config: {stamp}\n")
                cols = f"seed  status  overall  {lbl_a}  {lbl_b}  formula" if not multi_ref \
                    else f"seed  status  overall  {lbl_a}  {lbl_b}  ref  per_ref_overall  formula"
                score_log.write(f"# columns: {cols}\n")
                if multi_ref:
                    score_log.write("# refs: " + " ".join(f"{i}={n}" for i, n in enumerate(ref_names)) + "\n")

            def handle(res):
                state["done"] += 1
                seed = res[1]
                if res[0] == "fail":
                    state["fail"] += 1
                    score_log.write(f"{seed:6d}  fail  -  -  -  -\n")
                elif res[0] == "err":
                    state["err"] += 1
                    score_log.write(f"{seed:6d}  err   -  -  -  {res[2]}\n")
                    if state["err"] <= 5:
                        with open(errors_path, "a") as ef:
                            ef.write(f"--- seed {seed}: {res[2]}\n{res[3]}\n")
                else:
                    seed, overall, prof, peak, formula, poscar = res[1:7]
                    push((overall, seed, prof, peak, formula, poscar))
                    if multi_ref:
                        per_ref = ",".join(f"{s:.6f}" for s in res[8])
                        score_log.write(f"{seed:6d}  ok    {overall:.6f}  {prof:.6f}  {peak:.6f}  "
                                        f"{ref_names[res[7]]}  {per_ref}  {formula}\n")
                    else:
                        score_log.write(f"{seed:6d}  ok    {overall:.6f}  {prof:.6f}  {peak:.6f}  {formula}\n")
                if state["done"] % 500 == 0 or state["done"] == n_total:
                    score_log.flush()
                    os.fsync(score_log.fileno())
                    rate = state["done"] / (time.time() - t0)
                    eta_min = (n_total - state["done"]) / rate / 60.0
                    top = max((max(h)[0] for h in heaps.values() if h), default=float("nan"))
                    print(f"[{state['done']}/{n_total}] best={top:.4f} failed={state['fail']} "
                          f"errors={state['err']} rate={rate:.1f}/s ETA={eta_min:.1f} min", flush=True)
                if state["done"] % 1000 == 0:
                    _write_topk(heaps, os.path.join(out_d, "checkpoint"), args.output,
                                lbl_a, lbl_b, args.num_keep, announce=False)

            if seeds:
                _run_pool(cfg, seeds, nproc, handle, watchdog=watchdog)

        print(f"\nScreening done: {n_total - state['fail'] - state['err']} scored, "
              f"{state['fail']} failed composition/geometry constraints, {state['err']} errored.")
        if state["err"]:
            print(f"First error tracebacks in {errors_path}")
    except KeyboardInterrupt:
        print(f"\nInterrupted after {state['done']}/{n_total} candidates; "
              f"writing best-so-far structures.", flush=True)
    finally:
        if watchdog is not None:
            watchdog.halt()
        n_groups = len([k for k in heaps if heaps[k]])
        print(f"All scores written to {scores_path}. "
              f"Top structures ({n_groups} composition group(s)):")
        _write_topk(heaps, out_d, args.output, lbl_a, lbl_b, args.num_keep,
                    cfg=cfg, announce=True, dedup=not args.no_dedup)
