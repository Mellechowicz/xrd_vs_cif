# xrd-comparator

A command-line toolkit built on top of `pymatgen` and `scipy` for crystal structure manipulation, VASP output parsing, and X-ray Diffraction (XRD) simulation, comparison, and large-scale screening of ordered approximants against experimental powder patterns.

## Operating modes

1. `randomize`: Reads a crystal structure (CIF/POSCAR) with partial occupancies and generates `N` randomized ordered structures by resolving partial occupancies and vacancies. It calculates structural penalties based on symmetry and minimum allowed atomic distances.
2. `parse`: Parses VASP `vasprun.xml` files to extract key information such as the number of ionic steps, final energies, forces, stress, and magnetic moments.
3. `plot`: Parses VASP `vasprun.xml` files and generates plots for energy convergence per ionic step and total density of states (DOS).
4. `xrd_stat`: Computes and smears XRD patterns from one or multiple `POSCAR` files. If multiple files are provided, it calculates an average profile, optionally overlaid on an experimental reference.
5. `xrd_compare`: Compares a theoretical structure (`POSCAR`) against an experimental reference (two-column `2theta intensity` text). Reports the peak position score, R<sub>wp</sub>, and the overall score, with optional lattice-scale refinement (`--opt_vol`).
6. `screen`: Combines `randomize` and `xrd_compare` at scale: generates `--num_gen` ordered candidates from a partially occupied CIF in parallel, scores each against an experimental reference, logs every result to a resumable ledger, and writes the best structures as POSCARs (per composition group with `--keep_per_comp`, symmetry-deduplicated by default).

## Scoring

Two engines are available via `--score` (default `v2`):

**v2** scores candidates as `w_pos * S_peak + w_prof * (1 - Rwp)`:

- **S_peak** matches the discrete diffraction sticks of the candidate one-to-one against peaks extracted from the experiment (`scipy.optimize.linear_sum_assignment`), in Q-space, where a relative lattice error is a constant relative shift. Each pair earns `sqrt(Ie*It) * exp(-dQ^2 / 2 tau(Q)^2)` with `tau(Q)^2 = (pos_tol * Q)^2 + tau_inst^2`, normalized so unmatched intensity on either side lowers the score. Position errors therefore cost score continuously and with the physically correct `tan(theta)` angle dependence.
- **Rwp** is the weighted-profile residual from Rietveld practice, with the scale factor and a low-order Chebyshev background refined analytically and Poisson weights taken from the raw counts.
- The instrument is modeled: Caglioti angle-dependent peak widths (`FWHM^2 = U tan^2 + V tan + W`, fit from the reference by default) and the Cu K-alpha-1/2 doublet (2:1, on by default) so the split experimental lines above ~30 deg match instead of counting as errors.
- The experimental pattern gets a rolling-percentile background subtraction and physical-unit peak picking (separations in degrees, thresholds as fractions of the strongest peak); scoring is restricted to the measured window.
- Screen mode refines the shared lattice scale once against the reference before the pool starts and prints a de Wolff M20 indexing diagnostic.

**legacy** preserves the original cosine-similarity + binary-window peak matching for comparison with old campaigns.

## Installation

Python 3.11+ is required (`concurrent.futures` with `max_tasks_per_child`).

```bash
git clone <repository_url>
cd <repository_directory>
pip install .
```

Packaging is declared in `pyproject.toml`; dependencies (`pymatgen`, `numpy`, `scipy`, `matplotlib`) install automatically. `pip install ".[perf]"` adds `threadpoolctl` for reliable in-worker BLAS thread pinning.

## Usage

### Screen random structures against experiment
```bash
xrd_comparator --mode screen --input structure.cif --reference exp_data.xy --wavelength 1.54185 \
    --target_comp "Cu32 Si4 S12 Se12" --comp_dev 0.5 --num_gen 10000 --num_keep 10 \
    --keep_per_comp --out_dir ./screen_out
```

Every seed is recorded in `<output>_screen_scores.txt` (the ledger) with its status and scores; the resolved configuration is stamped in the header. The run is robust by construction:

- A worker crash, a pathological candidate, or a `MemoryError` costs one seed, never the campaign; the first tracebacks land in `<output>_screen.errors`.
- A killed worker (OOM or otherwise) triggers a pool rebuild with fewer workers; nothing hangs and no seed is lost.
- RAM is budgeted three ways: pool admission from `MemAvailable` (re-checked against measured worker footprints after warmup), a per-worker `RLIMIT_AS` ceiling, and a watchdog that pauses submission at 10% available memory and kills the fattest worker at 5%. Disable with `--no_mem_guard`.
- Ctrl-C or SIGTERM still writes the ranked structures collected so far.

Interrupted campaigns continue exactly where they stopped:
```bash
xrd_comparator --mode screen ... --num_gen 10000 --resume
```

Extend a finished campaign with fresh candidates:
```bash
xrd_comparator --mode screen ... --num_gen 10000 --seed_offset 10000
```

Recover any structure from its ledger seed:
```bash
xrd_comparator --mode screen ... --regen_seed 4242
```

### Compare one structure with experimental data
```bash
xrd_comparator --mode xrd_compare --input POSCAR --reference exp_data.xy --wavelength 1.54185 --opt_vol -v
```

### Structure randomization
```bash
xrd_comparator --mode randomize --input structure.cif --num_gen 5 --out_format poscar --out_dir ./random_structs
```

### VASP parsing and plotting
```bash
xrd_comparator --mode parse --input vasprun.xml
xrd_comparator --mode plot --input vasprun.xml --output my_material
```

## Command-line reference

### General and I/O

| Flag | Default | Description | Example |
|------|---------|-------------|---------|
| `--config` | none | TOML file supplying any long option as a key (`mode = "screen"`, `num_gen = 30000`, `reference = ["a.xy", "b.xy"]`, `min_dist = [["Cu-Cu", 1.85]]`). Values act as defaults: anything also typed on the command line wins. Unknown keys and invalid choices are rejected up front. The ledger stamps the *resolved* values, so `--resume` compatibility does not depend on how they were supplied. | `--config screen.toml` |
| `--mode` | required | Operating mode: `randomize`, `parse`, `plot`, `report`, `xrd_stat`, `xrd_compare`, `screen`. | `--mode screen` |
| `--input` | required | One or more input files; the kind depends on the mode: CIF for `randomize`/`screen`, POSCAR for `report`/`xrd_stat`/`xrd_compare`, `vasprun.xml` for `parse`/`plot`. | `--input Cu8SiS3Se3_refined.cif` |
| `--output` | `output` | Prefix stamped into every generated file name (ledger, POSCARs, plots). | `--output cu8` |
| `--out_dir` | `.` | Directory for generated files; created if missing. | `--out_dir screen_out` |
| `-v`, `--vis` | off | Save plots in `report` and `xrd_compare`. No effect in `screen`. | `-v` |

### Structure generation (`randomize`, `screen`)

| Flag | Default | Description | Example |
|------|---------|-------------|---------|
| `--num_gen` | `1` | Structures to generate (`randomize`) or candidates to screen. | `--num_gen 50000` |
| `--out_format` | `cif` | Output format in `randomize` mode: `cif` or `poscar`. | `--out_format poscar` |
| `--target_comp` | none | Target composition of the generated **cell**, not the reduced formula — for a Z=4 cell, ask for the full cell content. | `--target_comp "Cu32 Si4 S12 Se12"` |
| `--comp_dev` | `0.0` | Allowed per-element deviation from `--target_comp`, in atoms. The default demands an exact hit, which random occupancy draws rarely achieve — `0.5` is the practical choice. | `--comp_dev 0.5` |
| `--max_thresh` | `2.0` | Å. A placed atom must have at least one neighbor within this distance (a connectivity cutoff, **not** a minimum distance — the minimum is `0.5*(r_i+r_j)` from atomic radii). | `--max_thresh 2.0` |
| `--min_dist` | none | Minimum allowed distance for one element pair, overriding the atomic-radius floor where stricter; enforced during placement AND verified on the finished cell. Repeatable. | `--min_dist Cu-Cu 1.85` |

### XRD geometry (all XRD modes)

| Flag | Default | Description | Example |
|------|---------|-------------|---------|
| `--wavelength` | `1.54059` | X-ray wavelength in Å. A value **outside the Cu band (1.50–1.60 Å)** automatically disables Kα₂ synthesis (so this wavelength is what actually gets simulated) and rescales the angular preprocessing defaults by λ/λ<sub>Kα₁</sub>, with a startup notice. Inside the band, Cu behavior applies: simulation runs at Kα₁ and this flag sets the 2θ window. | `--wavelength 0.1652` |
| `--reference` | none | Two-column text file(s) (2θ, counts). Required by `screen` and `xrd_compare` — and by `--regen_seed` (see interactions). `screen` with `--score v2` accepts several files: every candidate is scored against each and ranked by its **best** match; the ledger gains `ref` (winning file) and `per_ref_overall` (comma-joined per-reference scores) columns, and lattice-scale refinement uses the *first* file, so list the trusted pattern first. `xrd_compare` and legacy scoring use only the first. | `--reference Cu8SiS3Se3_long.xy` or `--reference phaseA.xy phaseB.xy` |
| `--max_2theta` | dynamic | Upper 2θ limit. Unset: derived from `--wavelength` at d_min = 1 Å (≈100.9° for Cu). v2 additionally clips to the measured reference range. | `--max_2theta 90` |

### Scoring — v2 engine (default; `screen`, `xrd_compare`)

| Flag | Default | Description | Example |
|------|---------|-------------|---------|
| `--score` | `v2` | `v2`: one-to-one Q-space stick matching + scale-refined R<sub>wp</sub>. `legacy`: original cosine + binary 0.5° window, kept for comparison with pre-overhaul campaigns. | `--score legacy` |
| `--pos_tol` | `0.003` | Relative lattice-mismatch tolerance of the position kernel (0.3% in d-spacing). A peak off by 1× the tolerance keeps ~60% of its credit, by 3× essentially none. Tighten to sharpen position discrimination. | `--pos_tol 0.002` |
| `--pos_tol_inst` | `0.02` (Cu) | Constant instrumental 2θ tolerance in degrees, added in quadrature — the kernel width floor at low angle. Auto-scaled by λ/λ<sub>Kα₁</sub> for non-Cu wavelengths. | `--pos_tol_inst 0.03` |
| `--w_pos`, `--w_prof` | `0.5`, `0.5` | Composite weights: `S = w_pos*S_peak + w_prof*(1-Rwp)`. Not renormalized — keep the sum at 1 or scores leave [0, 1]. | `--w_pos 0.7 --w_prof 0.3` |
| `--fwhm_uvw U V W` | fit | Explicit Caglioti coefficients in deg² (`FWHM² = U tan²θ + V tanθ + W`). Overrides both the fit and `--no_fit_fwhm`. | `--fwhm_uvw 0.005 -0.003 0.004` |
| `--no_fit_fwhm` | off | Skip fitting U,V,W from the reference peaks; use built-in lab-instrument defaults. | `--no_fit_fwhm` |
| `--no_ka2` | off | Disable Kα₂ doublet synthesis. Automatic for non-Cu wavelengths; pass it explicitly only for **monochromated Cu-band** data (e.g. a Ge(111) incident-beam setup). | `--no_ka2 --wavelength 1.5406` |
| `--bg_cheb` | `4` | Chebyshev background terms refined inside R<sub>wp</sub> (`0` disables). More terms handle rougher residual backgrounds but eventually start absorbing broad peaks. | `--bg_cheb 6` |
| `--peak_min_dist` | `0.10` (Cu) | Degrees. Minimum separation for experimental peak picking, **and** the resolution below which close theoretical sticks (e.g. Kα₁/Kα₂ companions) are merged for matching. Auto-scaled by λ/λ<sub>Kα₁</sub> for non-Cu wavelengths; sensible Cu range 0.05–0.15 (see interactions). | `--peak_min_dist 0.08` |
| `--peak_prominence` | `0.02` | Experimental peak prominence threshold, as a fraction of the strongest background-subtracted peak. | `--peak_prominence 0.01` |
| `--peak_height` | `0.01` | Experimental peak height floor, same units. | `--peak_height 0.005` |
| `--no_opt_scale` | off | Skip the one-time lattice-scale refinement against the reference before the screen starts. | `--no_opt_scale` |
| `--rwp_decimate` | `4` | Evaluate R<sub>wp</sub> on every Nth experimental grid point. `4` on a 0.005° grid still leaves 4× the legacy profile resolution; `1` is ~4× slower with no observed ranking benefit. | `--rwp_decimate 2` |

### Scoring — legacy profile knobs (also `report`/`xrd_stat` visuals)

| Flag | Default | Description | Example |
|------|---------|-------------|---------|
| `--sigma` | `0.15` | Degrees. Constant Gaussian smearing width. Ignored by v2 scoring (Caglioti widths replace it). | `--sigma 0.10` |
| `--step_size` | `0.05` | Degrees. Simulated profile grid step. Ignored by v2 scoring. | `--step_size 0.02` |
| `--bg_sub` | 5th pctile | Constant subtracted from the reference counts. Legacy only — v2 always uses the rolling background. | `--bg_sub 8000` |
| `--opt_vol` | off | Refine the lattice scale in `xrd_compare` (both engines). No effect in `screen`, which refines automatically unless `--no_opt_scale`. | `--opt_vol` |
| `--opt_tol` | `1e-3` | Optimizer tolerance; used only by legacy `--opt_vol`. | `--opt_tol 1e-2` |

### Screen — selection

| Flag | Default | Description | Example |
|------|---------|-------------|---------|
| `--num_keep` | `10` | Best structures written as POSCARs — per composition group when `--keep_per_comp` is set. | `--num_keep 20` |
| `--keep_per_comp` | off | One ranked list per cell composition, so a single stoichiometry cannot monopolize every slot. Output volume is `num_keep × groups`. | `--keep_per_comp` |
| `--no_dedup` | off | Skip the StructureMatcher dedup of the final ranks. With dedup on (default), the internal heap holds 3× depth so skipped duplicates backfill. | `--no_dedup` |

### Screen — execution and robustness

| Flag | Default | Description | Example |
|------|---------|-------------|---------|
| `--nproc` | cores−1 | Worker processes. May be reduced by the memory admission check at launch and again after the warmup footprint measurement. | `--nproc 16` |
| `--worker_mem_mb` | `350` | Per-worker RAM estimate used to size the pool until the measured value takes over. Sizing only — the enforcement is `RLIMIT_AS` and the watchdog. | `--worker_mem_mb 500` |
| `--no_mem_guard` | off | Disable all three memory layers (admission cap, per-worker `RLIMIT_AS`, watchdog). Debugging only. | `--no_mem_guard` |
| `--task_timeout` | `120` | Seconds per candidate inside the worker; `0` disables. A timed-out candidate costs one `err` ledger row, not the run. | `--task_timeout 300` |
| `--resume` | off | Continue from the ledger found in `--out_dir` under the same `--output` prefix: recorded seeds are skipped and the top-K is rebuilt from the ledger. | `--resume` |
| `--seed_offset` | `0` | First seed of the campaign. The seed is the candidate's identity: same seed + same generation flags ⇒ the same structure, forever. | `--seed_offset 50000` |
| `--regen_seed` | none | Regenerate one seed's structure and exit. Must be invoked with the campaign's exact flags — the ledger's `# config:` header records them. | `--regen_seed 4242` |

## Problematic flag interactions

| Combination | What actually happens | Recommendation |
|-------------|----------------------|----------------|
| `--score legacy` + any v2 flag (`--pos_tol`, `--w_pos/--w_prof`, `--fwhm_uvw`, `--no_ka2`, `--bg_cheb`, `--peak_*`, `--rwp_decimate`, `--no_opt_scale`) | Silently ignored. | Drop them, or drop `--score legacy`. |
| `--score v2` + `--sigma` / `--step_size` / `--bg_sub` | Ignored by v2 scoring (they still shape `report`/`xrd_stat` plots). | Control the v2 profile with `--fwhm_uvw`/`--bg_cheb` instead. |
| Cu-band `--wavelength` + default Kα₂ | Within 1.50–1.60 Å the wavelength is **not** what gets simulated (Kα₁ is); it only sets the 2θ window. Outside the band this footgun no longer exists — Kα₂ turns off automatically and the wavelength is simulated as given. | Inside the band, pass the tube average for the window; add `--no_ka2` only for monochromated Cu data. |
| `--target_comp` + default `--comp_dev 0.0` | Exact-composition constraint: most random draws fail, screening slows to a crawl and the ledger fills with `fail` rows. | Use `--comp_dev 0.5` unless you genuinely need exact counts. |
| `--comp_dev` without `--target_comp` | No effect at all. | Add `--target_comp` or remove it. |
| `--resume` + different `--out_dir` or `--output` | The ledger lives at `out_dir/output_screen_scores.txt`; a different pair silently starts a fresh campaign instead of resuming. | Resume with the campaign's exact `--out_dir`/`--output`. |
| `--resume` + changed scoring flags | New scores land in the same ledger and heap as the old, incomparable ones. The config-stamp mismatch prints a warning — except for pre-overhaul ledgers, which carry no stamp, so resuming an old legacy-scored ledger under `--score v2` mixes score scales **silently**. | Resume old campaigns only with `--score legacy`; rescore under v2 in a fresh `--out_dir`. |
| `--resume` + changed `--seed_offset`/`--num_gen` | Only seeds inside the *new* range run, but every ledger-recorded result still counts toward the top-K regardless of range. | Fine for extending; don't shrink the range and expect old seeds to disappear. |
| `--regen_seed` + flags differing from the campaign | Generation consumes RNG identically only under the same `--input`, `--target_comp`, `--comp_dev`, `--max_thresh`; the lattice additionally depends on `--reference` and the scale-refinement flags. Wrong flags ⇒ a *different*, valid-looking structure with no error. | Copy the flag set from the ledger's `# config:` header; `--reference` is required even for regeneration. |
| `--keep_per_comp` + loose `--comp_dev` | Every composition in the window gets its own `num_keep` ranked list — dozens of POSCARs at `--comp_dev 1.5`. | Intended, but budget `num_keep × groups` files. |
| dedup (default) + heavily duplicated top | The heap holds 3×`num_keep`; if more than 2/3 of it is symmetry-equivalent, fewer than `num_keep` unique files are emitted. | Rare in practice; raise `--num_keep` or pass `--no_dedup` to inspect raw ranks. |
| `--task_timeout 0` + a wedged pymatgen call | The worker occupies its slot until the pool happens to break or the run ends. | Keep a nonzero timeout for unattended campaigns. |
| `--no_mem_guard` + large `--nproc` | Nothing stands between you and the kernel OOM killer; each kill costs a pool rebuild at 75% size. | Only for debugging on a machine you're watching. |
| `--peak_min_dist` outside ~0.05–0.15° (Cu scale) | Above ~0.3°: genuinely distinct reflections merge on both the experimental and theoretical side, blurring position information. Below ~0.05° with `--no_ka2` on Cu data: resolved Kα₂ satellites become unmatched experimental peaks that depress every candidate's score. | Stay in 0.05–0.15° for lab Cu data; for other wavelengths the auto-scaled default is the right starting point. |
| `--max_2theta` beyond the reference range | v2 clips to the measured window (harmless). Legacy zero-fills the gap and penalizes candidates with peaks there. | Let the dynamic default and the reference range negotiate. |
| `--w_pos + --w_prof ≠ 1` | Scores leave [0, 1]. Ranking within a run is unaffected, but scores stop being comparable across runs. | Keep the weights summing to 1. |
| `--fwhm_uvw` + `--no_fit_fwhm` | `--fwhm_uvw` wins; `--no_fit_fwhm` is redundant. | Pass one or the other. |
| `--min_dist` + ambitious `--target_comp` | The distance rule caps how many atoms of the constrained element fit in the cell; a target above that geometric ceiling makes every candidate `fail` after max attempts. | Probe first: generate a few cells with the rule and no target, and check the achieved counts. |
| `--seed_offset` overlapping an earlier campaign, without `--resume` | The same seeds are regenerated and rescored into a separate ledger — duplicated work, and duplicated structures if you pool the outputs. | Extend campaigns with disjoint ranges, or use `--resume` on the original ledger. |

## Tests

```bash
python -m unittest discover -s tests -t .
```

Unit tests cover the peak scorer, Rwp, the instrument model, preprocessing, and lattice refinement on synthetic spectra; integration tests exercise worker-kill recovery and resume on the real screening pipeline (skipped when the `CuSiSe/` data is absent).
