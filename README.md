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

Dependencies: `pymatgen`, `numpy`, `scipy`, `matplotlib` (optional: `threadpoolctl`).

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

## Command-line arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--mode` | **(Required)** `randomize`, `parse`, `plot`, `report`, `xrd_stat`, `xrd_compare`, `screen`. | None |
| `--input` | **(Required)** Input file(s) (`.cif`, `POSCAR`, `vasprun.xml`). | None |
| `--output` | Output file prefix. | `output` |
| `--out_dir` | Output directory. | `.` |
| `--num_gen` | Number of structures to generate/screen. | `1` |
| `--wavelength` | X-ray wavelength in Å. | `1.54059` |
| `--reference` | Reference text file (2theta, intensity). | None |
| `--score` | Scoring engine: `v2` or `legacy`. | `v2` |
| `--pos_tol` | v2 relative lattice tolerance of the position kernel. | `0.003` |
| `--w_pos` / `--w_prof` | v2 composite weights. | `0.5` / `0.5` |
| `--fwhm_uvw U V W` | Explicit Caglioti coefficients (deg²). | fit from reference |
| `--no_ka2` | Disable K-alpha-2 doublet synthesis. | off |
| `--bg_cheb` | Chebyshev background terms inside Rwp. | `4` |
| `--no_opt_scale` | Skip the one-time lattice-scale refinement in screen mode. | off |
| `--num_keep` | Best structures kept (per group with `--keep_per_comp`). | `10` |
| `--keep_per_comp` | Rank per composition group. | off |
| `--no_dedup` | Skip StructureMatcher dedup of the final top-K. | off |
| `--nproc` | Worker processes. | cores−1, memory-capped |
| `--worker_mem_mb` | Estimated per-worker footprint for pool sizing. | `350` |
| `--no_mem_guard` | Disable admission cap, RLIMIT_AS, and watchdog. | off |
| `--task_timeout` | Per-candidate time limit in seconds (0 = off). | `120` |
| `--resume` | Continue a campaign from its ledger. | off |
| `--seed_offset` | First seed of the campaign. | `0` |
| `--regen_seed` | Regenerate one seed's structure and exit. | None |
| `--opt_vol` | Refine lattice scale in `xrd_compare`. | off |
| `--max_2theta` | Maximum 2-theta; dynamic from wavelength if unset. | None |
| `--step_size` / `--sigma` | Legacy profile grid step / Gaussian width. | `0.05` / `0.15` |
| `--bg_sub` | Legacy constant background subtraction. | 5th percentile |
| `--target_comp` / `--comp_dev` | Composition constraint and allowed deviation. | None / `0.0` |
| `--max_thresh` | Maximum interatomic distance threshold for generation. | `2.0` |

## Tests

```bash
python -m unittest discover -s tests -t .
```

Unit tests cover the peak scorer, Rwp, the instrument model, preprocessing, and lattice refinement on synthetic spectra; integration tests exercise worker-kill recovery and resume on the real screening pipeline (skipped when the `CuSiSe/` data is absent).
