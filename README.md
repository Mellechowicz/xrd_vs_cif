# xrd-comparator

A comprehensive command-line toolkit built on top of `pymatgen`, `scipy`, and `scikit-learn` for crystal structure manipulation, VASP output parsing, and advanced X-ray Diffraction (XRD) simulation and comparison.

## Features

This toolkit is divided into five main operating modes:

1. `randomize`: Reads a crystal structure (CIF/POSCAR) with partial occupancies and generates `N` randomized ordered structures by resolving partial occupancies and vacancies. It calculates structural penalties based on symmetry and minimum allowed atomic distances.
2. `parse`: Parses VASP `vasprun.xml` files to extract key information such as the number of ionic steps, final energies, forces, stress, and magnetic moments.
3. `plot`: Parses VASP `vasprun.xml` files and generates high-quality plots for Energy Convergence per ionic step and Total Density of States (DOS).
4. `xrd_stat`: Computes and smears XRD patterns from one or multiple `POSCAR` files. If multiple files are provided, it calculates an average profile. It can also overlay the calculated profile against an experimental reference spectrum.
5. `xrd_compare`: An advanced XRD evaluation tool that compares a theoretical structure (`POSCAR`) against an experimental reference (`.txt` or `.csv`). It evaluates profile cosine similarity, peak matching scores, and overall match probability. It also includes an optional lattice volume optimization step (`--opt_vol`) to algorithmically scale the theoretical lattice to best fit the experimental peaks.
6. `screen`: Combines `randomize` and `xrd_compare` at scale: generates `--num_gen` ordered candidates from a partially occupied CIF in parallel, scores each against an experimental reference, logs all scores, and writes the `--num_keep` best structures as POSCARs.

## Installation

Ensure you have Python 3.8+ installed. You can install the package and its dependencies locally using `pip`:

```bash
git clone <repository_url>
cd <repository_directory>
pip install .
```

This will install the required dependencies (`numpy`, `matplotlib`, `pymatgen`, `scipy`, `scikit-learn`) and register the `xrd_comparator` executable in your environment.

## Usage

The primary entry point is the `xrd_comparator` command (or running `python main.py`).

### 1. Structure Randomization
Generate 5 randomized POSCAR structures from a CIF with partial occupancies.
```bash
xrd_comparator --mode randomize --input structure.cif --num_gen 5 --out_format poscar --out_dir ./random_structs --output base_struct
```

### 2. Parse VASP Runs
Quickly extract information from one or multiple `vasprun.xml` files.
```bash
xrd_comparator --mode parse --input vasprun.xml vasprun2.xml
```

### 3. Plot VASP Data (Energy & DOS)
Generate PNG plots for energy convergence and Density of States.
```bash
xrd_comparator --mode plot --input vasprun.xml --output my_material --out_dir ./plots
```

### 4. Calculate and Plot XRD
Calculate a smeared XRD pattern from a theoretical POSCAR using a specific X-ray wavelength (default is Cu K-alpha: 1.54059 Å).
```bash
xrd_comparator --mode xrd_stat --input POSCAR --wavelength 1.54059 --output theoretical_xrd
```

### 5. Compare XRD with Experimental Data
Compare a simulated structure to an experimental dataset. Automatically detect the background, extract peaks, and calculate match probabilities.
```bash
xrd_comparator --mode xrd_compare --input POSCAR --reference exp_data.txt --output comparison_result
```

**Advanced Lattice Optimization:**
If the experimental lattice is slightly expanded or contracted due to temperature or defects, you can allow the toolkit to optimize the volume to find the best match:
```bash
xrd_comparator --mode xrd_compare --input POSCAR --reference exp_data.txt --opt_vol --opt_tol 1e-3
```

### 6. Screen Random Structures Against Experiment
Generate 10000 candidates, score them against an experimental pattern, and keep the 10 best as POSCARs:
```bash
xrd_comparator --mode screen --input structure.cif --reference exp_data.xy --wavelength 1.54185 \
    --target_comp "Cu32 Si4 S12 Se12" --comp_dev 0.5 --num_gen 10000 --num_keep 10 --out_dir ./screen_out
```

## Command-Line Arguments Reference

| Argument | Description | Default |
|----------|-------------|---------|
| `--mode` | **(Required)** Mode of operation: `randomize`, `parse`, `plot`, `xrd_stat`, `xrd_compare`. | None |
| `--input`| **(Required)** Input file(s) (e.g., `.cif`, `POSCAR`, `vasprun.xml`). | None |
| `--output`| Output file prefix/path. | `output` |
| `--out_dir`| Output directory for generated files. | Current Directory |
| `--num_gen`| Number of randomized structures to generate in `randomize` mode. | `1` |
| `--out_format`| Output format for randomized structures (`cif` or `poscar`). | `cif` |
| `--wavelength`| X-ray wavelength in Å for XRD calculation. | `1.54059` |
| `--reference`| Reference text/csv file (2Theta, Intensity) for XRD comparison. | `None` |
| `--opt_vol`| Flag to enable volume optimization to match experimental data. | `False` |
| `--opt_tol`| Tolerance for volume optimization. | `1e-3` |
| `--max_2theta`| Maximum 2-theta angle. Auto-calculated dynamically if not set. | `None` |
| `--step_size`| Grid step size in degrees for the smeared XRD profile. | `0.05` |
| `--sigma`| Gaussian smearing width for the XRD profile. | `0.15` |
| `--bg_sub`| Constant to subtract from reference XRD. Auto-calculated (5th percentile) if not set. | `None` |
| `--num_keep`| Number of best-scoring structures kept in `screen` mode. | `10` |
| `--nproc`| Worker processes in `screen` mode. Defaults to all cores but one, capped at 90% of RAM. | `None` |

## Dependencies 
 - `pymatgen~=2025.5.0`
 - `matplotlib>=3.8.3`
 - `scipy>=1.11.0`
 - `numpy>=1.26.0`
 - `scikit-learn>=1.3.0`

