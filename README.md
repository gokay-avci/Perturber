# Nanocluster Fingerprint & Emulation Tool

This project provides a suite of tools for generating, analyzing, and emulating the properties of nanoclusters. It consists of a Rust-based CLI for structural manipulation and analysis, and a Python-based pipeline for machine learning emulation using Janus-Core and AutoEmulate.

## Project Structure

-   **`src/`**: Rust source code for the `fingerprint_tool` CLI.
-   **`autoemulate_glue_ultimate_janus_mace.py`**: Main Python script for the emulation pipeline.
-   **`scripts/`**: Additional Python scripts for plotting and automation.
-   **`clusters/`**: Example or base cluster configurations (XYZ files).
-   **`ae_runs/`**: Output directory for emulation runs.
-   **`perturbed/`**: Output directory for generated perturbed structures.

## Rust CLI (`fingerprint_tool`)

The `fingerprint_tool` is a high-performance utility for processing nanocluster structures.

### Installation

Ensure you have Rust installed. Then build the project:

```bash
cargo build --release
```

The binary will be available at `target/release/fingerprint_tool`.

### Usage

The tool has two main subcommands: `process` and `perturb`.

#### 1. Process (Fingerprinting & Analysis)

Calculate overlap-matrix fingerprints, pairwise distances, and eliminate duplicates.

```bash
target/release/fingerprint_tool process \
    --input clusters/base11.xyz \
    --output-prefix posinp_ \
    --penalty-threshold 0.001 \
    --write-distances
```

**Key Flags:**
-   `--input`: Path to input XYZ file.
-   `--penalty-threshold`: Threshold for eliminating duplicate/similar structures.
-   `--write-distances`: Output a CSV of pairwise distances.
-   `--parallel`: Enable parallel computation (requires `parallel` feature).

#### 2. Perturb (Structure Generation)

Generate N perturbed variants of a nanocluster while preserving stoichiometry.

```bash
target/release/fingerprint_tool perturb \
    --input clusters/base11.xyz \
    --n 100 \
    --sigma 0.05 \
    --out perturbed_output/ \
    --format xyz-files
```

**Key Flags:**
-   `--n`: Number of structures to generate.
-   `--sigma`: Perturbation scale (Angstroms).
-   `--mode`: `s` (isotropic) or `sp` (anisotropic).
-   `--dist`: Sampling distribution (`gaussian`, `laplace`, `uniform`).
-   `--max-displacement`: Hard clip on displacement magnitude.

## Python Emulation Pipeline

The Python pipeline uses `janus-core` for energy evaluation (MLIP) and `AutoEmulate` for Gaussian Process regression to model cluster properties.

### Prerequisites

Install the required Python packages:

```bash
pip install -r requirements.txt
```

*Note: You will need a working installation of `janus-core` and a compatible MLIP model (e.g., MACE).*

### Usage

Run the main emulation script:

```bash
python autoemulate_glue_ultimate_janus_mace.py \
    --base clusters/base11.xyz \
    --out ae_runs/my_experiment \
    --sigma-min 0.01 --sigma-max 0.15 \
    --n-sigma 20 --n-repeats 10
```

**Arguments:**
-   `--base`: Path to the base nanocluster XYZ file.
-   `--out`: Output directory for results and plots.
-   `--sigma-min` / `--sigma-max`: Range of perturbation scales to sample.
-   `--n-sigma`: Number of sigma points to sample.
-   `--n-repeats`: Number of random perturbations per sigma.
-   `--arch`: MLIP architecture (default: `mace_mp`).
-   `--device`: Compute device (`cpu`, `cuda`, `mps`).

### Output

The script generates:
-   `dataset_raw.csv` & `dataset_agg.csv`: Raw and aggregated simulation data.
-   `best_model.json`: Details of the best fitted AutoEmulate model.
-   `predictions.csv`: Model predictions across the sigma range.
-   Plots: Parity plots, energy vs. sigma curves, and stability analysis.

## License

MIT OR Apache-2.0
