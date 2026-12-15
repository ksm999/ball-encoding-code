# Ball encoding: a single-qubit HSL color encoding and its finite-shot recovery cost

Code and results for

> G.-J. Yoon, S. Kim and S. M. Yoon, *A single-qubit HSL color encoding and its finite-shot recovery cost*,
> Scientific Reports (under review).

Quantized RGB colors are mapped into the Bloch ball through their HSL coordinates (lightness = height,
saturation = radial fraction, hue = azimuth), prepared with one ancilla, read out by Pauli tomography and
decoded to the nearest codeword. The scripts reproduce the tables and figures of the manuscript and the
Supplementary Information, including the analyses added in the second revision.

Version 2.0.1: adds `make_fig3_rev.py`, the script for Fig. 3 of the revised manuscript (reference, ball encoding at
64^3, 128^3 and 256^3, channel-wise baseline at 256^3), and labels the hexagonal codebook "Hexagonal lattice" in Fig. 2.

Version 2.0.0 (second revision). Changes from 1.0.0:
- revised lower bounds (symmetric-subspace term for pure-state codes) and the direct check at L = 64;
- window, certified and exact decoders and their comparison (Supplementary Table S11), including CIFAR-10 estimates;
- cubic, FCC and hexagonal lattice codebooks (Table 3, Supplementary Tables S12 and S14);
- distortion against shots (Supplementary Tables S13 and S14), CIFAR-10 reweighting check;
- image-state gate count, hexagonal-codebook symmetry checks, Table 1 check, Table 4 footnote check;
- new Fig. 2 script (`make_fig2_rev.py`, replaces `make_fig2_nosphere.py`);
- the indices of the 1,000 CIFAR-10 test images used;
- a re-implementation of the CIFAR-10 runs (`run_cifar_tables.py`).

## Installation

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
The main pipeline was run with Python 3.12.3, NumPy 2.3.5, SciPy 1.16.3, scikit-image 0.26.0, Qiskit 2.5.2 and
Qiskit Aer 0.17.2. The revision checks were run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 and scikit-image
0.26.0, and those run on the server (logs in `data/results/revision_logs/`) with Python 3.8.20, NumPy 1.24.4,
SciPy 1.10.1, scikit-image 0.16.2, Qiskit 1.2.4 and Qiskit Aer 0.17.2. `python src/print_versions.py` prints
the versions of the current environment.

CIFAR-10 is not redistributed. Download the Python version from https://www.cs.toronto.edu/~kriz/cifar.html
and pass `cifar-10-batches-py/test_batch` where a script asks for it.

## Quick test

```
cd src
bash ../smoke_test.sh
```

## Reproducing the manuscript

All commands run from `src/`. Full runs use 20,000 colors per grid and seed and three seeds. Scripts that read
the shot sweep look for `results_q/` in the working directory, or in the folder given by the environment variable
`RES` (the deposited sweep is in `../data/results`).

| Item | Script | Command |
|---|---|---|
| Table 1 | `check_table1.py` | `python check_table1.py` |
| Table 2 | `verify_EF.py` (part F2) | `RES=../data/results python verify_EF.py` |
| Table 3 (bounds) | `check_bounds_revised.py`, `verify_EF.py` (F3, Corollary 2) | `python check_bounds_revised.py` |
| Table 3 (ball, cubes, Fibonacci, baseline), Fig. 2 data | `regen_results.py`, `make_table3.py` | `python regen_results.py sweep --step 0.25 --schemes base II cube hu fib --out results_q`<br>`python make_table3.py --res results_q` |
| Table 3 (lattices), Supplementary Table S12 | `lat_exact.py`, `lat_cf_precise.py`, `lat_seedwise.py`, `hex_seedwise.py` | `python lat_exact.py` and the others |
| Table 3 caption (seed spread), density near the equator | `verify_EF.py` (E, F1) | |
| Pure-state comparison at L = 64 (Results) | `check_pure_bound_64.py` | `python check_pure_bound_64.py 10` |
| Fig. 2 | `make_fig2_rev.py` | `python make_fig2_rev.py` |
| Fig. 3 | `make_fig3_rev.py` | `python make_fig3_rev.py <test_batch> ../data/cifar10_indices/selected_indices.csv .` |
| Table 4, Supplementary Tables S5 and S8 (ball rows), Supplementary Table S9 (CIFAR-10 row) | `run_cifar_tables.py` (re-implementation, see below) | `python run_cifar_tables.py <test_batch>` |
| Table 4 footnote (baseline PSNR) | `check_baseline_cifar_psnr.py` | `python check_baseline_cifar_psnr.py <test_batch>` |
| CIFAR-10 reweighting (Results) | `check_cifar_reweighting.py` | `python check_cifar_reweighting.py <test_batch> 256 20` |
| Fig. 4, Supplementary Table S6 | `offset_experiment.py`, `make_offset_outputs.py` | `python offset_experiment.py --out ../results --shots 1048576`<br>`python make_offset_outputs.py --res ../results --out ../figures` |
| Decoder (Methods), Supplementary Table S11 | `verify_ABCD.py` (A), `check_cifar_window.py` | `RES=results_q python verify_ABCD.py`<br>`python check_cifar_window.py <test_batch> 256 20` |
| Arcsin-metric decoding (S8), Supplementary Table S9 | `verify_ABCD.py` (B, C) | |
| Hue rotations, hexagonal codebook (Results, Methods, S8) | `hex_hue_assignment.py`, `hex_active_closure.py` | |
| Image-level states (Methods) | `check_image_state.py`, `check_image_gates.py` | |
| Statevector check of Eq. (6), Supplementary Figs. S3 and S4 | `make_fig_circuit.py` | `python make_fig_circuit.py prep --hue`<br>`python make_fig_circuit.py example --rgb 200 80 40 --L 256` |
| Fig. 1, Supplementary Fig. S1 | `make_fig1_mapping.py` | `python make_fig1_mapping.py --out ../figures/fig1_mapping`<br>`python make_fig1_mapping.py --layout si --out ../figures/figS_meridian` |
| Supplementary Fig. S2 | `regen_results.py`, `make_figs_n.py` | `python regen_results.py sweep --out ../results`<br>`python make_figs_n.py --results ../results --only fig_shots` |
| Supplementary Table S10 | `aer_noise_experiment.py`, `make_table_s10.py` | `python aer_noise_experiment.py --out ../aer_noise`<br>`python make_table_s10.py --res ../aer_noise` |
| Supplementary Tables S13 and S14 | `distortion_tables.py`, `lattice_distortion_tables.py` | |
| CIFAR-10 indices | `make_cifar_indices.py` | `python make_cifar_indices.py <test_batch> ../data/cifar10_indices/selected_indices.csv` |

The exact searches at 256^3 build a k-d tree over 16.8 million codewords and need several GB of memory.

**CIFAR-10 re-implementation.** The original CIFAR-10 runner was not preserved. `run_cifar_tables.py` re-implements it with the
same engine, images, budget, seeds-per-image averaging and bootstrap; its measurement random streams differ from the original
run. On the server it reproduced Table 4 to within seed variation: every exact-recovery value lies inside the 95% interval
of Table 4, the largest differences are 0.07 percentage points in exact recovery and 0.01 dB in PSNR, and the class-wise values
of Supplementary Table S5 differ by at most 0.24 points (output in `data/results/revision_logs/run_cifar_tables.out`).

**Superseded sphere encoding (Supplementary Section S1).** `regen_results.py` contains the sphere encoding (scheme `I`) used
for Supplementary Fig. S2 and the coherent-offset diagnostic. The scripts that produced Supplementary Tables S1 to S4 of this
superseded construction are not included.

## Results

`data/results/` contains the outputs used in the manuscript: `sweep_shots.csv` and `thresholds_all.json`
(Table 3, Fig. 2), `offsets.csv` (Fig. 4, Supplementary Table S6), `aer_noise_summary.csv` and
`aer_noise_channels.csv` (Supplementary Table S10). `data/results/revision_logs/` holds the printed output of
the revision checks run on the server. `data/cifar10_indices/selected_indices.csv` lists the CIFAR-10 test images used.

## License

Code: MIT (see `LICENSE`). Results in `data/`: CC BY 4.0.
