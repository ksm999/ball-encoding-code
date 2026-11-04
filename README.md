# Ball encoding: single-qubit HSL color encoding with order-optimal finite-shot recovery

Code and results for

> G.-J. Yoon, S. Kim and S. M. Yoon, *A single-qubit HSL color encoding with order-optimal
> finite-shot recovery*, Scientific Reports (under review).

Quantized RGB colors are mapped into the Bloch ball through their HSL coordinates (lightness = height,
saturation = radial fraction, hue = azimuth), prepared with one ancilla, read out by Pauli tomography and
decoded to the nearest codeword. The scripts reproduce every table and figure of the manuscript and the
Supplementary Information.

## Installation

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Tested with Python 3.12.3, NumPy 2.3.5, SciPy 1.16.3, scikit-image 0.26.0, Qiskit 2.5.2 and Qiskit Aer 0.17.2
(`python src/print_versions.py` prints the versions of the current environment).

CIFAR-10 is not redistributed. Download the Python version from https://www.cs.toronto.edu/~kriz/cifar.html
and pass `cifar-10-batches-py/test_batch` where a script asks for `--pickle`. The indices of the 1,000 test
images used are in `data/cifar10_indices/`.

## Quick test (about one minute)

```
cd src
bash ../smoke_test.sh
```

## Reproducing the manuscript

All commands run from `src/`. Full runs use 20,000 colors per grid and seed and three seeds.

| Item | Script | Command |
|---|---|---|
| Fig. 1 | `make_fig1_mapping.py` | `python make_fig1_mapping.py --out ../figures/fig1_mapping` |
| Table 1 | `server_scripts/` (see below) | |
| Table 2 | `server_scripts/` (see below) | |
| Table 3, Fig. 2 | `regen_results.py`, `make_table3.py`, `make_fig2_nosphere.py` | `python regen_results.py sweep --step 0.25 --schemes base II cube hu fib --out ../results_q`<br>`python make_table3.py --res ../results_q`<br>`python make_fig2_nosphere.py --res ../results_q --out ../figures` |
| Table 4, Supplementary Table S5 | `server_scripts/` (see below) | |
| Fig. 3 | `regen_results.py` | `python regen_results.py fig3 --pickle <test_batch> --out ../results` |
| Fig. 4, Supplementary Table S6 | `offset_experiment.py`, `make_offset_outputs.py` | `python offset_experiment.py --out ../results --shots 1048576`<br>`python make_offset_outputs.py --res ../results --out ../figures` |
| Theorem 2, Corollary 2, image-level state (Methods) | `check_theorem2_bounds.py`, `check_codebook_bound.py`, `check_image_state.py` | `python check_theorem2_bounds.py` (and the other two) |
| Statevector check of Eq. (6), Supplementary Figs. S3 and S4 | `make_fig_circuit.py` | `python make_fig_circuit.py prep --hue`<br>`python make_fig_circuit.py example --rgb 200 80 40 --L 256` |
| Supplementary Fig. S1 | `make_fig1_mapping.py` | `python make_fig1_mapping.py --layout si --out ../figures/figS_meridian` |
| Supplementary Fig. S2 | `regen_results.py`, `make_figs_n.py` | `python regen_results.py sweep --out ../results`<br>`python make_figs_n.py --results ../results --only fig_shots` |
| Supplementary Tables S1 to S4 | `server_scripts/` (see below) | |
| Supplementary Table S9 | `server_scripts/` (see below) | |
| Supplementary Table S10 | `aer_noise_experiment.py`, `make_table_s10.py` | `python aer_noise_experiment.py --out ../aer_noise`<br>`python make_table_s10.py --res ../aer_noise` |
| Fig. 3 input check | `check_fig3_official.py` | `python check_fig3_official.py --npz ../results/cifar_examples.npz --pickle <test_batch>` |

The 0.25-step sweep at 256^3 builds a k-d tree over 16.8 million points for the Fibonacci code and needs
about 2 GB of memory.

## Results

`data/results/` contains the outputs used in the manuscript: `sweep_shots.csv` and `thresholds_all.json`
(Table 3, Fig. 2), `offsets.csv` (Fig. 4, Supplementary Table S6), `aer_noise_summary.csv` and
`aer_noise_channels.csv` (Supplementary Table S10).

## Server scripts

<!-- TODO: list the scripts copied into server_scripts/ and the item each reproduces -->

## License

Code: MIT (see `LICENSE`). Results in `data/`: CC BY 4.0.
