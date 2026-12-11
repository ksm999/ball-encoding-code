#!/usr/bin/env bash
# Quick check that the main scripts run (small samples; results are not the manuscript values except where stated).
set -e
OUT=$(mktemp -d)
python check_bounds_revised.py | tail -1                       # Theorem 2 and Table 3 bounds (exact values)
python check_image_state.py | tail -1
python check_pure_bound_64.py 1 | tail -1                      # one repetition of the L=64 check
python regen_results.py sweep --quick --step 0.5 --schemes base II --out $OUT > /dev/null && echo "sweep ok"
python make_table3.py --res $OUT > /dev/null && echo "table 3 ok"
RES=../data/results python verify_EF.py | tail -3              # Corollary 2 budgets from the deposited sweep
RES=../data/results python make_fig2_rev.py > /dev/null && echo "fig 2 ok"
python offset_experiment.py --quick --out $OUT > /dev/null && echo "offsets ok"
python make_offset_outputs.py --res $OUT --out $OUT > /dev/null && echo "fig 4 ok"
python aer_noise_experiment.py --quick --scenarios ideal thermal --out $OUT > /dev/null && echo "aer ok"
echo "all scripts ran; outputs in $OUT"
