#!/usr/bin/env bash
# Quick check that every script runs (small samples; results are not the manuscript values).
set -e
OUT=$(mktemp -d)
python check_theorem2_bounds.py | tail -1
python check_codebook_bound.py | tail -1
python check_image_state.py | tail -1
python regen_results.py sweep --quick --step 0.5 --schemes base II --out $OUT > /dev/null && echo "sweep ok"
python make_table3.py --res $OUT > /dev/null && echo "table 3 ok"
python make_fig2_nosphere.py --res $OUT --out $OUT > /dev/null && echo "fig 2 ok"
python offset_experiment.py --quick --out $OUT > /dev/null && echo "offsets ok"
python make_offset_outputs.py --res $OUT --out $OUT > /dev/null && echo "fig 4 ok"
python aer_noise_experiment.py --quick --scenarios ideal thermal --out $OUT > /dev/null && echo "aer ok"
echo "all scripts ran; outputs in $OUT"
