#!/usr/bin/env bash
# Run on the server from the repository root. Copies the scripts and results that exist only there.
# Usage: bash collect_from_server.sh /path/to/folder/with/the/scripts
set -e
SRC=${1:-$HOME}
mkdir -p server_scripts data/results data/cifar10_indices
for f in run_cifar_official_standalone.py compare_mappings.py qcs_core.py quantum_color_space.py adapter.py qcs_setup.py; do
  if [ -f "$SRC/$f" ]; then cp "$SRC/$f" server_scripts/ && echo "copied $f"; else echo "not found: $f"; fi
done
echo
echo "Also copy by hand (edit the names):"
echo "  the per-image CIFAR-10 results      -> data/results/"
echo "  the selected CIFAR-10 test indices -> data/cifar10_indices/"
echo "  scripts for Table 1, Table 2 and Supplementary Tables S1 to S4 and S9 -> server_scripts/"
