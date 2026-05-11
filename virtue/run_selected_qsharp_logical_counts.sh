#!/usr/bin/env bash
set -euo pipefail
python qsharp_resource_estimator.py \
  --params-file selected_params.txt \
  --trials 3 \
  --eval-qubits 3 \
  --grover-iters 0,1,2,4 \
  --output-dir qsharp_logical_counts_selected_out
