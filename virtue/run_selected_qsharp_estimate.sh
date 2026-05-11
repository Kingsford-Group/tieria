#!/usr/bin/env bash
set -euo pipefail
python qsharp_resource_estimator.py \
  --params-file selected_params.txt \
  --trials 1 \
  --eval-qubits 3 \
  --grover-iters 0,1,2 \
  --run-estimate \
  --output-dir qsharp_estimate_selected_out
