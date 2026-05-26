#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="../${PYTHONPATH:+:$PYTHONPATH}"
python qsharp_resource_estimator.py \
  --params-file selected_params.txt \
  --trials 3 \
  --eval-qubits 3 \
  --grover-iters 0,1,2,4 \
  --output-dir outputs/qsharp_logical_counts_selected_out
