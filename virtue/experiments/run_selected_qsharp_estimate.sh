#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="../${PYTHONPATH:+:$PYTHONPATH}"
python qsharp_resource_estimator.py \
  --params-file selected_params.txt \
  --trials 1 \
  --eval-qubits 3 \
  --grover-iters 0,1,2 \
  --run-estimate \
  --output-dir outputs/qsharp_estimate_selected_out
