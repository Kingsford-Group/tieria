#!/usr/bin/env bash
set -euo pipefail
python qsharp_resource_estimator.py \
  --use-cartesian \
  --ks 2 \
  --lengths 8 \
  --num-sequences 4 \
  --trials 1 \
  --eval-qubits 2,3,4 \
  --grover-iters 1 \
  --run-estimate \
  --output-dir qsharp_estimate_qae_sweep_out
