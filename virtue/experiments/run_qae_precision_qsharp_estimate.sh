#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="../${PYTHONPATH:+:$PYTHONPATH}"
python qsharp_resource_estimator.py \
  --use-cartesian \
  --ks 2 \
  --lengths 8 \
  --num-sequences 4 \
  --trials 1 \
  --eval-qubits 2,3,4 \
  --grover-iters 1 \
  --run-estimate \
  --output-dir outputs/qsharp_estimate_qae_sweep_out
