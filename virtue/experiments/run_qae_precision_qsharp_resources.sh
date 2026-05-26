#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="../${PYTHONPATH:+:$PYTHONPATH}"
python qsharp_resource_estimator.py \
  --use-cartesian \
  --ks 2 \
  --lengths 8 \
  --num-sequences 4 \
  --trials 3 \
  --eval-qubits 2,3,4,5 \
  --grover-iters 1 \
  --output-dir outputs/qsharp_logical_counts_qae_sweep_out
