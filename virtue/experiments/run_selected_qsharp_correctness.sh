#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="../${PYTHONPATH:+:$PYTHONPATH}"
python experiment1_performance.py \
  --params-file selected_params.txt \
  --trials 5 \
  --eval-qubits 3 \
  --max-grover-iters 120 \
  --lambda-growth 1.2 \
  --initial-mode nonoptimal \
  --output-dir outputs/qsharp_correctness_first_optimal_out
