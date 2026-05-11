#!/usr/bin/env bash
set -euo pipefail
python experiment1_performance.py \
  --params-file selected_params.txt \
  --trials 5 \
  --eval-qubits 3 \
  --max-grover-iters 120 \
  --lambda-growth 1.2 \
  --initial-mode nonoptimal \
  --output-dir qsharp_correctness_first_optimal_out
