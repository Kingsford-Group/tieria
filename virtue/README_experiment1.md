# Experiment 1: First Best-Pair Hit

This experiment benchmarks the current `virtue/` Q# search on random DNA
strings over `A/C/G/T`.

For each `(k, sequence length, number of sequences)` group, every trial:

1. Generates random DNA sequences.
2. Builds `ClassicalStateLibrary`.
3. Computes the exact best pair classically for verification only.
4. Runs the Q# BBHT-style search until the first exact best pair is measured,
   or until `--max-grover-iters` is reached.
5. Records Grover iterations, `grover_iters + 1` oracle budget, Q# call count,
   and timing.

Example:

```powershell
python virtue\experiment1_performance.py `
  --ks 2,3 `
  --lengths 5,8 `
  --num-sequences 3,4 `
  --trials 5 `
  --eval-qubits 3 `
  --max-grover-iters 200 `
  --output-dir virtue_experiment1_out
```
python experiment1_performance.py `
  --ks 2,3 `
  --lengths 5,8 `
  --num-sequences 3,4 `
  --trials 5 `
  --eval-qubits 3 `
  --max-grover-iters 200 `
  --output-dir virtue_experiment1_out

python experiment1_performance.py \
  --ks 2,3 \
  --lengths 5,8 \
  --num-sequences 3,4 \
  --trials 5 \
  --eval-qubits 3 \
  --max-grover-iters 200 \
  --output-dir virtue_experiment1_out
  

Outputs:

- `experiment1_raw_trials.csv`: one row per trial.
- `experiment1_attempts.csv`: one row per Q# measurement attempt.
- `experiment1_summary.csv`: grouped averages and success rates.
- `mean_grover_iters_to_best.svg`: mean cumulative Grover iterations to first
  best-pair hit.
- `mean_search_time_to_best.svg`: mean search wall time to first best-pair hit.
- `success_rate.svg`: fraction of trials that hit the best pair before the cap.
- `experiment1_report.md`: generated summary and analysis.

Notes:

- The plotted averages are conditional on successful trials. Check
  `success_rate.svg` and `failures` in the summary before comparing groups.
- `grover_iters_to_best` is the sum of selected Grover iterations. The separate
  `oracle_budget_to_best` column tracks the BBHT-style cost `grover_iters + 1`.
- `--initial-mode nonoptimal` is the default so the random initial classical
  candidate does not trivially count as finding the best pair when avoidable.
