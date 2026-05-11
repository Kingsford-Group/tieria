# TIERIA experiments v109

This version changes the correctness/search experiment back to first-optimal-observation.
It stops a trial as soon as the Q# search first observes any exact optimal pair, matching the
faster behavior of the earlier experiment scripts.

Resource estimation is unchanged from the v108 design: qsharp_resource/ is a resource-only Q#
project without measurement-returning operations, so qsharp.logical_counts and qsharp.estimate do
not trigger Base-profile dynamic-value errors.

## 1. Correctness/search, first optimal observation

Requires Q# simulation runtime:

  ./run_selected_qsharp_correctness.sh

Output directory:

  qsharp_correctness_first_optimal_out/

Important files:

  experiment1_raw_trials.csv
  experiment1_attempts.csv
  experiment1_summary.csv

The key columns are success_rate, mean_qsharp_calls_success, mean_grover_iters_success,
mean_search_seconds_success, mean_M, mean_R_tot.

## 2. Logical resource counts

  ./run_selected_qsharp_logical_counts.sh

Output directory:

  qsharp_logical_counts_selected_out/

## 3. qsharp.estimate

  ./run_selected_qsharp_estimate.sh

This can be slower. It uses fewer trials and fewer Grover-iteration values.

## 4. QAE precision sweep

  ./run_qae_precision_qsharp_resources.sh
  ./run_qae_precision_qsharp_estimate.sh

## Notes

Correctness/search uses qsharp/ and the measurement-returning operation MeasureIndexedIJAfterSearch.
Resource estimation uses qsharp_resource/ and the measurement-free operation EstimateIndexedIJSearchCircuit.
