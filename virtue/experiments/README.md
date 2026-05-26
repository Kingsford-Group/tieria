# TIERIA Experiments

This directory contains the experimental scripts, parameter files, and generated outputs for the TIERIA quantum closest-pair search prototype.

The core implementation is kept one level above this directory:

- `../virtue.py`: classical preprocessing, exact baseline computation, Q# input construction, and Q# simulation helpers.
- `../qsharp/`: Q# project used for correctness/search simulation.
- `../qsharp_resource/`: Q# project used for logical resource counting and resource estimation.

## Directory structure

```text
experiments/
  README.md
  selected_params.txt
  experiment1_performance.py
  qsharp_resource_estimator.py
  run_selected_qsharp_correctness.sh
  run_selected_qsharp_logical_counts.sh
  run_selected_qsharp_estimate.sh
  run_qae_precision_qsharp_resources.sh
  run_qae_precision_qsharp_estimate.sh
  outputs/
```

## Experiments

### 1. Correctness/search experiment

This experiment runs the Q# search circuit and stops a trial as soon as an exact optimal pair is first observed.

Run:

```bash
./run_selected_qsharp_correctness.sh
```

Output directory:

```text
outputs/qsharp_correctness_first_optimal_out/
```

Important files:

- `experiment1_raw_trials.csv`: one row per trial.
- `experiment1_attempts.csv`: one row per Q# search attempt.
- `experiment1_summary.csv`: aggregated results.
- `experiment1_config.json`: parameters used for the run.

Important summary columns include:

- `success_rate`
- `mean_qsharp_calls_success`
- `mean_grover_iters_success`
- `mean_search_seconds_success`
- `mean_M`
- `mean_R_tot`

### 2. Logical resource counts

This experiment runs `qsharp.logical_counts` on selected parameter settings.

Run:

```bash
./run_selected_qsharp_logical_counts.sh
```

Output directory:

```text
outputs/qsharp_logical_counts_selected_out/
```

Important files:

- `qsharp_resource_raw.csv`
- `qsharp_resource_summary.csv`
- `qsharp_resource_config.json`

### 3. Q# resource estimation

This experiment runs `qsharp.estimate` in addition to logical resource counting. It is slower than logical counting.

Run:

```bash
./run_selected_qsharp_estimate.sh
```

Output directory:

```text
outputs/qsharp_estimate_selected_out/
```

Important files:

- `qsharp_resource_raw.csv`
- `qsharp_resource_summary.csv`
- `qsharp_resource_config.json`

### 4. QAE precision sweep

These experiments vary the number of QAE evaluation qubits.

Logical counts:

```bash
./run_qae_precision_qsharp_resources.sh
```

Resource estimation:

```bash
./run_qae_precision_qsharp_estimate.sh
```

Output directories:

```text
outputs/qsharp_logical_counts_qae_sweep_out/
outputs/qsharp_estimate_qae_sweep_out/
```

## Parameters

The default selected parameter sets are stored in:

```text
selected_params.txt
```

Each non-comment line has the format:

```text
k L N
```

where:

- `k` is the k-mer length,
- `L` is the sequence length,
- `N` is the number of sequences.

Example:

```text
2 12 3
3 12 3
4 12 3
```

## Reproducing the selected experiments

From this directory, run:

```bash
./run_selected_qsharp_correctness.sh
./run_selected_qsharp_logical_counts.sh
./run_selected_qsharp_estimate.sh
./run_qae_precision_qsharp_resources.sh
./run_qae_precision_qsharp_estimate.sh
```

All outputs are written under:

```text
outputs/
```

## Notes

The correctness/search experiment uses the measurement-returning Q# project in:

```text
../qsharp/
```

The resource-estimation experiments use the measurement-free Q# project in:

```text
../qsharp_resource/
```

This separation avoids Base-profile dynamic-value errors when running `qsharp.logical_counts` and `qsharp.estimate`.

## Cleaning generated outputs

Generated outputs can be removed with:

```bash
rm -rf outputs/*
```
