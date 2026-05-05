#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import experiment1_performance as exp
import virtue as virtue_main


Pair = Tuple[int, int]


def exact_classical_best_pair(lib: virtue_main.ClassicalStateLibrary) -> Tuple[Pair, float, int]:
    best_pair: Optional[Pair] = None
    best_score = -1.0
    comparisons = 0

    for pair in lib.pairs():
        comparisons += 1
        score = lib.pair_overlap_exact(pair)
        if score > best_score:
            best_pair = pair
            best_score = score

    if best_pair is None:
        raise RuntimeError("No valid pair exists.")
    return best_pair, best_score, comparisons


def mean_or_none(values: Sequence[float]) -> Optional[float]:
    return statistics.fmean(values) if values else None


def stdev_or_zero(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def group_key(row: Dict[str, object]) -> Tuple[int, int, int]:
    return (int(row["k"]), int(row["sequence_length"]), int(row["num_sequences"]))


def run_classical_benchmark(args: argparse.Namespace) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    groups = exp.parameter_grid(args.ks, args.lengths, args.num_sequences)
    raw_rows: List[Dict[str, object]] = []

    combo_index = 0
    for group in groups:
        for trial in range(args.trials):
            trial_seed = args.seed + combo_index * 100_000 + trial
            rng = exp.random.Random(trial_seed)
            sequences = [exp.random_dna(group.sequence_length, rng) for _ in range(group.num_sequences)]

            trial_start = time.perf_counter()
            preprocess_start = time.perf_counter()
            lib = exp.build_library(sequences, group.k, quiet=args.quiet_library)
            preprocess_seconds = time.perf_counter() - preprocess_start

            search_start = time.perf_counter()
            exact_pair, exact_score, comparisons = exact_classical_best_pair(lib)
            search_seconds = time.perf_counter() - search_start
            total_seconds = time.perf_counter() - trial_start

            raw_rows.append(
                {
                    "param_label": group.label,
                    "k": group.k,
                    "sequence_length": group.sequence_length,
                    "num_sequences": group.num_sequences,
                    "trial": trial,
                    "seed": trial_seed,
                    "exact_best_pair": exact_pair,
                    "exact_best_score": exact_score,
                    "pair_comparisons": comparisons,
                    "observed_kmer_count": lib.observed_kmer_count,
                    "state_dimension": lib.state_dimension,
                    "preprocess_seconds": preprocess_seconds,
                    "classical_search_seconds": search_seconds,
                    "total_trial_seconds": total_seconds,
                    "sequences_json": json.dumps(sequences),
                }
            )

            if args.flush_every_trial:
                summary_rows = summarize_classical(raw_rows)
                write_outputs(raw_rows, summary_rows, args)

            print(
                f"{group.label} trial={trial} comparisons={comparisons} "
                f"classical_search={search_seconds:.6f}s total={total_seconds:.6f}s",
                flush=True,
            )
        combo_index += 1

    summary_rows = summarize_classical(raw_rows)
    return raw_rows, summary_rows


def summarize_classical(raw_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[int, int, int], List[Dict[str, object]]] = {}
    for row in raw_rows:
        grouped.setdefault(group_key(row), []).append(row)

    summary_rows: List[Dict[str, object]] = []
    for key in sorted(grouped):
        rows = grouped[key]
        k, length, n = key
        search_times = [float(row["classical_search_seconds"]) for row in rows]
        preprocess_times = [float(row["preprocess_seconds"]) for row in rows]
        total_times = [float(row["total_trial_seconds"]) for row in rows]
        comparisons = [float(row["pair_comparisons"]) for row in rows]
        observed = [float(row["observed_kmer_count"]) for row in rows]
        dimensions = [float(row["state_dimension"]) for row in rows]

        summary_rows.append(
            {
                "param_label": f"k={k}, L={length}, N={n}",
                "k": k,
                "sequence_length": length,
                "num_sequences": n,
                "trials": len(rows),
                "mean_classical_search_seconds": mean_or_none(search_times),
                "stdev_classical_search_seconds": stdev_or_zero(search_times),
                "mean_preprocess_seconds": mean_or_none(preprocess_times),
                "mean_total_trial_seconds": mean_or_none(total_times),
                "mean_pair_comparisons": mean_or_none(comparisons),
                "mean_observed_kmer_count": mean_or_none(observed),
                "mean_state_dimension": mean_or_none(dimensions),
            }
        )
    return summary_rows


def compare_with_quantum(
    classical_summary: Sequence[Dict[str, object]],
    quantum_summary_path: Path,
) -> List[Dict[str, object]]:
    quantum_rows = {group_key(row): row for row in read_csv_rows(quantum_summary_path)}
    comparison_rows: List[Dict[str, object]] = []

    for classical_row in classical_summary:
        key = group_key(classical_row)
        quantum_row = quantum_rows.get(key)
        if quantum_row is None:
            continue

        classical_search = float(classical_row["mean_classical_search_seconds"])
        classical_total = float(classical_row["mean_total_trial_seconds"])
        quantum_search_raw = quantum_row.get("mean_search_seconds_success") or ""
        quantum_total_raw = quantum_row.get("mean_total_trial_seconds_all") or ""
        quantum_search = float(quantum_search_raw) if quantum_search_raw else math.nan
        quantum_total = float(quantum_total_raw) if quantum_total_raw else math.nan

        comparison_rows.append(
            {
                "param_label": classical_row["param_label"],
                "k": classical_row["k"],
                "sequence_length": classical_row["sequence_length"],
                "num_sequences": classical_row["num_sequences"],
                "classical_trials": classical_row["trials"],
                "quantum_trials": quantum_row["trials"],
                "quantum_success_rate": quantum_row["success_rate"],
                "classical_mean_search_seconds": classical_search,
                "quantum_mean_search_seconds_success": quantum_search_raw,
                "quantum_vs_classical_search_ratio": (
                    quantum_search / classical_search
                    if classical_search > 0 and math.isfinite(quantum_search)
                    else ""
                ),
                "classical_mean_total_seconds": classical_total,
                "quantum_mean_total_seconds_all": quantum_total_raw,
                "quantum_vs_classical_total_ratio": (
                    quantum_total / classical_total
                    if classical_total > 0 and math.isfinite(quantum_total)
                    else ""
                ),
                "quantum_mean_grover_iters_success": quantum_row.get("mean_grover_iters_success", ""),
                "quantum_mean_qsharp_calls_success": quantum_row.get("mean_qsharp_calls_success", ""),
                "classical_mean_pair_comparisons": classical_row["mean_pair_comparisons"],
                "classical_mean_observed_kmer_count": classical_row["mean_observed_kmer_count"],
                "classical_mean_state_dimension": classical_row["mean_state_dimension"],
            }
        )

    return comparison_rows


def write_comparison_report(
    classical_summary: Sequence[Dict[str, object]],
    comparison_rows: Sequence[Dict[str, object]],
    args: argparse.Namespace,
) -> None:
    lines = [
        "# Classical vs Q# Simulator Benchmark",
        "",
        "The classical baseline computes every valid pair exactly using the same k-mer amplitude states as `virtue.py`.",
        "",
        "## Classical Summary",
        "",
        "| Parameters | Trials | Avg exact-search seconds | Avg total seconds | Avg pair comparisons |",
        "|---|---:|---:|---:|---:|",
    ]

    for row in classical_summary:
        lines.append(
            f"| {row['param_label']} | {row['trials']} | "
            f"{float(row['mean_classical_search_seconds']):.9f} | "
            f"{float(row['mean_total_trial_seconds']):.9f} | "
            f"{float(row['mean_pair_comparisons']):.1f} |"
        )

    if comparison_rows:
        lines.extend(
            [
                "",
                "## Quantum Comparison",
                "",
                "| Parameters | Q success | Classical search | Q search | Q/Classical search ratio |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in comparison_rows:
            ratio = row["quantum_vs_classical_search_ratio"]
            ratio_text = f"{float(ratio):.1f}x" if ratio != "" else "n/a"
            q_search = row["quantum_mean_search_seconds_success"]
            q_search_text = f"{float(q_search):.6f}" if q_search != "" else "n/a"
            lines.append(
                f"| {row['param_label']} | {float(row['quantum_success_rate']):.2%} | "
                f"{float(row['classical_mean_search_seconds']):.9f} | "
                f"{q_search_text} | {ratio_text} |"
            )

        finite_ratios = [
            float(row["quantum_vs_classical_search_ratio"])
            for row in comparison_rows
            if row["quantum_vs_classical_search_ratio"] != ""
        ]
        if finite_ratios:
            lines.extend(
                [
                    "",
                    "## Analysis",
                    "",
                    f"- Median Q#/classical search-time ratio: {statistics.median(finite_ratios):.1f}x.",
                    f"- Maximum Q#/classical search-time ratio: {max(finite_ratios):.1f}x.",
                    "- This comparison is against a classical state-vector simulation of the quantum circuit, not against quantum hardware.",
                    "- The classical exact baseline scales as O(N^2 * D), where D is the padded observed-k-mer state dimension. The simulator-backed Q# path scales exponentially in the number of simulated qubits.",
                ]
            )
    else:
        lines.extend(
            [
                "",
                "No quantum summary was provided or no parameter groups matched.",
            ]
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "classical_vs_quantum_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_outputs(
    raw_rows: Sequence[Dict[str, object]],
    summary_rows: Sequence[Dict[str, object]],
    args: argparse.Namespace,
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    exp.write_csv(raw_rows, args.output_dir / "classical_raw_trials.csv")
    exp.write_csv(summary_rows, args.output_dir / "classical_summary.csv")

    exp.write_svg_bar_chart(
        summary_rows,
        value_key="mean_classical_search_seconds",
        error_key="stdev_classical_search_seconds",
        title="Mean Classical Exact Search Time",
        y_label="Seconds",
        path=args.output_dir / "mean_classical_search_time.svg",
    )

    comparison_rows: List[Dict[str, object]] = []
    if args.quantum_summary is not None:
        comparison_rows = compare_with_quantum(summary_rows, args.quantum_summary)
        exp.write_csv(comparison_rows, args.output_dir / "classical_vs_quantum_comparison.csv")
        if comparison_rows:
            exp.write_svg_bar_chart(
                comparison_rows,
                value_key="quantum_vs_classical_search_ratio",
                error_key=None,
                title="Q# Simulator Search Time / Classical Exact Search Time",
                y_label="Ratio",
                path=args.output_dir / "quantum_vs_classical_search_ratio.svg",
            )

    write_comparison_report(summary_rows, comparison_rows, args)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classical exact all-pairs benchmark and optional comparison with experiment1 Q# results."
    )
    parser.add_argument("--ks", type=exp.parse_int_list, default=[2])
    parser.add_argument("--lengths", type=exp.parse_int_list, default=[8])
    parser.add_argument("--num-sequences", type=exp.parse_int_list, default=[3, 4, 5, 6])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--output-dir", type=Path, default=Path("virtue_classical_benchmark_out"))
    parser.add_argument("--quantum-summary", type=Path, default=None)
    parser.add_argument("--show-library-debug", action="store_false", dest="quiet_library")
    parser.add_argument("--no-flush-every-trial", action="store_false", dest="flush_every_trial")
    parser.set_defaults(quiet_library=True, flush_every_trial=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.trials <= 0:
        raise ValueError("trials must be positive")
    if args.quantum_summary is not None and not args.quantum_summary.exists():
        raise FileNotFoundError(args.quantum_summary)

    raw_rows, summary_rows = run_classical_benchmark(args)
    write_outputs(raw_rows, summary_rows, args)
    print(f"Classical benchmark outputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
