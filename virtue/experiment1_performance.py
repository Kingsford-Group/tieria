#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import html
import io
import json
import math
import random
import statistics
import time
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import virtue as virtue_main


DNA_ALPHABET = ("A", "C", "G", "T")
Pair = Tuple[int, int]


@dataclass(frozen=True)
class ParameterGroup:
    k: int
    sequence_length: int
    num_sequences: int

    @property
    def label(self) -> str:
        return f"k={self.k}, L={self.sequence_length}, N={self.num_sequences}"


def parse_int_list(raw: str) -> List[int]:
    values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected at least one integer")
    return values


def random_dna(length: int, rng: random.Random) -> str:
    if length <= 0:
        raise ValueError("sequence length must be positive")
    return "".join(rng.choice(DNA_ALPHABET) for _ in range(length))


def mean_or_none(values: Sequence[float]) -> Optional[float]:
    return statistics.fmean(values) if values else None


def stdev_or_zero(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    return statistics.stdev(values)


def fmt_optional(value: Optional[float], digits: int = 6) -> str:
    if value is None or math.isnan(value):
        return ""
    return f"{value:.{digits}f}"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_csv(rows: Sequence[Dict[str, object]], path: Path, fieldnames: Optional[Sequence[str]] = None) -> None:
    ensure_dir(path.parent)
    if fieldnames is None:
        keys: List[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def build_library(sequences: Sequence[str], k: int, *, quiet: bool) -> virtue_main.ClassicalStateLibrary:
    if not quiet:
        return virtue_main.ClassicalStateLibrary(sequences=sequences, k=k)

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        return virtue_main.ClassicalStateLibrary(sequences=sequences, k=k)


def optimal_pairs(lib: virtue_main.ClassicalStateLibrary) -> Tuple[List[Pair], float]:
    exact_pair, exact_score = virtue_main.exact_best_pair(lib)
    pairs = [
        pair
        for pair in lib.pairs()
        if math.isclose(lib.pair_overlap_exact(pair), exact_score, rel_tol=1e-12, abs_tol=1e-12)
    ]
    if exact_pair not in pairs:
        pairs.append(exact_pair)
    return pairs, exact_score


def choose_initial_pair(
    lib: virtue_main.ClassicalStateLibrary,
    optimal: Sequence[Pair],
    rng: random.Random,
    *,
    mode: str,
) -> Pair:
    pairs = lib.pairs()
    if mode == "random":
        return pairs[rng.randrange(len(pairs))]

    if mode == "nonoptimal":
        optimal_set = set(optimal)
        nonoptimal = [pair for pair in pairs if pair not in optimal_set]
        if nonoptimal:
            return nonoptimal[rng.randrange(len(nonoptimal))]
        return pairs[rng.randrange(len(pairs))]

    raise ValueError(f"unknown initial mode: {mode}")


def run_until_first_optimal_pair(
    lib: virtue_main.ClassicalStateLibrary,
    *,
    eval_qubits: int,
    rng: random.Random,
    max_grover_iters: int,
    max_calls: int,
    lambda_growth: float,
    initial_mode: str,
    abort_on_measurement_error: bool,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    optimal, exact_score = optimal_pairs(lib)
    optimal_set = set(optimal)
    initial_pair = choose_initial_pair(lib, optimal, rng, mode=initial_mode)
    current_best_pair = initial_pair
    current_best_score = lib.pair_overlap_exact(current_best_pair)

    attempts: List[Dict[str, object]] = []
    search_space_size = virtue_main.ordered_search_space_size(lib)
    grover_cap = virtue_main.bbht_grover_cap(search_space_size)

    search_start = time.perf_counter()
    if current_best_pair in optimal_set:
        elapsed = time.perf_counter() - search_start
        minimum_grover_iters = 1
        return (
            {
                "success": True,
                "failure_reason": "",
                "hit_initial": True,
                "found_pair": current_best_pair,
                "found_score": current_best_score,
                "initial_best_pair": initial_pair,
                "initial_best_score": current_best_score,
                "exact_best_pair": optimal[0],
                "exact_best_score": exact_score,
                "optimal_pair_count": len(optimal),
                "grover_iters_to_best": minimum_grover_iters,
                "oracle_budget_to_best": minimum_grover_iters + 1,
                "qsharp_calls_to_best": 1,
                "search_seconds": elapsed,
                "qsharp_seconds": 0.0,
                "rounds": 1,
                "ordered_search_space_size": search_space_size,
            },
            attempts,
        )

    total_grover_iters = 0
    total_oracle_budget = 0
    qsharp_calls = 0
    qsharp_seconds = 0.0
    round_index = 0

    while total_grover_iters < max_grover_iters and qsharp_calls < max_calls:
        threshold = virtue_main.similarity_threshold_for_strict_improvement(current_best_score)
        m = 1.0
        round_improved = False

        while total_grover_iters < max_grover_iters and qsharp_calls < max_calls:
            remaining_grover_iters = max_grover_iters - total_grover_iters
            if remaining_grover_iters <= 0:
                break

            upper = min(int(math.ceil(m)) - 1, grover_cap - 1, remaining_grover_iters)
            upper = max(0, upper)
            if upper <= 0:
                grover_iters = 1
            else:
                grover_iters = rng.randint(1, upper)

            call_start = time.perf_counter()
            raw_state_index: Optional[int] = None
            candidate_pair: Optional[Pair] = None
            candidate_score: Optional[float] = None
            measurement_failed = False
            error_message = ""

            try:
                candidate_pair, raw_state_index = virtue_main.measure_valid_pair_candidate(
                    lib=lib,
                    eval_qubits=eval_qubits,
                    similarity_threshold=threshold,
                    grover_iters=grover_iters,
                )
            except Exception as exc:  # Q# runtime failures should be visible in the output.
                measurement_failed = True
                error_message = f"{type(exc).__name__}: {exc}"
                if abort_on_measurement_error:
                    elapsed = time.perf_counter() - search_start
                    return (
                        {
                            "success": False,
                            "failure_reason": f"measurement_error: {error_message}",
                            "hit_initial": False,
                            "found_pair": None,
                            "found_score": None,
                            "initial_best_pair": initial_pair,
                            "initial_best_score": lib.pair_overlap_exact(initial_pair),
                            "exact_best_pair": optimal[0],
                            "exact_best_score": exact_score,
                            "optimal_pair_count": len(optimal),
                            "grover_iters_to_best": total_grover_iters,
                            "oracle_budget_to_best": total_oracle_budget,
                            "qsharp_calls_to_best": qsharp_calls,
                            "search_seconds": elapsed,
                            "qsharp_seconds": qsharp_seconds,
                            "rounds": round_index + 1,
                            "ordered_search_space_size": search_space_size,
                        },
                        attempts,
                    )

            call_seconds = time.perf_counter() - call_start
            qsharp_seconds += call_seconds
            qsharp_calls += 1
            total_grover_iters += grover_iters
            total_oracle_budget += grover_iters + 1

            improved = False
            is_optimal = False
            if candidate_pair is not None:
                candidate_score = lib.pair_overlap_exact(candidate_pair)
                improved = candidate_score > current_best_score
                is_optimal = (
                    candidate_pair in optimal_set
                    or math.isclose(candidate_score, exact_score, rel_tol=1e-12, abs_tol=1e-12)
                )

            attempts.append(
                {
                    "round": round_index,
                    "call": qsharp_calls,
                    "threshold": threshold,
                    "m": m,
                    "grover_iters": grover_iters,
                    "cumulative_grover_iters": total_grover_iters,
                    "cumulative_oracle_budget": total_oracle_budget,
                    "raw_state_index": raw_state_index,
                    "candidate_pair": candidate_pair,
                    "candidate_score": candidate_score,
                    "current_best_pair_before": current_best_pair,
                    "current_best_score_before": current_best_score,
                    "improved": improved,
                    "is_optimal": is_optimal,
                    "measurement_failed": measurement_failed,
                    "error": error_message,
                    "call_seconds": call_seconds,
                }
            )

            if is_optimal:
                elapsed = time.perf_counter() - search_start
                return (
                    {
                        "success": True,
                        "failure_reason": "",
                        "hit_initial": False,
                        "found_pair": candidate_pair,
                        "found_score": candidate_score,
                        "initial_best_pair": initial_pair,
                        "initial_best_score": lib.pair_overlap_exact(initial_pair),
                        "exact_best_pair": optimal[0],
                        "exact_best_score": exact_score,
                        "optimal_pair_count": len(optimal),
                        "grover_iters_to_best": total_grover_iters,
                        "oracle_budget_to_best": total_oracle_budget,
                        "qsharp_calls_to_best": qsharp_calls,
                        "search_seconds": elapsed,
                        "qsharp_seconds": qsharp_seconds,
                        "rounds": round_index + 1,
                        "ordered_search_space_size": search_space_size,
                    },
                    attempts,
                )

            if improved and candidate_pair is not None and candidate_score is not None:
                current_best_pair = candidate_pair
                current_best_score = candidate_score
                round_improved = True
                break

            m = min(float(grover_cap), lambda_growth * m)

        round_index += 1
        if not round_improved and total_grover_iters >= max_grover_iters:
            break

    elapsed = time.perf_counter() - search_start
    failure_reason = "max_calls_reached" if qsharp_calls >= max_calls else "max_grover_iters_reached"
    return (
        {
            "success": False,
            "failure_reason": failure_reason,
            "hit_initial": False,
            "found_pair": None,
            "found_score": None,
            "initial_best_pair": initial_pair,
            "initial_best_score": lib.pair_overlap_exact(initial_pair),
            "exact_best_pair": optimal[0],
            "exact_best_score": exact_score,
            "optimal_pair_count": len(optimal),
            "grover_iters_to_best": total_grover_iters,
            "oracle_budget_to_best": total_oracle_budget,
            "qsharp_calls_to_best": qsharp_calls,
            "search_seconds": elapsed,
            "qsharp_seconds": qsharp_seconds,
            "rounds": round_index,
            "ordered_search_space_size": search_space_size,
        },
        attempts,
    )


def parameter_grid(ks: Sequence[int], lengths: Sequence[int], num_sequences: Sequence[int]) -> List[ParameterGroup]:
    groups = [
        ParameterGroup(k=k, sequence_length=length, num_sequences=n)
        for k in ks
        for length in lengths
        for n in num_sequences
    ]
    for group in groups:
        if group.k <= 0:
            raise ValueError("k must be positive")
        if group.sequence_length < group.k:
            raise ValueError(f"sequence length {group.sequence_length} is smaller than k={group.k}")
        if group.num_sequences < 2:
            raise ValueError("num_sequences must be at least 2")
    return groups


def warm_up_qsharp(eval_qubits: int) -> None:
    sequences = ["ACGTT", "ACGTA", "TTTTA"]
    lib = build_library(sequences, 2, quiet=True)
    virtue_main.measure_valid_pair_candidate(
        lib=lib,
        eval_qubits=eval_qubits,
        similarity_threshold=0.0,
        grover_iters=1,
    )


def run_experiment(args: argparse.Namespace) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    groups = parameter_grid(args.ks, args.lengths, args.num_sequences)
    raw_rows: List[Dict[str, object]] = []
    attempt_rows: List[Dict[str, object]] = []

    if args.warmup:
        warm_up_qsharp(args.eval_qubits)

    combo_index = 0
    for group in groups:
        for trial in range(args.trials):
            trial_seed = args.seed + combo_index * 100_000 + trial
            rng = random.Random(trial_seed)
            sequences = [random_dna(group.sequence_length, rng) for _ in range(group.num_sequences)]

            trial_start = time.perf_counter()
            preprocess_start = time.perf_counter()
            lib = build_library(sequences, group.k, quiet=args.quiet_library)
            preprocess_seconds = time.perf_counter() - preprocess_start

            max_calls = args.max_calls
            if max_calls is None:
                max_calls = max(20, 4 * args.max_grover_iters + 20)

            result, attempts = run_until_first_optimal_pair(
                lib,
                eval_qubits=args.eval_qubits,
                rng=rng,
                max_grover_iters=args.max_grover_iters,
                max_calls=max_calls,
                lambda_growth=args.lambda_growth,
                initial_mode=args.initial_mode,
                abort_on_measurement_error=not args.keep_going_on_measurement_error,
            )
            total_trial_seconds = time.perf_counter() - trial_start

            row = {
                "param_label": group.label,
                "k": group.k,
                "sequence_length": group.sequence_length,
                "num_sequences": group.num_sequences,
                "trial": trial,
                "seed": trial_seed,
                "success": result["success"],
                "failure_reason": result["failure_reason"],
                "hit_initial": result["hit_initial"],
                "initial_best_pair": result["initial_best_pair"],
                "initial_best_score": result["initial_best_score"],
                "found_pair": result["found_pair"],
                "found_score": result["found_score"],
                "exact_best_pair": result["exact_best_pair"],
                "exact_best_score": result["exact_best_score"],
                "optimal_pair_count": result["optimal_pair_count"],
                "grover_iters_to_best": result["grover_iters_to_best"],
                "oracle_budget_to_best": result["oracle_budget_to_best"],
                "qsharp_calls_to_best": result["qsharp_calls_to_best"],
                "rounds": result["rounds"],
                "ordered_search_space_size": result["ordered_search_space_size"],
                "preprocess_seconds": preprocess_seconds,
                "search_seconds": result["search_seconds"],
                "qsharp_seconds": result["qsharp_seconds"],
                "total_trial_seconds": total_trial_seconds,
                "sequences_json": json.dumps(sequences),
            }
            raw_rows.append(row)

            for attempt_index, attempt in enumerate(attempts):
                attempt_rows.append(
                    {
                        "param_label": group.label,
                        "k": group.k,
                        "sequence_length": group.sequence_length,
                        "num_sequences": group.num_sequences,
                        "trial": trial,
                        "seed": trial_seed,
                        "attempt_index": attempt_index,
                        **attempt,
                    }
                )

            if args.flush_every_trial:
                write_outputs(raw_rows, attempt_rows, summarize(raw_rows), args)

            print(
                f"{group.label} trial={trial} success={result['success']} "
                f"grover={result['grover_iters_to_best']} "
                f"time={float(result['search_seconds']):.3f}s",
                flush=True,
            )
        combo_index += 1

    summary_rows = summarize(raw_rows)
    return raw_rows, attempt_rows, summary_rows


def summarize(raw_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[int, int, int], List[Dict[str, object]]] = {}
    for row in raw_rows:
        key = (int(row["k"]), int(row["sequence_length"]), int(row["num_sequences"]))
        grouped.setdefault(key, []).append(row)

    summary_rows: List[Dict[str, object]] = []
    for key in sorted(grouped):
        group_rows = grouped[key]
        success_rows = [row for row in group_rows if as_bool(row["success"])]
        initial_hits = [row for row in group_rows if as_bool(row["hit_initial"])]

        grover_success = [float(row["grover_iters_to_best"]) for row in success_rows]
        budget_success = [float(row["oracle_budget_to_best"]) for row in success_rows]
        calls_success = [float(row["qsharp_calls_to_best"]) for row in success_rows]
        calls_all = [float(row["qsharp_calls_to_best"]) for row in group_rows]
        search_success = [float(row["search_seconds"]) for row in success_rows]
        qsharp_success = [float(row["qsharp_seconds"]) for row in success_rows]
        total_all = [float(row["total_trial_seconds"]) for row in group_rows]
        preprocess_all = [float(row["preprocess_seconds"]) for row in group_rows]

        trials = len(group_rows)
        successes = len(success_rows)
        k, length, n = key
        summary_rows.append(
            {
                "param_label": f"k={k}, L={length}, N={n}",
                "k": k,
                "sequence_length": length,
                "num_sequences": n,
                "trials": trials,
                "successes": successes,
                "failures": trials - successes,
                "success_rate": successes / trials if trials else 0.0,
                "initial_hit_rate": len(initial_hits) / trials if trials else 0.0,
                "mean_grover_iters_success": mean_or_none(grover_success),
                "stdev_grover_iters_success": stdev_or_zero(grover_success),
                "mean_oracle_budget_success": mean_or_none(budget_success),
                "mean_qsharp_calls_success": mean_or_none(calls_success),
                "min_qsharp_calls_success": min(calls_success) if calls_success else None,
                "max_qsharp_calls_success": max(calls_success) if calls_success else None,
                "min_qsharp_calls_all": min(calls_all) if calls_all else None,
                "max_qsharp_calls_all": max(calls_all) if calls_all else None,
                "mean_search_seconds_success": mean_or_none(search_success),
                "stdev_search_seconds_success": stdev_or_zero(search_success),
                "mean_qsharp_seconds_success": mean_or_none(qsharp_success),
                "mean_preprocess_seconds_all": mean_or_none(preprocess_all),
                "mean_total_trial_seconds_all": mean_or_none(total_all),
                "ordered_search_space_size": int(group_rows[0]["ordered_search_space_size"]),
                "mean_exact_best_score": mean_or_none([float(row["exact_best_score"]) for row in group_rows]),
                "mean_optimal_pair_count": mean_or_none([float(row["optimal_pair_count"]) for row in group_rows]),
            }
        )
    return summary_rows


def nice_y_max(value: float) -> float:
    if value <= 0:
        return 1.0
    exponent = math.floor(math.log10(value))
    base = 10**exponent
    scaled = value / base
    if scaled <= 1:
        nice = 1
    elif scaled <= 2:
        nice = 2
    elif scaled <= 5:
        nice = 5
    else:
        nice = 10
    return nice * base


def as_float_or_none(value: object) -> Optional[float]:
    if value is None or value == "":
        return None
    return float(value)


def as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def write_svg_bar_chart(
    rows: Sequence[Dict[str, object]],
    *,
    value_key: str,
    error_key: Optional[str],
    title: str,
    y_label: str,
    path: Path,
) -> None:
    ensure_dir(path.parent)
    labels = [str(row["param_label"]) for row in rows]
    values = [as_float_or_none(row.get(value_key)) for row in rows]
    errors = [as_float_or_none(row.get(error_key)) if error_key else 0.0 for row in rows]

    finite_tops = [
        value + (error or 0.0)
        for value, error in zip(values, errors)
        if value is not None and math.isfinite(value)
    ]
    y_max = nice_y_max(max(finite_tops) * 1.15) if finite_tops else 1.0

    width = max(900, 120 * len(rows) + 140)
    height = 560
    left = 84
    right = 36
    top = 54
    bottom = 150
    plot_width = width - left - right
    plot_height = height - top - bottom
    bar_gap = 18
    slot = plot_width / max(1, len(rows))
    bar_width = max(22, min(58, slot - bar_gap))

    def x_center(index: int) -> float:
        return left + slot * index + slot / 2

    def y_pos(value: float) -> float:
        return top + plot_height - (value / y_max) * plot_height

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text{font-family:Arial,Helvetica,sans-serif;fill:#1f2937}",
        ".grid{stroke:#e5e7eb;stroke-width:1}",
        ".axis{stroke:#374151;stroke-width:1.4}",
        ".bar{fill:#2563eb}",
        ".missing{fill:#d1d5db}",
        ".err{stroke:#111827;stroke-width:1.4}",
        "</style>",
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-size="18" font-weight="700">{html.escape(title)}</text>',
        f'<text x="22" y="{top + plot_height / 2}" text-anchor="middle" font-size="13" transform="rotate(-90 22 {top + plot_height / 2})">{html.escape(y_label)}</text>',
    ]

    for tick in range(6):
        value = y_max * tick / 5
        y = y_pos(value)
        parts.append(f'<line class="grid" x1="{left}" y1="{y:.2f}" x2="{width - right}" y2="{y:.2f}"/>')
        parts.append(f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" font-size="11">{value:.3g}</text>')

    parts.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}"/>')
    parts.append(f'<line class="axis" x1="{left}" y1="{top + plot_height}" x2="{width - right}" y2="{top + plot_height}"/>')

    for index, label in enumerate(labels):
        cx = x_center(index)
        value = values[index]
        error = errors[index] or 0.0

        if value is None or not math.isfinite(value):
            bar_height = 0
            y = top + plot_height
            parts.append(
                f'<rect class="missing" x="{cx - bar_width / 2:.2f}" y="{y - 2:.2f}" width="{bar_width:.2f}" height="2"/>'
            )
            parts.append(f'<text x="{cx}" y="{y - 8:.2f}" text-anchor="middle" font-size="11">n/a</text>')
        else:
            y = y_pos(value)
            bar_height = top + plot_height - y
            parts.append(
                f'<rect class="bar" x="{cx - bar_width / 2:.2f}" y="{y:.2f}" width="{bar_width:.2f}" height="{bar_height:.2f}"/>'
            )
            if error > 0:
                y_low = y_pos(max(0.0, value - error))
                y_high = y_pos(value + error)
                parts.append(f'<line class="err" x1="{cx:.2f}" y1="{y_high:.2f}" x2="{cx:.2f}" y2="{y_low:.2f}"/>')
                parts.append(f'<line class="err" x1="{cx - 5:.2f}" y1="{y_high:.2f}" x2="{cx + 5:.2f}" y2="{y_high:.2f}"/>')
                parts.append(f'<line class="err" x1="{cx - 5:.2f}" y1="{y_low:.2f}" x2="{cx + 5:.2f}" y2="{y_low:.2f}"/>')

        safe_label = html.escape(label)
        parts.append(
            f'<text x="{cx}" y="{top + plot_height + 18}" text-anchor="end" font-size="11" transform="rotate(-38 {cx} {top + plot_height + 18})">{safe_label}</text>'
        )

    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_report(summary_rows: Sequence[Dict[str, object]], args: argparse.Namespace, output_dir: Path) -> None:
    report_path = output_dir / "experiment1_report.md"
    successes = [row for row in summary_rows if int(row["successes"]) > 0]
    low_success = [row for row in summary_rows if float(row["success_rate"]) < 1.0]

    lines = [
        "# Experiment 1 Report",
        "",
        "This run searches random DNA datasets until the first exact best pair is observed, or until the configured cap is reached.",
        "",
        "## Configuration",
        "",
        f"- k values: {args.ks}",
        f"- sequence lengths: {args.lengths}",
        f"- sequence counts: {args.num_sequences}",
        f"- trials per group: {args.trials}",
        f"- eval qubits: {args.eval_qubits}",
        f"- max cumulative Grover iterations: {args.max_grover_iters}",
        f"- lambda growth: {args.lambda_growth}",
        f"- initial mode: {args.initial_mode}",
        "",
        "## Summary",
        "",
        "| Parameters | Success | Avg Grover iters | Avg search seconds | Avg Q# calls | Q# calls success min-max | Q# calls all min-max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for row in summary_rows:
        avg_grover = fmt_optional(as_float_or_none(row["mean_grover_iters_success"]), 3)
        avg_time = fmt_optional(as_float_or_none(row["mean_search_seconds_success"]), 3)
        avg_calls = fmt_optional(as_float_or_none(row["mean_qsharp_calls_success"]), 3)
        success_min = fmt_optional(as_float_or_none(row.get("min_qsharp_calls_success")), 0)
        success_max = fmt_optional(as_float_or_none(row.get("max_qsharp_calls_success")), 0)
        all_min = fmt_optional(as_float_or_none(row.get("min_qsharp_calls_all")), 0)
        all_max = fmt_optional(as_float_or_none(row.get("max_qsharp_calls_all")), 0)
        success_range = f"{success_min}-{success_max}" if success_min and success_max else "n/a"
        all_range = f"{all_min}-{all_max}" if all_min and all_max else "n/a"
        lines.append(
            f"| {row['param_label']} | {int(row['successes'])}/{int(row['trials'])} "
            f"({float(row['success_rate']):.2%}) | {avg_grover or 'n/a'} | {avg_time or 'n/a'} | "
            f"{avg_calls or 'n/a'} | {success_range} | {all_range} |"
        )

    lines.extend(["", "## Analysis", ""])

    if successes:
        slowest_time = max(
            successes,
            key=lambda row: as_float_or_none(row["mean_search_seconds_success"]) or -1.0,
        )
        most_iters = max(
            successes,
            key=lambda row: as_float_or_none(row["mean_grover_iters_success"]) or -1.0,
        )
        lines.append(
            f"- Slowest successful group by mean search time: {slowest_time['param_label']} "
            f"at {float(slowest_time['mean_search_seconds_success']):.3f}s."
        )
        lines.append(
            f"- Highest successful mean Grover iteration count: {most_iters['param_label']} "
            f"at {float(most_iters['mean_grover_iters_success']):.3f}."
        )
    else:
        lines.append("- No group found the exact best pair before the cap; increase the cap or reduce the parameter grid.")

    if low_success:
        labels = ", ".join(str(row["param_label"]) for row in low_success)
        lines.append(f"- Groups with failures before the cap: {labels}. Treat their averages as conditional on successful trials.")
    else:
        lines.append("- Every group reached the exact best pair within the configured cap.")

    lines.append(
        "- Increasing N expands the ordered search space as N^2, so the Grover-side search scale is expected to grow roughly with N. "
        "Increasing sequence length and k mainly increases state-preparation/data-register cost and can therefore increase wall time even when the Grover count is similar."
    )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_outputs(
    raw_rows: Sequence[Dict[str, object]],
    attempt_rows: Sequence[Dict[str, object]],
    summary_rows: Sequence[Dict[str, object]],
    args: argparse.Namespace,
) -> None:
    output_dir = args.output_dir
    ensure_dir(output_dir)

    write_csv(raw_rows, output_dir / "experiment1_raw_trials.csv")
    if args.write_attempts:
        write_csv(attempt_rows, output_dir / "experiment1_attempts.csv")
    write_csv(summary_rows, output_dir / "experiment1_summary.csv")

    config = {
        "ks": args.ks,
        "lengths": args.lengths,
        "num_sequences": args.num_sequences,
        "trials": args.trials,
        "eval_qubits": args.eval_qubits,
        "max_grover_iters": args.max_grover_iters,
        "max_calls": args.max_calls,
        "lambda_growth": args.lambda_growth,
        "seed": args.seed,
        "initial_mode": args.initial_mode,
        "warmup": args.warmup,
    }
    (output_dir / "experiment1_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    write_svg_bar_chart(
        summary_rows,
        value_key="mean_grover_iters_success",
        error_key="stdev_grover_iters_success",
        title="Mean Grover Iterations to First Best Pair",
        y_label="Grover iterations",
        path=output_dir / "mean_grover_iters_to_best.svg",
    )
    write_svg_bar_chart(
        summary_rows,
        value_key="mean_search_seconds_success",
        error_key="stdev_search_seconds_success",
        title="Mean Search Time to First Best Pair",
        y_label="Seconds",
        path=output_dir / "mean_search_time_to_best.svg",
    )
    write_svg_bar_chart(
        summary_rows,
        value_key="success_rate",
        error_key=None,
        title="Success Rate Before Cap",
        y_label="Success rate",
        path=output_dir / "success_rate.svg",
    )
    write_report(summary_rows, args, output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment 1: random DNA performance sweep for the current virtue/ Q# search. "
            "Each trial runs until the first exact best pair is observed or the Grover-iteration cap is reached."
        )
    )
    parser.add_argument("--ks", type=parse_int_list, default=[2, 3], help="Comma-separated k values.")
    parser.add_argument("--lengths", type=parse_int_list, default=[5, 8], help="Comma-separated sequence lengths.")
    parser.add_argument("--num-sequences", type=parse_int_list, default=[3, 4], help="Comma-separated sequence counts.")
    parser.add_argument("--trials", type=int, default=3, help="Trials per parameter group.")
    parser.add_argument("--eval-qubits", type=int, default=3)
    parser.add_argument("--max-grover-iters", type=int, default=200)
    parser.add_argument("--max-calls", type=int, default=None)
    parser.add_argument("--lambda-growth", type=float, default=6.0 / 5.0)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--output-dir", type=Path, default=Path("virtue_experiment1_out"))
    parser.add_argument("--initial-mode", choices=("nonoptimal", "random"), default="nonoptimal")
    parser.add_argument("--no-warmup", action="store_false", dest="warmup", help="Disable Q# warm-up call.")
    parser.add_argument("--show-library-debug", action="store_false", dest="quiet_library")
    parser.add_argument("--no-attempts", action="store_false", dest="write_attempts")
    parser.add_argument("--no-flush-every-trial", action="store_false", dest="flush_every_trial")
    parser.add_argument("--keep-going-on-measurement-error", action="store_true")
    parser.set_defaults(warmup=True, quiet_library=True, write_attempts=True, flush_every_trial=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.trials <= 0:
        raise ValueError("trials must be positive")
    if args.eval_qubits <= 0:
        raise ValueError("eval-qubits must be positive")
    if args.max_grover_iters <= 0:
        raise ValueError("max-grover-iters must be positive")
    if args.lambda_growth <= 1.0:
        raise ValueError("lambda-growth must be greater than 1")

    raw_rows, attempt_rows, summary_rows = run_experiment(args)
    write_outputs(raw_rows, attempt_rows, summary_rows, args)
    print(f"Experiment 1 outputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
