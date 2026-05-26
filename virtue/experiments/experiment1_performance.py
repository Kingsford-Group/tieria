#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import statistics
import sys
import time
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
VIRTUE_DIR = SCRIPT_DIR.parent
if str(VIRTUE_DIR) not in sys.path:
    sys.path.insert(0, str(VIRTUE_DIR))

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


def parse_param_file(path: Path) -> List[ParameterGroup]:
    groups: List[ParameterGroup] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", " ").split()
        if len(parts) != 3:
            raise ValueError(f"Bad parameter line {line!r}; expected k L N")
        k, L, N = map(int, parts)
        groups.append(ParameterGroup(k=k, sequence_length=L, num_sequences=N))
    return groups


def random_dna(length: int, rng: random.Random) -> str:
    if length <= 0:
        raise ValueError("sequence length must be positive")
    return "".join(rng.choice(DNA_ALPHABET) for _ in range(length))


def mean_or_none(values: Sequence[float]) -> Optional[float]:
    return statistics.fmean(values) if values else None


def as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"true", "1", "yes"}
    return bool(value)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_csv(rows: Sequence[Dict[str, object]], path: Path) -> None:
    ensure_dir(path.parent)
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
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
        pair for pair in lib.pairs()
        if math.isclose(lib.pair_overlap_exact(pair), exact_score, rel_tol=1e-12, abs_tol=1e-12)
    ]
    if exact_pair not in pairs:
        pairs.append(exact_pair)
    return pairs, exact_score


def choose_initial_pair(lib: virtue_main.ClassicalStateLibrary, optimal: Sequence[Pair], rng: random.Random, *, mode: str) -> Pair:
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


def support_stats(lib: virtue_main.ClassicalStateLibrary) -> Tuple[float, int]:
    supports = [len(d) for d in lib.distributions]
    return statistics.fmean(supports), max(supports)


def schedule_size(lib: virtue_main.ClassicalStateLibrary) -> int:
    prefix_lens_all, _, _, _ = virtue_main.sparse_schedule_inputs(lib)
    return sum(len(x) for x in prefix_lens_all)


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
        return ({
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
            "grover_iters_to_best": 0,
            "oracle_budget_to_best": 0,
            "qsharp_calls_to_best": 0,
            "search_seconds": elapsed,
            "qsharp_seconds": 0.0,
            "rounds": 0,
            "ordered_search_space_size": search_space_size,
        }, attempts)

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
            grover_iters = 1 if upper <= 0 else rng.randint(1, upper)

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
            except Exception as exc:
                measurement_failed = True
                error_message = f"{type(exc).__name__}: {exc}"
                if abort_on_measurement_error:
                    elapsed = time.perf_counter() - search_start
                    return ({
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
                    }, attempts)

            call_seconds = time.perf_counter() - call_start
            qsharp_seconds += call_seconds
            qsharp_calls += 1
            total_grover_iters += grover_iters
            total_oracle_budget += grover_iters + 1

            improved = False
            is_optimal = False
            candidate_pair_position: Optional[int] = None
            if candidate_pair is not None:
                candidate_score = lib.pair_overlap_exact(candidate_pair)
                candidate_pair_position = lib.pair_position(candidate_pair)
                improved = candidate_score > current_best_score
                is_optimal = (
                    candidate_pair in optimal_set
                    or math.isclose(candidate_score, exact_score, rel_tol=1e-12, abs_tol=1e-12)
                )

            attempts.append({
                "round": round_index,
                "call": qsharp_calls,
                "threshold": threshold,
                "m": m,
                "grover_iters": grover_iters,
                "cumulative_grover_iters": total_grover_iters,
                "cumulative_oracle_budget": total_oracle_budget,
                "raw_state_index": raw_state_index,
                "candidate_pair": candidate_pair,
                "candidate_pair_position": candidate_pair_position,
                "candidate_score": candidate_score,
                "current_best_pair_before": current_best_pair,
                "current_best_score_before": current_best_score,
                "improved": improved,
                "is_optimal": is_optimal,
                "measurement_failed": measurement_failed,
                "error": error_message,
                "call_seconds": call_seconds,
            })

            if is_optimal:
                elapsed = time.perf_counter() - search_start
                return ({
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
                }, attempts)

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
    return ({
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
    }, attempts)


def parameter_grid(ks: Sequence[int], lengths: Sequence[int], num_sequences: Sequence[int]) -> List[ParameterGroup]:
    groups = [ParameterGroup(k=k, sequence_length=length, num_sequences=n) for k in ks for length in lengths for n in num_sequences]
    validate_groups(groups)
    return groups


def validate_groups(groups: Sequence[ParameterGroup]) -> None:
    for group in groups:
        if group.k <= 0:
            raise ValueError("k must be positive")
        if group.sequence_length < group.k:
            raise ValueError(f"sequence length {group.sequence_length} is smaller than k={group.k}")
        if group.num_sequences < 2:
            raise ValueError("num_sequences must be at least 2")


def warm_up_qsharp(eval_qubits: int) -> None:
    sequences = ["ACGTT", "ACGTA", "TTTTA"]
    lib = build_library(sequences, 2, quiet=True)
    virtue_main.measure_valid_pair_candidate(lib=lib, eval_qubits=eval_qubits, similarity_threshold=0.0, grover_iters=1)


def run_experiment(args: argparse.Namespace) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    if args.use_cartesian or args.params_file is None:
        groups = parameter_grid(args.ks, args.lengths, args.num_sequences)
    else:
        groups = parse_param_file(args.params_file)
        validate_groups(groups)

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
            avg_support, max_support = support_stats(lib)
            r_tot = schedule_size(lib)

            max_calls = args.max_calls if args.max_calls is not None else max(20, 4 * args.max_grover_iters + 20)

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
                "M": lib.observed_kmer_count,
                "state_dimension": lib.state_dimension,
                "data_bits": lib.data_bits,
                "seq_bits": lib.seq_bits,
                "avg_support": avg_support,
                "max_support": max_support,
                "R_tot": r_tot,
                "preprocess_seconds": preprocess_seconds,
                "search_seconds": result["search_seconds"],
                "qsharp_seconds": result["qsharp_seconds"],
                "total_trial_seconds": total_trial_seconds,
                "sequences_json": json.dumps(sequences),
            }
            raw_rows.append(row)

            for attempt_index, attempt in enumerate(attempts):
                attempt_rows.append({
                    "param_label": group.label,
                    "k": group.k,
                    "sequence_length": group.sequence_length,
                    "num_sequences": group.num_sequences,
                    "trial": trial,
                    "seed": trial_seed,
                    "attempt_index": attempt_index,
                    **attempt,
                })

            if args.flush_every_trial:
                write_outputs(raw_rows, attempt_rows, summarize(raw_rows), args)

            print(
                f"{group.label} trial={trial} success={result['success']} "
                f"grover={result['grover_iters_to_best']} calls={result['qsharp_calls_to_best']} "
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

        def vals(name: str, rows: Sequence[Dict[str, object]]) -> List[float]:
            return [float(row[name]) for row in rows if row.get(name) not in (None, "")]

        k, L, N = key
        trials = len(group_rows)
        successes = len(success_rows)
        summary_rows.append({
            "param_label": f"k={k}, L={L}, N={N}",
            "k": k,
            "sequence_length": L,
            "num_sequences": N,
            "trials": trials,
            "successes": successes,
            "success_rate": successes / trials if trials else 0.0,
            "initial_hits": len(initial_hits),
            "mean_M": mean_or_none(vals("M", group_rows)),
            "mean_avg_support": mean_or_none(vals("avg_support", group_rows)),
            "mean_max_support": mean_or_none(vals("max_support", group_rows)),
            "mean_R_tot": mean_or_none(vals("R_tot", group_rows)),
            "mean_grover_iters_success": mean_or_none(vals("grover_iters_to_best", success_rows)),
            "min_grover_iters_success": min(vals("grover_iters_to_best", success_rows)) if success_rows else None,
            "max_grover_iters_success": max(vals("grover_iters_to_best", success_rows)) if success_rows else None,
            "mean_qsharp_calls_success": mean_or_none(vals("qsharp_calls_to_best", success_rows)),
            "min_qsharp_calls_success": min(vals("qsharp_calls_to_best", success_rows)) if success_rows else None,
            "max_qsharp_calls_success": max(vals("qsharp_calls_to_best", success_rows)) if success_rows else None,
            "mean_search_seconds_success": mean_or_none(vals("search_seconds", success_rows)),
            "mean_qsharp_seconds_success": mean_or_none(vals("qsharp_seconds", success_rows)),
            "mean_total_trial_seconds_all": mean_or_none(vals("total_trial_seconds", group_rows)),
            "mean_preprocess_seconds_all": mean_or_none(vals("preprocess_seconds", group_rows)),
            "mean_optimal_pair_count": mean_or_none(vals("optimal_pair_count", group_rows)),
        })
    return summary_rows


def write_outputs(raw_rows: Sequence[Dict[str, object]], attempt_rows: Sequence[Dict[str, object]], summary_rows: Sequence[Dict[str, object]], args: argparse.Namespace) -> None:
    ensure_dir(args.output_dir)
    write_csv(raw_rows, args.output_dir / "experiment1_raw_trials.csv")
    write_csv(attempt_rows, args.output_dir / "experiment1_attempts.csv")
    write_csv(summary_rows, args.output_dir / "experiment1_summary.csv")
    config = vars(args).copy()
    config["output_dir"] = str(config["output_dir"])
    config["params_file"] = str(config["params_file"]) if config.get("params_file") else None
    (args.output_dir / "experiment1_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run first-optimal-observation Q# correctness experiments.")
    parser.add_argument("--ks", type=parse_int_list, default=[2, 3])
    parser.add_argument("--lengths", type=parse_int_list, default=[5, 8])
    parser.add_argument("--num-sequences", type=parse_int_list, default=[3, 4])
    parser.add_argument("--params-file", type=Path, default=SCRIPT_DIR / "selected_params.txt")
    parser.add_argument("--use-cartesian", action="store_true", help="Use Cartesian product instead of --params-file.")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--eval-qubits", type=int, default=3)
    parser.add_argument("--max-grover-iters", type=int, default=120)
    parser.add_argument("--max-calls", type=int, default=None)
    parser.add_argument("--lambda-growth", type=float, default=1.2)
    parser.add_argument("--initial-mode", choices=("random", "nonoptimal"), default="nonoptimal")
    parser.add_argument("--keep-going-on-measurement-error", action="store_true")
    parser.add_argument("--quiet-library", action="store_true", default=True)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--flush-every-trial", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "outputs" / "qsharp_correctness_selected_out")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw, attempts, summary = run_experiment(args)
    write_outputs(raw, attempts, summary, args)


if __name__ == "__main__":
    main()
