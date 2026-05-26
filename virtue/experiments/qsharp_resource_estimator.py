#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
VIRTUE_DIR = SCRIPT_DIR.parent
if str(VIRTUE_DIR) not in sys.path:
    sys.path.insert(0, str(VIRTUE_DIR))

from virtue import ClassicalStateLibrary, exact_best_pair, qae_y_band_from_similarity_threshold, qsharp_inputs

RESOURCE_PROJECT_ROOT = VIRTUE_DIR / "qsharp_resource"
DNA_ALPHABET = "ACGT"


def random_dna(length: int, rng: random.Random) -> str:
    return "".join(rng.choice(DNA_ALPHABET) for _ in range(length))


def parse_int_list(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def load_param_file(path: Path) -> list[tuple[int, int, int]]:
    rows: list[tuple[int, int, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", " ").split()
        if len(parts) != 3:
            raise ValueError(f"Expected k L N in {path}: {line!r}")
        rows.append(tuple(map(int, parts)))
    return rows


def cartesian_params(ks: str, lengths: str, num_sequences: str) -> list[tuple[int, int, int]]:
    return [(k, L, N) for k in parse_int_list(ks) for L in parse_int_list(lengths) for N in parse_int_list(num_sequences)]


def support_stats(lib: ClassicalStateLibrary) -> tuple[float, int]:
    supports = [len(d) for d in lib.distributions]
    return float(sum(supports) / len(supports)), int(max(supports))


def schedule_size(prefix_lens_all: list[list[int]]) -> int:
    return sum(len(x) for x in prefix_lens_all)


def qubit_count(num_sequences: int, data_bits: int, eval_qubits: int) -> int:
    seq_bits = max(1, math.ceil(math.log2(max(2, num_sequences))))
    return eval_qubits + 2 * seq_bits + 1 + 2 * data_bits


def safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def flatten_any(value: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}

    def add(k: str, v: Any) -> None:
        key = f"{prefix}{k}" if prefix else k
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[key] = v
        else:
            out[key] = str(v)[:500]

    if value is None:
        return out
    if hasattr(value, "summary_data_frame"):
        try:
            df = value.summary_data_frame()
            records = df.to_dict(orient="records")
            if records:
                for k, v in records[0].items():
                    add(str(k), v)
                return out
        except Exception:
            pass
    if hasattr(value, "to_dict"):
        try:
            d = value.to_dict()
            if isinstance(d, dict):
                for k, v in d.items():
                    add(str(k), v)
                return out
        except Exception:
            pass
    if isinstance(value, dict):
        for k, v in value.items():
            if isinstance(v, dict):
                out.update(flatten_any(v, prefix=f"{prefix}{k}."))
            else:
                add(str(k), v)
        return out
    if hasattr(value, "__dict__"):
        try:
            for k, v in vars(value).items():
                if not k.startswith("_"):
                    add(k, v)
            if out:
                return out
        except Exception:
            pass
    for name in ["num_qubits", "n_qubits", "qubit_count", "logical_qubits", "logical_depth", "depth", "t_count", "t_depth", "rotation_count", "measurement_count"]:
        if hasattr(value, name):
            try:
                add(name, getattr(value, name))
            except Exception:
                pass
    if not out:
        out[prefix + "repr"] = str(value)[:1000]
    return out


def normalize_resource_keys(flat: dict[str, Any], source: str) -> dict[str, Any]:
    lower = {k.lower().replace(" ", "_").replace("-", "_"): v for k, v in flat.items()}

    def find(*names: str) -> Any:
        normalized = [n.lower().replace(" ", "_").replace("-", "_") for n in names]
        for n in normalized:
            if n in lower:
                return lower[n]
        for k, v in lower.items():
            if any(n in k for n in normalized):
                return v
        return None

    return {
        f"{source}_logical_qubits": find("logical_qubits", "num_qubits", "qubits"),
        f"{source}_logical_depth": find("logical_depth", "depth"),
        f"{source}_t_count": find("t_count", "tcount"),
        f"{source}_t_depth": find("t_depth", "tdepth"),
        f"{source}_rotation_count": find("rotation_count", "rotationcount"),
        f"{source}_runtime": find("runtime", "runtime_seconds"),
        f"{source}_physical_qubits": find("physical_qubits"),
    }


def init_qsharp(target_profile: str) -> Any:
    try:
        import qsharp  # type: ignore
    except ModuleNotFoundError as exc:
        raise SystemExit("qsharp Python package is not installed.") from exc
    profile_obj = None
    if target_profile:
        try:
            from qsharp import TargetProfile  # type: ignore
            profile_obj = getattr(TargetProfile, target_profile, None) or getattr(TargetProfile, target_profile.capitalize(), None)
        except Exception:
            profile_obj = None
    kwargs: dict[str, Any] = {"project_root": str(RESOURCE_PROJECT_ROOT), "trace_circuit": False}
    if profile_obj is not None:
        kwargs["target_profile"] = profile_obj
    try:
        qsharp.init(**kwargs)
    except TypeError:
        kwargs.pop("target_profile", None)
        qsharp.init(**kwargs)
    return qsharp


def call_logical_counts(qsharp: Any, op: Any, args: tuple[Any, ...]) -> tuple[dict[str, Any], str]:
    try:
        result = qsharp.logical_counts(op, *args)
        return flatten_any(result), "ok"
    except Exception as exc:
        return {"error": repr(exc)}, "error"


def call_estimate(qsharp: Any, op: Any, args: tuple[Any, ...], params: Optional[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    try:
        result = qsharp.estimate(op, params, *args)
        return flatten_any(result), "ok"
    except Exception as exc1:
        try:
            result = qsharp.estimate(op, *args, params=params)
            return flatten_any(result), "ok"
        except Exception as exc2:
            return {"error_positional_params": repr(exc1), "error_keyword_params": repr(exc2)}, "error"


def estimate_one_instance(qsharp: Any, op: Any, *, k: int, L: int, N: int, eval_qubits: int, grover_iters: int, seed: int, run_estimate: bool, estimator_params: Optional[dict[str, Any]]) -> dict[str, Any]:
    rng = random.Random(seed)
    sequences = [random_dna(L, rng) for _ in range(N)]
    lib = ClassicalStateLibrary(sequences=sequences, k=k)
    best_pair, best_score = exact_best_pair(lib)
    y_low, y_high = qae_y_band_from_similarity_threshold(best_score, eval_qubits)
    prefix_lens_all, prefixes_all, target_bits_all, angles_all, data_bits = qsharp_inputs(lib)
    r_tot = schedule_size(prefix_lens_all)
    avg_supp, max_supp = support_stats(lib)
    qargs = (prefix_lens_all, prefixes_all, target_bits_all, angles_all, data_bits, eval_qubits, y_low, y_high, grover_iters)
    row: dict[str, Any] = {
        "k": k, "L": L, "N": N, "seed": seed, "eval_qubits": eval_qubits, "grover_iters": grover_iters,
        "M": lib.observed_kmer_count, "data_bits": data_bits, "seq_bits": lib.seq_bits,
        "estimated_logical_qubits_formula": qubit_count(N, data_bits, eval_qubits),
        "avg_support": avg_supp, "max_support": max_supp, "R_tot": r_tot,
        "best_pair": str(best_pair), "best_score_bc": best_score, "y_low": y_low, "y_high": y_high,
    }
    start = time.perf_counter()
    logical_flat, logical_status = call_logical_counts(qsharp, op, qargs)
    row["logical_counts_status"] = logical_status
    row["logical_counts_seconds"] = time.perf_counter() - start
    row.update(normalize_resource_keys(logical_flat, "logical_counts"))
    row["logical_counts_json"] = json.dumps(logical_flat, sort_keys=True, default=str)
    if run_estimate:
        start = time.perf_counter()
        est_flat, est_status = call_estimate(qsharp, op, qargs, estimator_params)
        row["estimate_status"] = est_status
        row["estimate_seconds"] = time.perf_counter() - start
        row.update(normalize_resource_keys(est_flat, "estimate"))
        row["estimate_json"] = json.dumps(est_flat, sort_keys=True, default=str)
    else:
        row["estimate_status"] = "skipped"
    return row


def summarize(rows: list[dict[str, Any]], group_cols: Sequence[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[c] for c in group_cols), []).append(row)
    numeric_candidates = [
        "M", "data_bits", "seq_bits", "estimated_logical_qubits_formula", "avg_support", "max_support", "R_tot",
        "logical_counts_logical_qubits", "logical_counts_logical_depth", "logical_counts_t_count", "logical_counts_t_depth", "logical_counts_rotation_count", "logical_counts_seconds",
        "estimate_logical_qubits", "estimate_logical_depth", "estimate_t_count", "estimate_t_depth", "estimate_physical_qubits", "estimate_seconds",
    ]
    out: list[dict[str, Any]] = []
    for key, items in sorted(groups.items()):
        row: dict[str, Any] = {c: v for c, v in zip(group_cols, key)}
        row["trials"] = len(items)
        for col in numeric_candidates:
            vals = [safe_float(x.get(col)) for x in items]
            vals = [v for v in vals if v is not None and math.isfinite(v)]
            if vals:
                row[f"mean_{col}"] = statistics.mean(vals)
                row[f"min_{col}"] = min(vals)
                row[f"max_{col}"] = max(vals)
        row["logical_counts_successes"] = sum(1 for x in items if x.get("logical_counts_status") == "ok")
        row["estimate_successes"] = sum(1 for x in items if x.get("estimate_status") == "ok")
        out.append(row)
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for k in row:
            if k not in seen:
                fieldnames.append(k)
                seen.add(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run qsharp.logical_counts and optionally qsharp.estimate on TIERIA circuits.")
    parser.add_argument("--params-file", type=Path, default=SCRIPT_DIR / "selected_params.txt")
    parser.add_argument("--ks", default=None)
    parser.add_argument("--lengths", default=None)
    parser.add_argument("--num-sequences", default=None)
    parser.add_argument("--use-cartesian", action="store_true")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--eval-qubits", default="3")
    parser.add_argument("--grover-iters", default="0,1,2,4")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "outputs" / "qsharp_estimates_out")
    parser.add_argument("--run-estimate", action="store_true")
    parser.add_argument("--target-profile", default="Base")
    parser.add_argument("--estimator-params-json", default=None)
    args = parser.parse_args()
    if args.use_cartesian or not args.params_file.exists():
        if not (args.ks and args.lengths and args.num_sequences):
            raise SystemExit("Provide --params-file or --ks/--lengths/--num-sequences with --use-cartesian.")
        params = cartesian_params(args.ks, args.lengths, args.num_sequences)
    else:
        params = load_param_file(args.params_file)
    eval_values = parse_int_list(args.eval_qubits)
    grover_values = parse_int_list(args.grover_iters)
    estimator_params = json.loads(args.estimator_params_json) if args.estimator_params_json else None
    qsharp = init_qsharp(args.target_profile)
    from qsharp.code.Nadleeh import EstimateIndexedIJSearchCircuit  # type: ignore
    rows: list[dict[str, Any]] = []
    for k, L, N in params:
        for eval_qubits in eval_values:
            for grover_iters in grover_values:
                for trial in range(args.trials):
                    seed = args.seed + 1000000 * k + 10000 * L + 100 * N + 10 * eval_qubits + trial
                    print(f"Estimating k={k} L={L} N={N} r={eval_qubits} g={grover_iters} trial={trial}", flush=True)
                    row = estimate_one_instance(qsharp, EstimateIndexedIJSearchCircuit, k=k, L=L, N=N, eval_qubits=eval_qubits, grover_iters=grover_iters, seed=seed, run_estimate=args.run_estimate, estimator_params=estimator_params)
                    row["trial"] = trial
                    rows.append(row)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "qsharp_resource_raw.csv", rows)
    write_csv(args.output_dir / "qsharp_resource_summary.csv", summarize(rows, ["k", "L", "N", "eval_qubits", "grover_iters"]))
    (args.output_dir / "qsharp_resource_config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
