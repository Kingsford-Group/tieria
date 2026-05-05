from __future__ import annotations

import csv
import importlib.util
import sys
import unittest
from pathlib import Path


VIRTUE_DIR = Path(__file__).resolve().parents[1]
if str(VIRTUE_DIR) not in sys.path:
    sys.path.insert(0, str(VIRTUE_DIR))

BENCHMARK_PATH = VIRTUE_DIR / "classical_benchmark.py"
SPEC = importlib.util.spec_from_file_location("classical_benchmark", BENCHMARK_PATH)
assert SPEC is not None and SPEC.loader is not None
benchmark = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = benchmark
SPEC.loader.exec_module(benchmark)


class ClassicalBenchmarkTests(unittest.TestCase):
    def test_summarize_classical(self) -> None:
        rows = [
            {
                "k": 2,
                "sequence_length": 8,
                "num_sequences": 3,
                "classical_search_seconds": 0.001,
                "preprocess_seconds": 0.01,
                "total_trial_seconds": 0.011,
                "pair_comparisons": 3,
                "observed_kmer_count": 8,
                "state_dimension": 8,
            },
            {
                "k": 2,
                "sequence_length": 8,
                "num_sequences": 3,
                "classical_search_seconds": 0.003,
                "preprocess_seconds": 0.02,
                "total_trial_seconds": 0.023,
                "pair_comparisons": 3,
                "observed_kmer_count": 10,
                "state_dimension": 16,
            },
        ]

        summary = benchmark.summarize_classical(rows)
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["trials"], 2)
        self.assertEqual(summary[0]["mean_pair_comparisons"], 3.0)
        self.assertAlmostEqual(summary[0]["mean_classical_search_seconds"], 0.002)
        self.assertEqual(summary[0]["mean_observed_kmer_count"], 9.0)

    def test_compare_with_quantum(self) -> None:
        classical_summary = [
            {
                "param_label": "k=2, L=8, N=3",
                "k": 2,
                "sequence_length": 8,
                "num_sequences": 3,
                "trials": 3,
                "mean_classical_search_seconds": 0.01,
                "mean_total_trial_seconds": 0.02,
                "mean_pair_comparisons": 3,
                "mean_observed_kmer_count": 8,
                "mean_state_dimension": 8,
            }
        ]

        path = VIRTUE_DIR / "quantum_summary_test.csv"
        try:
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "param_label",
                        "k",
                        "sequence_length",
                        "num_sequences",
                        "trials",
                        "success_rate",
                        "mean_search_seconds_success",
                        "mean_total_trial_seconds_all",
                        "mean_grover_iters_success",
                        "mean_qsharp_calls_success",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "param_label": "k=2, L=8, N=3",
                        "k": 2,
                        "sequence_length": 8,
                        "num_sequences": 3,
                        "trials": 3,
                        "success_rate": 1.0,
                        "mean_search_seconds_success": 10.0,
                        "mean_total_trial_seconds_all": 11.0,
                        "mean_grover_iters_success": 2.0,
                        "mean_qsharp_calls_success": 4.0,
                    }
                )

            comparison = benchmark.compare_with_quantum(classical_summary, path)
        finally:
            if path.exists():
                path.unlink()

        self.assertEqual(len(comparison), 1)
        self.assertEqual(comparison[0]["quantum_vs_classical_search_ratio"], 1000.0)
        self.assertEqual(comparison[0]["quantum_vs_classical_total_ratio"], 550.0)


if __name__ == "__main__":
    unittest.main()
