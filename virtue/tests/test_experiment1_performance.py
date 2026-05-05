from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


VIRTUE_DIR = Path(__file__).resolve().parents[1]
if str(VIRTUE_DIR) not in sys.path:
    sys.path.insert(0, str(VIRTUE_DIR))

EXPERIMENT_PATH = VIRTUE_DIR / "experiment1_performance.py"
SPEC = importlib.util.spec_from_file_location("experiment1_performance", EXPERIMENT_PATH)
assert SPEC is not None and SPEC.loader is not None
experiment = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = experiment
SPEC.loader.exec_module(experiment)


class ExperimentUtilityTests(unittest.TestCase):
    def test_parse_int_list(self) -> None:
        self.assertEqual(experiment.parse_int_list("2, 3,5"), [2, 3, 5])

    def test_random_dna_uses_acgt_alphabet(self) -> None:
        rng = experiment.random.Random(17)
        seq = experiment.random_dna(32, rng)
        self.assertEqual(len(seq), 32)
        self.assertLessEqual(set(seq), set(experiment.DNA_ALPHABET))

    def test_parameter_grid_rejects_length_smaller_than_k(self) -> None:
        with self.assertRaises(ValueError):
            experiment.parameter_grid([4], [3], [3])

    def test_summarize_success_metrics(self) -> None:
        rows = [
            {
                "param_label": "k=2, L=5, N=3",
                "k": 2,
                "sequence_length": 5,
                "num_sequences": 3,
                "success": True,
                "hit_initial": False,
                "grover_iters_to_best": 4,
                "oracle_budget_to_best": 8,
                "qsharp_calls_to_best": 4,
                "search_seconds": 1.5,
                "qsharp_seconds": 1.4,
                "total_trial_seconds": 1.7,
                "preprocess_seconds": 0.1,
                "ordered_search_space_size": 9,
                "exact_best_score": 0.5,
                "optimal_pair_count": 1,
            },
            {
                "param_label": "k=2, L=5, N=3",
                "k": 2,
                "sequence_length": 5,
                "num_sequences": 3,
                "success": False,
                "hit_initial": False,
                "grover_iters_to_best": 8,
                "oracle_budget_to_best": 12,
                "qsharp_calls_to_best": 5,
                "search_seconds": 2.0,
                "qsharp_seconds": 1.9,
                "total_trial_seconds": 2.2,
                "preprocess_seconds": 0.2,
                "ordered_search_space_size": 9,
                "exact_best_score": 0.25,
                "optimal_pair_count": 2,
            },
        ]

        summary = experiment.summarize(rows)
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["trials"], 2)
        self.assertEqual(summary[0]["successes"], 1)
        self.assertEqual(summary[0]["success_rate"], 0.5)
        self.assertEqual(summary[0]["mean_grover_iters_success"], 4.0)
        self.assertEqual(summary[0]["mean_oracle_budget_success"], 8.0)


if __name__ == "__main__":
    unittest.main()
