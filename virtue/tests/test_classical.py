from __future__ import annotations

import importlib.util
import io
import math
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np


VIRTUE_PATH = Path(__file__).resolve().parents[1] / "virtue.py"
SPEC = importlib.util.spec_from_file_location("virtue_main", VIRTUE_PATH)
assert SPEC is not None and SPEC.loader is not None
virtue = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = virtue
SPEC.loader.exec_module(virtue)


def make_library(sequences: list[str], k: int):
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        return virtue.ClassicalStateLibrary(sequences, k)


class KmerUtilityTests(unittest.TestCase):
    def test_seq_to_kmer_counts(self) -> None:
        counts = virtue.seq_to_kmer_counts("ACGAC", 2)
        self.assertEqual(counts["AC"], 2)
        self.assertEqual(counts["CG"], 1)
        self.assertEqual(counts["GA"], 1)

    def test_seq_to_kmer_counts_rejects_invalid_k(self) -> None:
        with self.assertRaises(ValueError):
            virtue.seq_to_kmer_counts("ACGT", 0)

    def test_collect_observed_kmers_sorted_union(self) -> None:
        basis = virtue.collect_observed_kmers(["ACGA", "TTAC"], 2)
        self.assertEqual(basis, ["AC", "CG", "GA", "TA", "TT"])


class EncodingUtilityTests(unittest.TestCase):
    def test_ceil_log2_uses_one_bit_minimum(self) -> None:
        self.assertEqual(virtue.ceil_log2(0), 1)
        self.assertEqual(virtue.ceil_log2(1), 1)
        self.assertEqual(virtue.ceil_log2(2), 1)
        self.assertEqual(virtue.ceil_log2(3), 2)

    def test_bit_reverse(self) -> None:
        self.assertEqual(virtue.bit_reverse(0b110, 3), 0b011)
        self.assertEqual(virtue.bit_reverse(0b101, 3), 0b101)

    def test_little_endian_reorder(self) -> None:
        amps = np.array([0.0, 1.0, 2.0, 3.0])
        reordered = virtue.little_endian_amplitudes_for_prepare_pure_state(amps)
        np.testing.assert_allclose(reordered, np.array([0.0, 2.0, 1.0, 3.0]))

    def test_qae_threshold_band_is_valid(self) -> None:
        y_low, y_high = virtue.qae_y_band_from_similarity_threshold(0.75, 4)
        self.assertGreaterEqual(y_low, 0)
        self.assertGreaterEqual(y_high, y_low)
        self.assertLess(y_high, 2**4)


class ClassicalStateLibraryTests(unittest.TestCase):
    def test_state_vectors_are_normalized_and_overlaps_match_bc(self) -> None:
        lib = make_library(["ACGT", "ACGA", "TTTT"], 2)

        for state in lib.states:
            self.assertTrue(math.isclose(float(np.dot(state, state)), 1.0))

        pair = (0, 1)
        expected = math.sqrt(1 / 3 * 1 / 3) + math.sqrt(1 / 3 * 1 / 3)
        self.assertTrue(math.isclose(lib.pair_overlap_exact(pair), expected))

    def test_pair_index_round_trip_and_validation(self) -> None:
        lib = make_library(["AAAA", "AAAT", "TTTT"], 2)
        pair = (0, 2)
        state_index = lib.combined_state_index(pair)
        self.assertEqual(lib.decode_combined_state_index(state_index), pair)
        self.assertEqual(lib.valid_pair_from_state_index(state_index), pair)
        self.assertIsNone(lib.valid_pair_from_state_index(lib.combined_state_index((2, 0))))

    def test_uniform_prefix_index_amplitudes(self) -> None:
        lib = make_library(["AAAA", "CCCC", "GGGG"], 2)
        amps = virtue.uniform_prefix_index_amplitudes(lib)
        np.testing.assert_allclose(
            amps,
            np.array([1 / math.sqrt(3), 1 / math.sqrt(3), 1 / math.sqrt(3), 0.0]),
        )
        self.assertTrue(math.isclose(float(np.dot(amps, amps)), 1.0))


if __name__ == "__main__":
    unittest.main()
