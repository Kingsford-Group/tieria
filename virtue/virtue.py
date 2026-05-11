
#!/usr/bin/env python3
from __future__ import annotations

from importlib.metadata import distribution
import itertools
import json
import math
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple



Pair = Tuple[int, int]
PROJECT_ROOT = Path(__file__).with_name("qsharp")
_QSHARP_READY = False
_qsharp_mod = None


def seq_to_kmer_counts(seq: str, k: int) -> Counter[str]:
    '''
    Count the occurrences of each k-mer in the given sequence.

    Counter() is implemented implicitly by a hash table.
    '''
    if k <= 0:
        raise ValueError("k must be positive.")
    if len(seq) < k:
        raise ValueError(f"Sequence length {len(seq)} is smaller than k={k}.")
    return Counter(seq[i : i + k] for i in range(len(seq) - k + 1))


def collect_observed_kmers(sequences: Sequence[str], k: int) -> List[str]:
    """
    Build a global basis from all distinct k-mers that appear in the input set.

    set() is implemented implicitly by a hash table.
    """
    observed = set()
    for seq in sequences:
        if len(seq) < k:
            raise ValueError(f"Sequence length {len(seq)} is smaller than k={k}.")
        for i in range(len(seq) - k + 1):
            observed.add(seq[i : i + k])
    basis = list(observed)
    if not basis:
        raise ValueError("No observed k-mers found.")
    return basis


def pair_list(num_sequences: int) -> List[Pair]:
    return [(i, j) for i in range(num_sequences) for j in range(i + 1, num_sequences)]


def ceil_log2(n: int) -> int:
    if n <= 1:
        return 1
    return math.ceil(math.log2(n))


def qae_y_band_from_similarity_threshold(
    s_threshold: float,
    eval_qubits: int,
) -> Tuple[int, int]:
    '''
    Convert a desired similarity threshold into the corresponding y_low and y_high parameters for the QAE-based i<j marking oracle.
    '''
    if not (0.0 <= s_threshold <= 1.0):
        raise ValueError("Similarity threshold must lie in [0, 1].")

    a_threshold = (1.0 + s_threshold * s_threshold) / 2.0
    theta_threshold = math.asin(math.sqrt(a_threshold))
    grid = 2 ** eval_qubits

    y_low = int(math.ceil(grid * theta_threshold / math.pi))
    y_low = min(max(y_low, 0), grid - 1)
    y_high = grid - y_low
    y_high = min(max(y_high, y_low), grid - 1)
    return y_low, y_high


def build_prefix_probability_masses(
    probabilities: Dict[int, float],
    data_bits: int,
) -> tuple[dict[tuple[int, int], float], list[set[int]]]:
    """
    Compute prefix probability masses and active prefixes for the binary
    state-preparation tree.

    A key in ``masses`` is ``(depth, prefix)``, where ``depth`` is the number of
    most-significant bits in the prefix. For every nonzero basis index, we add
    its probability mass to all of its ancestors in the binary tree.

    ``active_by_depth[depth]`` stores exactly the prefixes that appear at that
    depth. Keeping this list avoids repeatedly scanning the whole ``masses``
    dictionary inside ``build_sparse_preparation_schedule``. If the sparse
    support size is s and the padded basis dimension is M, this preprocessing
    costs O(s log M).
    """
    masses: dict[tuple[int, int], float] = {}
    active_by_depth: list[set[int]] = [set() for _ in range(data_bits + 1)]

    for idx, prob in probabilities.items():
        for depth in range(data_bits + 1):
            if depth == 0:
                prefix = 0
            else:
                prefix = idx >> (data_bits - depth)
            key = (depth, prefix)
            masses[key] = masses.get(key, 0.0) + prob
            active_by_depth[depth].add(prefix)

    return masses, active_by_depth


def build_sparse_preparation_schedule(
    probabilities: Dict[int, float],
    data_bits: int,
    *,
    angle_tol: float = 1e-12,
) -> tuple[list[int], list[int], list[int], list[float]]:
    """
    Build the controlled-rotation schedule used by Q# to prepare a sparse
    empirical k-mer state from nonzero probabilities only.

    The target state is sum_x sqrt(P[x]) |x>, where x is the global observed
    k-mer index. Prefixes are expressed from most-significant bit to match the
    Q# sparse preparation routine; Q# maps them onto its little-endian register.

    This implementation uses cached prefix probability masses and active-prefix
    sets grouped by depth. If a sequence has sparse support size s and padded
    basis dimension M, schedule construction costs O(s log M) instead of the
    more direct O(s^2 log M) repeated-scan construction, and avoids an extra
    factor from repeatedly scanning the mass dictionary at each tree depth.
    """
    if data_bits <= 0:
        raise ValueError("data_bits must be positive.")

    probabilities = {idx: float(prob) for idx, prob in probabilities.items() if prob > 0.0}
    if not probabilities:
        raise ValueError("Cannot prepare an empty sparse state.")

    total = sum(probabilities.values())
    if total <= 0.0:
        raise ValueError("Sparse probabilities must have positive total mass.")
    probabilities = {idx: prob / total for idx, prob in probabilities.items()}

    max_index = max(probabilities)
    if max_index >= (1 << data_bits):
        raise ValueError("data_bits is too small for the largest sparse index.")

    masses, active_by_depth = build_prefix_probability_masses(
        probabilities,
        data_bits,
    )

    prefix_lens: list[int] = []
    prefixes: list[int] = []
    target_bits_from_msb: list[int] = [] # msb: most significant bit
    angles: list[float] = []

    for depth in range(data_bits):
        # active_prefixes = sorted(active_by_depth[depth])
        active_prefixes = active_by_depth[depth]
        for prefix in active_prefixes:
            mass0 = masses.get((depth + 1, prefix << 1), 0.0)
            mass1 = masses.get((depth + 1, (prefix << 1) | 1), 0.0)
            total_mass = mass0 + mass1
            if total_mass <= 0.0:
                continue

            ratio1 = max(0.0, min(1.0, mass1 / total_mass))
            theta = 2.0 * math.asin(math.sqrt(ratio1))

            if abs(theta) > angle_tol:
                prefix_lens.append(depth)
                prefixes.append(prefix)
                target_bits_from_msb.append(depth)
                angles.append(theta)
                # So these 4 lists have the same length, they together represent the schedule of controlled rotations: 
                # at each step, we apply a rotation of angle `theta` to the target bit at position `depth` from the MSB, controlled on the prefix of length `depth` being equal to `prefix`.

    return prefix_lens, prefixes, target_bits_from_msb, angles


@dataclass
class ClassicalStateLibrary:
    """
    Classical-side library of preprocessed sparse k-mer distributions.

    The library stores the global observed k-mer basis, sparse probability
    dictionaries, sparse amplitude dictionaries, and exact sparse-overlap
    routines used for validation and threshold updates.  It deliberately avoids
    storing one dense length-M distribution or amplitude vector per sequence;
    this keeps the preprocessing/storage cost aligned with the sparse state
    preparation schedules used by the Q# circuit.
    """

    sequences: Sequence[str]
    k: int

    def __post_init__(self) -> None:
        if len(self.sequences) < 2:
            raise ValueError("Need at least 2 sequences.")

        self.basis_kmers = collect_observed_kmers(self.sequences, self.k)
        self.kmer_to_index = {kmer: idx for idx, kmer in enumerate(self.basis_kmers)}
        self.observed_kmer_count = len(self.basis_kmers)

        # Q# data registers use a power-of-two padded dimension.
        self.data_bits = ceil_log2(self.observed_kmer_count)
        self.state_dimension = 1 << self.data_bits

        # Sparse probability and amplitude dictionaries.  The keys are indices
        # in the global observed k-mer basis; probabilities for absent k-mers are
        # implicitly zero.
        self.distributions: List[Dict[int, float]] = []
        self.states: List[Dict[int, float]] = []
        for seq in self.sequences:
            counts = seq_to_kmer_counts(seq, self.k)
            total = sum(counts.values())
            if total <= 0:
                raise ValueError("Empty k-mer count table.")

            prob_dict: Dict[int, float] = {}
            amp_dict: Dict[int, float] = {}
            for kmer, count in counts.items():
                idx = self.kmer_to_index[kmer]
                prob = count / total
                prob_dict[idx] = prob
                amp_dict[idx] = math.sqrt(prob)

            self.distributions.append(prob_dict)
            self.states.append(amp_dict)

        # the number of qubits / binary bits needed to represent a sequence index todo when used
        self.seq_bits = ceil_log2(self.num_sequences())
        self._pairs: List[Pair] = pair_list(self.num_sequences())
        self._pair_position = {pair: idx for idx, pair in enumerate(self._pairs)}

    def num_sequences(self) -> int:
        return len(self.sequences)

    def pairs(self) -> List[Pair]:
        return list(self._pairs)

    def num_pairs(self) -> int:
        return len(self._pairs)

    def pair_position(self, pair: Pair) -> int:
        return self._pair_position[pair]

    def pair_overlap_exact(self, pair: Pair) -> float:
        i, j = pair
        left = self.states[i]
        right = self.states[j]
        # Iterate over the smaller sparse support.
        if len(left) > len(right):
            left, right = right, left
        return float(sum(amp * right.get(idx, 0.0) for idx, amp in left.items()))

    # todo why need this
    def combined_state_index(self, pair: Pair) -> int:
        i, j = pair
        return i + (j << self.seq_bits)

    # todo also this
    def decode_combined_state_index(self, state_index: int) -> Pair:
        mask = (1 << self.seq_bits) - 1
        i = state_index & mask
        j = state_index >> self.seq_bits
        return i, j

    # todo when used?
    def valid_pair_from_state_index(self, state_index: int) -> Optional[Pair]:
        i, j = self.decode_combined_state_index(state_index)
        if 0 <= i < self.num_sequences() and 0 <= j < self.num_sequences() and i < j:
            return i, j
        return None


def sparse_schedule_inputs(
    lib: ClassicalStateLibrary,
) -> tuple[list[list[int]], list[list[int]], list[list[int]], list[list[float]]]:
    prefix_lens_all: list[list[int]] = []
    prefixes_all: list[list[int]] = []
    target_bits_all: list[list[int]] = []
    angles_all: list[list[float]] = []

    for distribution in lib.distributions:
        # distribution is already sparse: {basis_index: probability}.
        prefix_lens, prefixes, target_bits, angles = build_sparse_preparation_schedule(
            distribution,
            lib.data_bits,
        )
        prefix_lens_all.append(prefix_lens)
        prefixes_all.append(prefixes)
        target_bits_all.append(target_bits)
        angles_all.append(angles)

    return prefix_lens_all, prefixes_all, target_bits_all, angles_all


def ensure_qsharp_initialized() -> None:
    '''
    Import and initialize the qsharp Python package; initialize the Q# runtime with our project settings.
    '''
    global _QSHARP_READY, _qsharp_mod
    if _QSHARP_READY:
        return
    try:
        import qsharp  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "The qsharp Python package is not installed in this environment. "
            "Install/configure your Q# runtime before running the quantum parts."
        ) from exc
    qsharp.init(project_root=str(PROJECT_ROOT), trace_circuit=True)
    _qsharp_mod = qsharp
    _QSHARP_READY = True


def qsharp_inputs(
    lib: ClassicalStateLibrary,
) -> tuple[list[list[int]], list[list[int]], list[list[int]], list[list[float]], int]:
    '''
    Prepare the sparse per-sequence rotation schedules passed into the Q#
    search circuit.  The pair-index register width is inferred inside Q# from
    Length(anglesAll), so we no longer construct or pass a dense index-amplitude
    vector.
    '''
    prefix_lens_all, prefixes_all, target_bits_all, angles_all = sparse_schedule_inputs(lib)
    return (
        prefix_lens_all,
        prefixes_all,
        target_bits_all,
        angles_all,
        lib.data_bits,
    )


def measure_pair_after_search(
    lib: ClassicalStateLibrary,
    eval_qubits: int,
    similarity_threshold: float,
    grover_iters: int,
    shots: int = 1,
) -> List[int]:
    '''
    The only entry point from Python into the Q# search circuit, 
    which prepares the input states, runs the search with the given parameters, and returns the raw measurement results as a list of integers corresponding to measured basis state indices.
    '''
    ensure_qsharp_initialized()
    from qsharp.code.Nadleeh import MeasureIndexedIJAfterSearch  # type: ignore

    qsharp = _qsharp_mod
    (
        prefix_lens_all,
        prefixes_all,
        target_bits_all,
        angles_all,
        data_bits,
    ) = qsharp_inputs(lib)
    y_low, y_high = qae_y_band_from_similarity_threshold(similarity_threshold, eval_qubits)

    results = qsharp.run(
        MeasureIndexedIJAfterSearch,
        shots,
        prefix_lens_all,
        prefixes_all,
        target_bits_all,
        angles_all,
        data_bits,
        eval_qubits,
        y_low,
        y_high,
        grover_iters,
    )
    if isinstance(results, list):
        return [int(x) for x in results]
    return [int(results)]


def exact_best_pair(lib: ClassicalStateLibrary) -> tuple[Pair, float]:
    pairs = lib.pairs()
    best_pair: Optional[Pair] = None
    best_score = -1.0
    for pair in pairs:
        s = lib.pair_overlap_exact(pair)
        if s > best_score:
            best_score = s
            best_pair = pair
    if best_pair is None:
        raise RuntimeError("No valid i<j pair exists.")
    return best_pair, best_score


def similarity_threshold_for_strict_improvement(current_best: float) -> float:
    '''
    Increment the current best similarity by the smallest possible amount to get a new threshold that only strictly better pairs can exceed.
    '''
    if current_best >= 1.0:
        return 1.0
    return math.nextafter(current_best, 1.0)


def ordered_search_space_size(lib: ClassicalStateLibrary) -> int:
    '''
    todo
    '''
    return lib.num_sequences() * lib.num_sequences()


# todo set coefficient
def durr_hoyer_time_budget(search_space_size: int) -> int:
    lg = math.log2(max(2, search_space_size))
    return max(1, math.ceil(22.5 * math.sqrt(search_space_size) + 1.4 * (lg ** 2)))


# = N
def bbht_grover_cap(search_space_size: int) -> int:
    return max(1, math.ceil(math.sqrt(max(1, search_space_size))))


def measure_valid_pair_candidate(
    lib: ClassicalStateLibrary,
    eval_qubits: int,
    similarity_threshold: float,
    grover_iters: int,
) -> tuple[Optional[Pair], Optional[int]]:
    '''
    Run the Q# search circuit with the given parameters, and validate the result to return a valid pair and its raw state index, or None if the measurement result is invalid or does not correspond to a valid pair.
    '''
    raw_state_index = measure_pair_after_search(
        lib=lib,
        eval_qubits=eval_qubits,
        similarity_threshold=similarity_threshold,
        grover_iters=grover_iters,
        shots=1,
    )[0]
    candidate_pair = lib.valid_pair_from_state_index(raw_state_index) # why need this, "I thought" all invalid one should have no possibility no? todo
    return candidate_pair, raw_state_index


def bbht_find_better_pair_above_threshold(
    lib: ClassicalStateLibrary,
    current_best_pair: Pair,
    eval_qubits: int,
    rng: random.Random,
    *,
    remaining_budget: int,
    lambda_growth: float = 6.0 / 5.0,
) -> Dict[str, object]:
    '''
    Run inner grover iterations until we find a better pair above the given similarity threshold, or until we exhaust the remaining budget.
    '''
    if remaining_budget <= 0:
        return {
            "found_improving": False,
            "candidate_pair": None,
            "candidate_score": None,
            "threshold": similarity_threshold_for_strict_improvement(
                lib.pair_overlap_exact(current_best_pair)
            ),
            "budget_used": 0,
            "calls": 0,
            "attempt_log": [],
        }

    search_space_size = ordered_search_space_size(lib) # sequence_count^2 todo
    current_best_score = lib.pair_overlap_exact(current_best_pair)
    threshold = similarity_threshold_for_strict_improvement(current_best_score) # fun design

    m = 1.0
    grover_cap = float(bbht_grover_cap(search_space_size))
    budget_used = 0
    calls = 0
    attempt_log: List[Dict[str, object]] = []

    while budget_used < remaining_budget:
        upper = max(0, min(int(math.ceil(m)) - 1, int(math.ceil(grover_cap)) - 1))
        if upper <= 0:
            grover_iters = 1
        else:
            grover_iters = rng.randint(1, upper)
        cost = grover_iters + 1
        if budget_used + cost > remaining_budget:
            break

        candidate_pair: Optional[Pair] = None
        raw_state_index: Optional[int] = None
        measurement_failed = False

        try:
            candidate_pair, raw_state_index = measure_valid_pair_candidate(
                lib=lib,
                eval_qubits=eval_qubits,
                similarity_threshold=threshold,
                grover_iters=grover_iters,
            )
        except Exception:
            measurement_failed = True

        budget_used += cost
        calls += 1

        candidate_score: Optional[float] = None
        improved = False
        candidate_pair_position: Optional[int] = None
        if candidate_pair is not None:
            candidate_score = lib.pair_overlap_exact(candidate_pair)
            candidate_pair_position = lib.pair_position(candidate_pair)
            improved = candidate_score > current_best_score

        attempt_log.append(
            {
                "call": calls - 1,
                "grover_iters": grover_iters,
                "cost": cost,
                "threshold": threshold,
                "raw_state_index": raw_state_index,
                "candidate_pair": candidate_pair,
                "candidate_pair_position": candidate_pair_position,
                "candidate_score": candidate_score,
                "measurement_failed": measurement_failed,
                "improved": improved,
            }
        )

        if improved:
            return {
                "found_improving": True,
                "candidate_pair": candidate_pair,
                "candidate_score": candidate_score,
                "threshold": threshold,
                "budget_used": budget_used,
                "calls": calls,
                "attempt_log": attempt_log,
            }

        m = min(grover_cap, lambda_growth * m)

    return {
        "found_improving": False,
        "candidate_pair": None,
        "candidate_score": None,
        "threshold": threshold,
        "budget_used": budget_used,
        "calls": calls,
        "attempt_log": attempt_log,
    }


def durr_hoyer_bbht_max_search(
    lib: ClassicalStateLibrary,
    eval_qubits: int,
    *,
    seed: Optional[int] = 0,
    initial_best_pair: Optional[Pair] = None,
    total_budget: Optional[int] = None,
    lambda_growth: float = 6.0 / 5.0,
) -> Dict[str, object]:
    '''
    The outer rounds of the Durr-Hoyer + BBHT maximum search procedure, which repeatedly calls the BBHT search to try to find better pairs until the budget is exhausted.

    (In another sense) Every round has a new similarity threshold and the goal of this round is to find a pair that strictly exceeds the current best similarity score.
    '''
    pairs = lib.pairs()
    num_pairs = len(pairs)
    rng = random.Random(seed)

    if initial_best_pair is None:
        current_best_pair = pairs[rng.randrange(num_pairs)]
    else:
        if initial_best_pair not in pairs:
            raise ValueError("initial_best_pair is not a valid i<j pair.")
        current_best_pair = initial_best_pair

    search_space_size = ordered_search_space_size(lib) # todo sequence_count^2

    if total_budget is None:
        total_budget = min(
        durr_hoyer_time_budget(search_space_size),
        search_space_size
        )
        # total_budget = durr_hoyer_time_budget(search_space_size)

    history: List[Dict[str, object]] = []
    budget_used = 0

    while budget_used < total_budget:
        remaining = total_budget - budget_used
        current_best_score = lib.pair_overlap_exact(current_best_pair)

        outcome = bbht_find_better_pair_above_threshold(
            lib=lib,
            current_best_pair=current_best_pair,
            eval_qubits=eval_qubits,
            rng=rng,
            remaining_budget=remaining,
            lambda_growth=lambda_growth,
        )

        budget_used += int(outcome["budget_used"])

        history.append(
            {
                "budget_used_after_round": budget_used,
                "best_pair_before": current_best_pair,
                "best_pair_position_before": lib.pair_position(current_best_pair),
                "best_score_before": current_best_score,
                "outcome": outcome,
            }
        )

        if outcome["found_improving"]:
            current_best_pair = outcome["candidate_pair"]  # type: ignore[assignment]
        else:
            break

    final_score = lib.pair_overlap_exact(current_best_pair)
    exact_pair, exact_score = exact_best_pair(lib)

    return {
        "best_pair": current_best_pair,
        "best_pair_position": lib.pair_position(current_best_pair),
        "best_score": final_score,
        "history": history,
        "budget_used": budget_used,
        "total_budget": total_budget,
        "exact_best_pair": exact_pair,
        "exact_best_pair_position": lib.pair_position(exact_pair),
        "exact_best_score": exact_score,
        "matches_exact": current_best_pair == exact_pair and math.isclose(final_score, exact_score),
        "seed": seed,
        "eval_qubits": eval_qubits,
        "num_pairs": num_pairs,
        "ordered_search_space_size": search_space_size,
    }


# (UnBBHTly) Repeat the Durr-Hoyer + BBHT maximum search multiple times with different seeds, and return the best result.
# def repeat_durr_hoyer_bbht_max_search(
#     lib: ClassicalStateLibrary,
#     eval_qubits: int,
#     *,
#     repetitions: int = 3,
#     seed: int = 0,
#     total_budget: Optional[int] = None,
#     lambda_growth: float = 6.0 / 5.0,
# ) -> Dict[str, object]:
#     if repetitions <= 0:
#         raise ValueError("repetitions must be positive.")

#     runs = []
#     best_run = None
#     best_score = -1.0

#     for rep in range(repetitions):
#         run = durr_hoyer_bbht_max_search(
#             lib=lib,
#             eval_qubits=eval_qubits,
#             seed=seed + rep,
#             total_budget=total_budget,
#             lambda_growth=lambda_growth,
#         )
#         runs.append(run)
#         if run["best_score"] > best_score:
#             best_score = float(run["best_score"])
#             best_run = run

#     if best_run is None:
#         raise RuntimeError("No run was produced.")

#     return {
#         "best_run": best_run,
#         "runs": runs,
#         "repetitions": repetitions,
#     }


def demo_durr_hoyer_bbht_max_search() -> None:
    '''
    Demo of the Durr-Hoyer + BBHT ordered-rectangle maximum search with i<j oracle on a small example dataset.
    '''
    demo_start_time = time.perf_counter()
    # sequences = [
    #     "ACGTTGCAACGT",
    #     "ACGTTGCAACGA",
    #     "TTTTGGGGCCCC",
    #     "ACGTCGCAACGA",
    #     "GGGGAAAATTTT",
    # ]
    # k = 3
    sequences = [
        "ACGTT",
        "ACGTT",
        "TTTTG",
        "ACGTC",
        "GGGGA",
    ]
    k = 2
    print("Input sequences:")
    for seq in sequences:
        print(f"{seq}")
    print()
    
    lib = ClassicalStateLibrary(sequences=sequences, k=k)
    print("Observed-k-mer basis:")
    print(f"  observed_kmer_count = {lib.observed_kmer_count}")
    print(f"  state_dimension_after_padding = {lib.state_dimension}")
    print("Exact pair overlaps:")
    for pos, pair in enumerate(lib.pairs()):
        print(
            f"  idx={pos} pair={pair} state_index={lib.combined_state_index(pair)} "
            f"overlap={lib.pair_overlap_exact(pair):.6f}"
        )

    result = durr_hoyer_bbht_max_search(
        lib=lib,
        eval_qubits=3,
        seed=2173412051,
    )
    elapsed_seconds = time.perf_counter() - demo_start_time

    print("\nDurr-Hoyer + BBHT ordered-rectangle maximum search with i<j oracle result:")
    print(f"  best_pair_position = {result['best_pair_position']}")
    print(f"  best_pair          = {result['best_pair']}")
    print(f"  best_score         = {result['best_score']:.6f}")
    print(f"  budget_used        = {result['budget_used']}")
    print(f"  total_budget       = {result['total_budget']}")
    print(f"  ordered_space_size = {result['ordered_search_space_size']}")
    print(f"  exact_best_pair    = {result['exact_best_pair']}")
    print(f"  exact_best_pos     = {result['exact_best_pair_position']}")
    print(f"  exact_best_score   = {result['exact_best_score']:.6f}")
    print(f"  matches_exact      = {result['matches_exact']}")

    print("\nRound trace:")
    for round_index, record in enumerate(result["history"]):
        before_pair = record["best_pair_before"]
        before_pos = record["best_pair_position_before"]
        before_score = record["best_score_before"]
        outcome = record["outcome"]
        print(
            f"  round={round_index} start_idx={before_pos} start_pair={before_pair} "
            f"start_score={before_score:.6f} budget_after={record['budget_used_after_round']}"
        )
        for step in outcome["attempt_log"]:
            print(
                f"    call={step['call']} grover_iters={step['grover_iters']} "
                f"cost={step['cost']} threshold={step['threshold']:.6f} "
                f"candidate_idx={step['candidate_pair_position']} "
                f"candidate={step['candidate_pair']} score={step['candidate_score']} "
                f"raw_state_index={step['raw_state_index']} improved={step['improved']}"
            )
    print(f"\nDemo runtime: {elapsed_seconds:.6f} seconds")


if __name__ == "__main__":
    print("\n=== Durr-Hoyer + BBHT ordered-rectangle maximum search with i<j oracle demo ===")
    demo_durr_hoyer_bbht_max_search()
