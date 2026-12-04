"""Sorting, maximum subarray, Strassen and perfect hashing."""

# Random inputs with fixed seeds.
import random
# Unit-test framework.
import unittest

# Code under test.
# Sorting algorithms.
from flightsched import sorting
# Disruption buckets and both max-subarray algorithms.
from flightsched.analysis import bucket_loads, max_subarray_brute, max_subarray_dc
# Matrix algorithms and random test matrices.
from flightsched.matrix import classical_multiply, random_matrix, strassen_multiply
# FKS perfect hashing and the fixed rule ids.
from flightsched.perfect_hash import RULE_IDS, FKSPerfectHash
# Helpers.
# Test helpers: flight factory and timestamp maker.
from tests.helpers import make_flight, ts


class TestSorting(unittest.TestCase):
    """Counting sort and LSD radix sorts."""

    def test_counting_sort_is_stable(self):
        # Priorities with ids that record the input order.
        data = [make_flight(f"F{i}", "09:00", "09:05", priority=p) for i, p in enumerate([3, 1, 2, 1, 3, 2, 1])]
        # Sort.
        out = sorting.counting_sort_by_priority(data)
        # Within each priority, input order (F1 < F3 < F6, ...) is preserved.
        self.assertEqual([f.flight_id for f in out], ["F1", "F3", "F6", "F2", "F5", "F0", "F4"])

    def test_counting_sort_rejects_out_of_range(self):
        # Priority 4 is invalid.
        with self.assertRaises(ValueError):
            # Sort attempt.
            sorting.counting_sort_by_priority([make_flight("X", "09:00", "09:05", priority=4)])

    def test_radix_sorts_match_lexicographic_order(self):
        # Seeded generator.
        rng = random.Random(9)
        # Alphanumeric alphabet with both cases.
        alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
        # 500 random ids of length 1..9 (lengths differ on purpose).
        ids = list({"".join(rng.choice(alphabet) for _ in range(rng.randint(1, 9))) for _ in range(500)})
        # Wrap in flights.
        flights = [make_flight(i, "09:00", "09:05") for i in ids]
        # Python's string order is the oracle.
        expected = sorted(ids)
        # Integer-key radix sort.
        self.assertEqual([f.flight_id for f in sorting.radix_sort_ids(flights)], expected)
        # Character radix sort.
        self.assertEqual([f.flight_id for f in sorting.radix_sort_strings(flights)], expected)

    def test_integer_key_is_order_preserving_and_injective(self):
        # Width 4 covers ids up to 4 characters.
        key = lambda s: sorting.id_to_int_key(s, 4)
        # Prefix sorts before its extension; digits before letters; upper before lower.
        ordered = ["0", "00", "0A", "9", "A", "AB", "AB0", "ABA", "Z", "a", "zz"]
        # Keys strictly increase along this already-sorted list -> same order, no collisions.
        keys = [key(s) for s in ordered]
        # Strictly increasing.
        self.assertEqual(keys, sorted(set(keys)))

    def test_radix_sort_int_and_stability(self):
        # Seeded generator.
        rng = random.Random(4)
        # Pairs (key, original index) with many duplicate keys.
        pairs = [(rng.randrange(1000), i) for i in range(2000)]
        # Radix sort by key only.
        out = sorting.radix_sort_int(pairs, key=lambda p: p[0])
        # Python's sort is stable, so sorting by key alone keeps index order on ties.
        self.assertEqual(out, sorted(pairs, key=lambda p: p[0]))

    def test_merge_sort_baseline(self):
        # Random integers.
        data = [random.Random(2).randint(-50, 50) for _ in range(300)]
        # Same result as sorted().
        self.assertEqual(sorting.merge_sort(data), sorted(data))
        # Stability: (key, input index) pairs sorted by key only keep index order on ties.
        pairs = [(v % 5, i) for i, v in enumerate(data)]
        # Compare with Python's stable sort.
        self.assertEqual(sorting.merge_sort(pairs, key=lambda p: p[0]), sorted(pairs, key=lambda p: p[0]))


class TestMaxSubarray(unittest.TestCase):
    """Divide and conquer vs O(n^2) reference."""

    def test_random_arrays_match_reference(self):
        # Seeded generator.
        rng = random.Random(1)
        # 400 arrays.
        for _ in range(400):
            # Length 1..40, values -10..10 (negative values exercise the general algorithm).
            arr = [rng.randint(-10, 10) for _ in range(rng.randint(1, 40))]
            # Identical (lo, hi, total) thanks to the shared tie-break.
            self.assertEqual(max_subarray_dc(arr), max_subarray_brute(arr), arr)

    def test_textbook_example(self):
        # CLRS stock-price differences.
        arr = [13, -3, -25, 20, -3, -16, -23, 18, 20, -7, 12, -5, -22, 15, -4, 7]
        # Known answer: indices 7..10, sum 43.
        self.assertEqual(max_subarray_dc(arr), (7, 10, 43))

    def test_all_zero_and_edge_cases(self):
        # 288 zero buckets: convention (0, 0, 0).
        self.assertEqual(max_subarray_dc([0] * 288), (0, 0, 0))
        # Reference agrees.
        self.assertEqual(max_subarray_brute([0] * 288), (0, 0, 0))
        # All negative: best single element.
        self.assertEqual(max_subarray_dc([-3, -1, -2]), (1, 1, -1))
        # Non-negative loads: tightest window, no free zeros glued on.
        self.assertEqual(max_subarray_dc([0, 0, 1, 0, 2, 0, 0]), (2, 4, 3))
        # Empty input is an error.
        with self.assertRaises(ValueError):
            # No subarray exists.
            max_subarray_dc([])

    def test_bucket_loads_use_original_start_and_status(self):
        # Delayed flight originally at 09:02 (bucket 108) now at 11:00.
        f1 = make_flight("D1", "09:02", "09:07", status="DELAYED")
        # Move its current time; original_start stays 09:02.
        f1.start = ts("11:00")
        # Cancelled flight at 00:04 (bucket 0); scheduled flight ignored.
        loads = bucket_loads([f1, make_flight("C1", "00:04", "00:09", status="CANCELLED"),
                              make_flight("S1", "09:03", "09:08")], ts("00:00"))
        # 288 buckets, counts in the right places only.
        self.assertEqual((len(loads), loads[108], loads[0], sum(loads)), (288, 1, 1, 2))


class TestMatrix(unittest.TestCase):
    """Strassen equals classical for odd and even sizes."""

    def test_strassen_matches_classical(self):
        # Odd, even, power-of-two and just-above-power-of-two sizes.
        for n in (1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17):
            # Two random matrices including negatives.
            A, B = random_matrix(n, seed=n, lo=-5, hi=9), random_matrix(n, seed=n + 100, lo=-5, hi=9)
            # Reference product.
            expected = classical_multiply(A, B)
            # Several cutoffs, including full recursion (1).
            for cutoff in (1, 2, 4, 32):
                # Same answer, cropped back to n x n.
                with self.subTest(n=n, cutoff=cutoff):
                    # Compare.
                    self.assertEqual(strassen_multiply(A, B, cutoff), expected)

    def test_classical_known_product_and_errors(self):
        # 2x3 times 3x2.
        self.assertEqual(classical_multiply([[1, 2, 3], [4, 5, 6]], [[7, 8], [9, 10], [11, 12]]),
                         [[58, 64], [139, 154]])
        # Incompatible shapes.
        with self.assertRaises(ValueError):
            # 2x2 times 3x3.
            classical_multiply([[1, 2], [3, 4]], [[1, 2, 3]] * 3)
        # Strassen refuses non-square input.
        with self.assertRaises(ValueError):
            # 1x2 matrix.
            strassen_multiply([[1, 2]], [[1, 2]])


class TestPerfectHash(unittest.TestCase):
    """FKS static perfect hashing of the 20 rule ids."""

    def setUp(self):
        # Build once per test.
        self.fks = FKSPerfectHash(RULE_IDS)

    def test_present_and_absent(self):
        # Every rule id is found.
        self.assertTrue(all(k in self.fks for k in RULE_IDS))
        # Every other integer in 0..1000 is absent (built-in set used only as test oracle).
        rules = set(RULE_IDS)
        # Check all.
        self.assertTrue(all((k in self.fks) == (k in rules) for k in range(0, 1001)))

    def test_structure_is_collision_free_and_linear_space(self):
        # Each second-level table has size s_j^2.
        for size, table in zip(self.fks.bucket_sizes, self.fks.tables):
            # Size rule.
            self.assertEqual(len(table), size * size)
            # Exactly s_j keys stored (no key lost to a collision).
            self.assertEqual(sum(1 for x in table if x is not None), size)
        # FKS space bound.
        self.assertLessEqual(self.fks.storage()["level2_slots"], 4 * len(RULE_IDS))

    def test_duplicate_keys_rejected(self):
        # Duplicates make perfect hashing impossible.
        with self.assertRaises(ValueError):
            # 101 twice.
            FKSPerfectHash([101, 107, 101])


# Allow running this file directly.
if __name__ == "__main__":
    # Run.
    unittest.main()
