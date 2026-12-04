"""Runway BST operations and conflict detection."""

# Unit-test framework.
import unittest

# Code under test.
# The runway BST.
from flightsched.bst import RunwayBST
# The simulator and its conflict error.
from flightsched.engine import AirportSystem, ConflictError
# Helpers.
# Test helpers: flight factory and timestamp maker.
from tests.helpers import make_flight, ts


def build_tree(times):
    """BST with one 5-minute flight per 'HH:MM' start, inserted in the given order."""
    # Empty tree.
    tree = RunwayBST("R1")
    # Insert each flight.
    for i, start in enumerate(times):
        # End = start + 5 minutes (hours never wrap in these tests).
        h, m = map(int, start.split(":"))
        # Compute the end text.
        end = f"{h + (m + 5) // 60:02d}:{(m + 5) % 60:02d}"
        # Insert.
        tree.insert(make_flight(f"F{i}", start, end))
    # Finished tree.
    return tree


def starts(tree):
    """'HH:MM' of every node in in-order sequence."""
    # In-order traversal gives sorted keys.
    return [n.start.strftime("%H:%M") for n in tree.inorder()]


class TestBST(unittest.TestCase):
    """Insert / delete / search / traversal."""

    # Insertion order gives root 10:00 with two full subtrees.
    ORDER = ["10:00", "09:00", "11:00", "08:00", "09:30", "10:30", "12:00"]

    def test_inorder_sorted(self):
        # Build the tree.
        tree = build_tree(self.ORDER)
        # In-order is sorted.
        self.assertEqual(starts(tree), sorted(self.ORDER))
        # Height of this perfectly balanced tree is 2.
        self.assertEqual(tree.height(), 2)

    def test_delete_root_with_two_children(self):
        # Build the tree.
        tree = build_tree(self.ORDER)
        # Key of the root (10:00).
        root_key = tree.root.key
        # Delete it.
        removed = tree.delete(root_key)
        # The removed flight is the one that was at the root.
        self.assertEqual(removed.start, ts("10:00"))
        # The in-order successor (10:30) moved into the root.
        self.assertEqual(tree.root.start, ts("10:30"))
        # Remaining keys are still sorted and complete.
        self.assertEqual(starts(tree), ["08:00", "09:00", "09:30", "10:30", "11:00", "12:00"])
        # Size updated and invariants hold.
        self.assertEqual((tree.size, tree.check_invariant()), (6, []))

    def test_delete_leaf_one_child_and_missing(self):
        # Build the tree.
        tree = build_tree(self.ORDER)
        # 08:00 is a leaf.
        tree.delete(tree.search((ts("08:00"), "F3")).key)
        # 09:00 now has one child (09:30).
        tree.delete(tree.search((ts("09:00"), "F1")).key)
        # The child took its place.
        self.assertEqual(tree.root.left.start, ts("09:30"))
        # Sorted and consistent.
        self.assertEqual(starts(tree), ["09:30", "10:00", "10:30", "11:00", "12:00"])
        # Deleting a missing key raises KeyError.
        with self.assertRaises(KeyError):
            # Already deleted.
            tree.delete((ts("08:00"), "F3"))

    def test_delete_only_node(self):
        # One-node tree.
        tree = build_tree(["09:00"])
        # Delete the root that has no children.
        tree.delete(tree.root.key)
        # Tree is empty.
        self.assertIsNone(tree.root)
        # Height convention for empty tree.
        self.assertEqual(tree.height(), -1)

    def test_predecessor_successor(self):
        # Build the tree.
        tree = build_tree(self.ORDER)
        # Key of 10:00.
        key = (ts("10:00"), "F0")
        # Previous start is 09:30.
        self.assertEqual(tree.predecessor(key).start, ts("09:30"))
        # Next start is 10:30.
        self.assertEqual(tree.successor(key).start, ts("10:30"))
        # Smallest key has no predecessor.
        self.assertIsNone(tree.predecessor((ts("08:00"), "F3")))
        # Largest key has no successor.
        self.assertIsNone(tree.successor((ts("12:00"), "F6")))
        # Works for keys NOT in the tree too (probe key at 09:45).
        self.assertEqual(tree.predecessor((ts("09:45"), "")).start, ts("09:30"))
        # Successor of that probe.
        self.assertEqual(tree.successor((ts("09:45"), "")).start, ts("10:00"))

    def test_range_search(self):
        # Build the tree.
        tree = build_tree(self.ORDER)
        # Starts in [09:00, 10:30) -> 09:00, 09:30, 10:00 (10:30 excluded: half-open).
        found = [n.start.strftime("%H:%M") for n in tree.range_search(ts("09:00"), ts("10:30"))]
        # Exactly those three.
        self.assertEqual(found, ["09:00", "09:30", "10:00"])

    def test_sorted_insertion_degenerates(self):
        # 250 increasing starts (00:00, 00:05, ...) -> inserted in sorted order the tree is a linked list.
        times = [f"{h:02d}:{m:02d}" for h in range(0, 24) for m in range(0, 60, 5)][:250]
        # Sorted insertion order.
        tree = build_tree(times)
        # Height n-1: the O(n) worst case for unbalanced BSTs.
        self.assertEqual(tree.height(), 249)
        # Iterative code handles it without recursion errors.
        self.assertEqual(len(tree.inorder()), 250)


class TestConflicts(unittest.TestCase):
    """Half-open intervals, cross-runway independence, conflict insertion."""

    def setUp(self):
        # Empty system for each test.
        self.system = AirportSystem()
        # A at [09:15, 09:20) on R1.
        self.system.add("A1", "AA", "ATL", "BOS", "R1", "2026-11-27 09:15", "2026-11-27 09:20", "1")

    def test_exact_boundary_is_not_a_conflict(self):
        # B starts exactly when A ends: [09:20, 09:25) is allowed.
        self.system.add("B1", "BB", "ATL", "BOS", "R1", "2026-11-27 09:20", "2026-11-27 09:25", "1")
        # A flight ending exactly when A starts is allowed too.
        self.system.add("C1", "CC", "ATL", "BOS", "R1", "2026-11-27 09:10", "2026-11-27 09:15", "1")
        # Three flights, consistent.
        self.assertEqual((len(self.system.runways["R1"]), self.system.consistency_check()), (3, []))

    def test_overlap_by_one_minute_conflicts_and_lists_all(self):
        # Second flight right after A.
        self.system.add("B1", "BB", "ATL", "BOS", "R1", "2026-11-27 09:20", "2026-11-27 09:25", "1")
        # [09:19, 09:21) overlaps A (by 1 min) and B (by 1 min).
        conflicts, pred, succ = self.system.check_conflict("R1", "2026-11-27 09:19", "2026-11-27 09:21")
        # Both are reported.
        self.assertEqual([n.key[1] for n in conflicts], ["A1", "B1"])
        # The neighbours used for the O(h) decision.
        self.assertEqual((pred.key[1], succ.key[1]), ("A1", "B1"))

    def test_cross_runway_independence(self):
        # Same interval as A but on R2: no conflict.
        self.system.add("A2", "AA", "ATL", "BOS", "R2", "2026-11-27 09:15", "2026-11-27 09:20", "1")
        # R2 check sees only R2 flights.
        conflicts, _, _ = self.system.check_conflict("R2", "2026-11-27 09:17", "2026-11-27 09:18")
        # Only A2 conflicts, not A1.
        self.assertEqual([n.key[1] for n in conflicts], ["A2"])

    def test_conflicting_insert_is_rejected_without_side_effects(self):
        # Overlaps A.
        with self.assertRaises(ConflictError) as ctx:
            # Attempt to add.
            self.system.add("X1", "XX", "ATL", "BOS", "R1", "2026-11-27 09:18", "2026-11-27 09:23", "1")
        # The error lists the conflicting id.
        self.assertEqual(ctx.exception.conflicts, ["A1"])
        # Nothing was inserted anywhere.
        self.assertIsNone(self.system.registry.get("X1"))
        # R1 still has one flight.
        self.assertEqual(len(self.system.runways["R1"]), 1)
        # Structures still agree.
        self.assertEqual(self.system.consistency_check(), [])

    def test_duration_is_taken_from_the_row(self):
        # A 20-minute flight.
        f = self.system.add("L1", "LL", "ATL", "BOS", "R3", "2026-11-27 10:00", "2026-11-27 10:20", "2")
        # Rescheduling keeps 20 minutes.
        self.system.reschedule("L1", "2026-11-27 11:00")
        # New end is 11:20.
        self.assertEqual(f.end, ts("11:20"))
        # Later than planned -> DELAYED.
        self.assertEqual(f.status, "DELAYED")


# Allow running this file directly.
if __name__ == "__main__":
    # Run.
    unittest.main()
