"""CSV parsing, timestamp validation and the universal hash table."""

# os.remove deletes temporary files.
import os
# The standard unit-test framework.
import unittest

# Code under test.
# The simulator.
from flightsched.engine import AirportSystem
# Hash table, its tombstone marker, duplicate error and string encoding.
from flightsched.hashing import TOMBSTONE, DuplicateKeyError, UniversalHashTable, encode_id
# Validation error, CSV loader and timestamp parser.
from flightsched.models import FlightError, load_csv, parse_ts
# Helpers.
# Test helpers: official CSV path and temporary CSV writer.
from tests.helpers import OFFICIAL_CSV, row, write_csv


class TestCsvParsing(unittest.TestCase):
    """Loading the official file and rejecting bad rows."""

    def test_official_file_loads_completely(self):
        # Fresh system.
        system = AirportSystem()
        # Load the official CSV.
        count, errors = system.load(OFFICIAL_CSV)
        # All 1000 flights load without errors.
        self.assertEqual((count, errors), (1000, []))
        # 200 flights on each runway, as the handout states.
        self.assertEqual([len(t) for t in system.runways.values()], [200] * 5)
        # Registry and BSTs agree.
        self.assertEqual(system.consistency_check(), [])

    def test_duplicate_ids_rejected_first_kept(self):
        # Two rows share the id DUP0001 (different times, so only the id clashes).
        path = write_csv([row("DUP0001", "09:00", "09:05"), row("DUP0001", "10:00", "10:05"),
                          row("OK00001", "11:00", "11:05")])
        # Always delete the temp file.
        self.addCleanup(os.remove, path)
        # Load.
        system = AirportSystem()
        # Two flights kept, one error.
        count, errors = system.load(path)
        # The second DUP0001 is rejected.
        self.assertEqual(count, 2)
        # Error names the duplicate and the line (line 3 = second data row).
        self.assertEqual(len(errors), 1)
        # Line number and reason.
        self.assertIn("line 3", errors[0])
        # Reason.
        self.assertIn("duplicate flight_id DUP0001", errors[0])
        # The FIRST row is the one kept.
        self.assertEqual(system.find("DUP0001").start.hour, 9)

    def test_ids_are_case_sensitive(self):
        # 'ab001' and 'AB001' are different ids.
        path = write_csv([row("AB001", "09:00", "09:05"), row("ab001", "10:00", "10:05")])
        # Cleanup.
        self.addCleanup(os.remove, path)
        # Both load.
        count, errors = AirportSystem().load(path)
        # No duplicate error.
        self.assertEqual((count, errors), (2, []))

    def test_malformed_rows_reported_with_line_numbers(self):
        # Each bad row has exactly one problem.
        bad = [
            ["X1", "X1", "AAA", "BBB", "R1", "2026-11-27 9:05", "2026-11-27 09:10", "1", "SCHEDULED"],  # 1-digit hour
            ["X2", "X2", "AAA", "BBB", "R1", "2026-02-30 10:00", "2026-02-30 10:05", "1", "SCHEDULED"],  # no Feb 30
            ["X3", "X3", "AAA", "BBB", "R1", "2026-11-27 10:05", "2026-11-27 10:05", "1", "SCHEDULED"],  # start == end
            ["X4", "X4", "AAA", "BBB", "R9", "2026-11-27 10:10", "2026-11-27 10:15", "1", "SCHEDULED"],  # bad runway
            ["X5", "X5", "AAA", "BBB", "R1", "2026-11-27 10:20", "2026-11-27 10:25", "4", "SCHEDULED"],  # bad priority
            ["X6", "X6", "AAA", "BBB", "R1", "2026-11-27 10:30"],                                       # too few fields
            ["X-7", "X7", "AAA", "BBB", "R1", "2026-11-27 10:40", "2026-11-27 10:45", "1", "SCHEDULED"],  # bad id char
            ["X8", "X8", "AAA", "BBB", "R1", "2026-11-27 10:50", "2026-11-27 10:55", "1", "LATE"],       # bad status
        ]
        # One good row plus one that overlaps it on the same runway.
        good = [row("G1", "12:00", "12:05"), row("G2", "12:04", "12:09")]
        # Write the file.
        path = write_csv(bad + good)
        # Cleanup.
        self.addCleanup(os.remove, path)
        # Field-level validation only.
        rows, errors = load_csv(path)
        # 8 bad rows rejected by field validation, 2 rows pass it.
        self.assertEqual((len(rows), len(errors)), (2, 8))
        # The engine then rejects the overlapping G2.
        count, errors = AirportSystem().load(path)
        # One flight survives.
        self.assertEqual(count, 1)
        # Overlap error mentions both flights.
        self.assertTrue(any("G2 overlaps G1" in e for e in errors))
        # Lines are numbered from 2 (line 1 is the header).
        self.assertTrue(errors[0].startswith("line 2:"))

    def test_bad_header_raises(self):
        # Header with a missing column.
        path = write_csv([], header=["flight_id", "airline"])
        # Cleanup.
        self.addCleanup(os.remove, path)
        # The whole file is refused.
        with self.assertRaises(FlightError):
            # Load attempt.
            load_csv(path)

    def test_parse_ts_strict(self):
        # A correct timestamp parses.
        self.assertEqual(parse_ts("2026-11-27 09:00").hour, 9)
        # Every one of these must be rejected.
        for text in ("2026/11/27 09:00", "27-11-2026 09:00", "2026-11-27T09:00", "2026-11-27 24:00",
                     "2026-11-27", "", "2026-11-27 09:00:00", "2026-13-01 10:00"):
            # Each in its own sub-test for a clear failure message.
            with self.subTest(text=text):
                # FlightError expected.
                with self.assertRaises(FlightError):
                    # Parse attempt.
                    parse_ts(text)


class TestUniversalHashTable(unittest.TestCase):
    """Insert, lookup, collisions, tombstones, resize, duplicates and missing keys."""

    def test_parameters_valid(self):
        # Default table.
        t = UniversalHashTable()
        # 1 <= a < p and 0 <= b < p, as the universal family requires.
        self.assertTrue(1 <= t.a < t.p and 0 <= t.b < t.p)
        # Same seed -> same parameters (deterministic).
        self.assertEqual((t.a, t.b), (UniversalHashTable().a, UniversalHashTable().b))
        # Encoded keys lie in [0, p-1].
        self.assertLess(encode_id("ZZ999999"), t.p)

    def test_encoding_collisions_never_cause_false_matches(self):
        # encode_mod=1 maps EVERY string to code 0 -> every key collides.
        t = UniversalHashTable(capacity=16, encode_mod=1)
        # Insert five different ids.
        for k in ("A1", "B2", "C3", "D4", "E5"):
            # Value is the key itself.
            t.insert(k, k)
        # Each lookup returns its own value (full-string compare).
        for k in ("A1", "B2", "C3", "D4", "E5"):
            # Correct value.
            self.assertEqual(t.get(k), k)
        # A sixth key with the same code is still absent.
        self.assertIsNone(t.get("F6"))
        # All but the first insertion collided.
        self.assertEqual(t.collisions, 4)

    def test_linear_probing_tombstones(self):
        # All keys share one home slot, no resizing.
        t = UniversalHashTable(capacity=8, encode_mod=1, auto_resize=False)
        # Home slot of code 0.
        home = t._hash(0)
        # Insert a chain of four keys.
        for k in ("K1", "K2", "K3", "K4"):
            # They land in home, home+1, home+2, home+3.
            t.insert(k, k)
        # K2 sits one slot after home.
        self.assertEqual(t.slots[(home + 1) % 8].key, "K2")
        # Delete K2.
        self.assertTrue(t.delete("K2"))
        # Its slot is now a tombstone, not empty.
        self.assertIs(t.slots[(home + 1) % 8], TOMBSTONE)
        # Counters updated.
        self.assertEqual((t.size, t.tombstones), (3, 1))
        # K4 is still found: the search walks THROUGH the tombstone (4 probes).
        self.assertEqual(t.get("K4"), "K4")
        # Probe count proves the path home..home+3.
        self.assertEqual(t.last_probes, 4)
        # Deleted key is gone.
        self.assertIsNone(t.get("K2"))
        # A new key reuses the tombstone slot.
        t.insert("K5", "K5")
        # Same slot as K2 had.
        self.assertEqual(t.slots[(home + 1) % 8].key, "K5")
        # No tombstones left.
        self.assertEqual(t.tombstones, 0)
        # Deleting a missing key reports False.
        self.assertFalse(t.delete("NOPE"))

    def test_duplicate_and_missing(self):
        # Default table.
        t = UniversalHashTable()
        # First insertion works.
        t.insert("AA10001", 1)
        # Second insertion of the same id fails.
        with self.assertRaises(DuplicateKeyError):
            # Duplicate.
            t.insert("AA10001", 2)
        # The original value is untouched.
        self.assertEqual(t.get("AA10001"), 1)
        # Missing ids return None.
        self.assertIsNone(t.get("ZZ00000"))

    def test_resize_keeps_every_key(self):
        # Tiny table that must grow many times.
        t = UniversalHashTable(capacity=2, max_load=0.7)
        # 500 keys.
        keys = [f"F{i:05d}" for i in range(500)]
        # Insert all.
        for i, k in enumerate(keys):
            # Value i.
            t.insert(k, i)
        # Resizing happened.
        self.assertGreater(t.resizes, 0)
        # Load factor kept under the threshold.
        self.assertLessEqual(t.load_factor(), 0.7)
        # Every key still maps to its value.
        self.assertTrue(all(t.get(k) == i for i, k in enumerate(keys)))
        # Size is exact.
        self.assertEqual(len(t), 500)

    def test_rehash_purges_tombstones(self):
        # Medium table.
        t = UniversalHashTable(capacity=64)
        # Repeatedly insert and delete different keys.
        for i in range(300):
            # Insert a new key.
            t.insert(f"T{i}", i)
            # Delete it again (leaves a tombstone).
            t.delete(f"T{i}")
        # Rehashing at the same size cleared tombstones, so the table did not grow.
        self.assertEqual(t.m, 64)
        # Tombstones stay below the threshold.
        self.assertLess(t.tombstones, 0.7 * t.m)
        # Table is empty of live keys.
        self.assertEqual(len(t), 0)


# Allow 'python tests/test_models_and_hash.py'.
if __name__ == "__main__":
    # Run the tests in this file.
    unittest.main()
