"""The three official crisis scenarios (fresh-load regressions) and registry/BST consistency.

Each scenario is checked against an INDEPENDENT reference written with plain lists
and the csv module, so the test does not simply repeat the engine's own logic.
"""

# csv: independent reading of the official file.
import csv
# random: reproducible random operation sequences.
import random
# Unit-test framework.
import unittest
# Time arithmetic for the reference implementation.
from datetime import datetime, timedelta

# Code under test.
# The simulator and its error types.
from flightsched.engine import AirportSystem, ConflictError, OperationError
# Helpers.
# Path of the official CSV.
from tests.helpers import OFFICIAL_CSV


def read_reference_rows():
    """Official CSV as plain dicts with parsed times (independent of flightsched.models)."""
    # Open the file.
    with open(OFFICIAL_CSV, newline="") as handle:
        # DictReader maps header names to values.
        rows = list(csv.DictReader(handle))
    # Convert fields.
    for r in rows:
        # Start datetime.
        r["start"] = datetime.strptime(r["start_time"], "%Y-%m-%d %H:%M")
        # End datetime.
        r["end"] = datetime.strptime(r["end_time"], "%Y-%m-%d %H:%M")
        # Integer priority.
        r["priority"] = int(r["priority"])
    # Plain list of dicts.
    return rows


def reference_closure(rows, runway, s, e):
    """Brute-force greedy recovery: returns {flight_id: new_start or None}."""
    # Flights on the closed runway.
    on = [r for r in rows if r["runway"] == runway]
    # Occupancy intersects [s, e).
    affected = [r for r in on if r["start"] < e and r["end"] > s]
    # Intervals of everything that stays put.
    occupied = [(r["start"], r["end"]) for r in on if r not in affected]
    # Required processing order.
    affected.sort(key=lambda r: (r["priority"], r["start"], r["flight_id"]))
    # Outcome per flight.
    result = {}
    # Greedy placement.
    for r in affected:
        # Duration from the row.
        dur = r["end"] - r["start"]
        # First candidate: closure end.
        t = e
        # Default: cancelled.
        result[r["flight_id"]] = None
        # Up to 120 minutes after the original start.
        while t <= r["start"] + timedelta(minutes=120):
            # Linear scan over all occupied intervals (O(n) per candidate).
            if all(not (t < oe and t + dur > os) for os, oe in occupied):
                # Place it.
                result[r["flight_id"]] = t
                # It now occupies the slot.
                occupied.append((t, t + dur))
                # Next flight.
                break
            # Next 5-minute candidate.
            t += timedelta(minutes=5)
    # Mapping of outcomes.
    return result


def fresh():
    """A system with the official file freshly loaded."""
    # New system.
    system = AirportSystem()
    # Load.
    system.load(OFFICIAL_CSV)
    # Ready.
    return system


def snapshot(system):
    """(id, runway, start, end, status) of every flight - for 'nothing else moved' checks."""
    # Sorted for comparison.
    return sorted((f.flight_id, f.runway, f.start, f.end, f.status) for f in system.all_flights())


class TestScenarioA(unittest.TestCase):
    """RUNWAY_CLOSURE R1 2026-11-27 09:00 - 11:00."""

    # Closure window.
    S, E = datetime(2026, 11, 27, 9, 0), datetime(2026, 11, 27, 11, 0)

    def run_a(self):
        # Fresh system.
        system = fresh()
        # State before.
        before = {f.flight_id: (f.start, f.end) for f in system.all_flights()}
        # Run the scenario.
        report = system.runway_closure("R1", "2026-11-27 09:00", "2026-11-27 11:00")
        # Everything the test needs.
        return system, before, report

    def test_matches_independent_reference(self):
        # Engine result.
        system, _, report = self.run_a()
        # Reference result.
        expected = reference_closure(read_reference_rows(), "R1", self.S, self.E)
        # Same affected set.
        self.assertEqual({r.flight_id for r in report.records}, set(expected))
        # Same outcome per flight.
        for r in report.records:
            # New start (None = cancelled).
            self.assertEqual(r.new_start, expected[r.flight_id], r.flight_id)

    def test_official_totals_regression(self):
        # Engine result.
        system, _, report = self.run_a()
        # Values recorded from the official run (see README).
        self.assertEqual((report.affected, report.delayed, report.cancelled, report.total_delay), (18, 1, 17, 114))
        # The only delayed flight: priority 1, earliest original start.
        self.assertEqual([(r.flight_id, r.new_start.strftime("%H:%M")) for r in report.records
                          if r.status == "DELAYED"], [("BA10079", "11:00")])
        # F910078 (08:59-09:04) is affected because its occupancy reaches into 09:00.
        self.assertIn("F910078", [r.flight_id for r in report.records])

    def test_rules_hold(self):
        # Engine result.
        system, before, report = self.run_a()
        # Ids touched by the scenario.
        touched = {r.flight_id for r in report.records}
        # Processing order is priority, original start, id.
        keys = [(r.priority, r.old_start, r.flight_id) for r in report.records]
        # Already sorted.
        self.assertEqual(keys, sorted(keys))
        # Check every flight.
        for f in system.all_flights():
            # Unaffected flights never move.
            if f.flight_id not in touched:
                # Same times as before.
                self.assertEqual((f.start, f.end), before[f.flight_id])
            # Delayed flights obey every rule.
            elif f.status == "DELAYED":
                # Same runway, after the closure, within 120 minutes, duration kept.
                self.assertTrue(f.runway == "R1" and f.start >= self.E and
                                f.delay_minutes() <= 120 and f.duration == timedelta(minutes=5))
        # Other runways are unchanged.
        self.assertTrue(all(len(system.runways[r]) == 200 for r in ("R2", "R3", "R4", "R5")))
        # Cancelled flights remain in the registry.
        self.assertEqual(len(system.registry), 1000)
        # Registry and BSTs agree.
        self.assertEqual(system.consistency_check(), [])

    def test_fresh_load_is_repeatable(self):
        # Run twice from separate fresh loads.
        first = self.run_a()[2]
        # Second run.
        second = self.run_a()[2]
        # Identical reports (deterministic).
        self.assertEqual(first.records, second.records)


class TestScenarioB(unittest.TestCase):
    """EMERGENCY_INSERT EM90001 JFK->BOS on R1 2026-11-27 09:00-09:05, priority 1."""

    # Command arguments.
    ARGS = ("EM90001", "EM", "JFK", "BOS", "R1", "2026-11-27 09:00", "2026-11-27 09:05", "1")

    def test_conflict_reported_and_nothing_inserted(self):
        # Fresh system.
        system = fresh()
        # State before.
        before = snapshot(system)
        # Ask without accepting.
        report = system.emergency_insert(*self.ARGS)
        # F910078 (08:59-09:04) blocks 09:00-09:05.
        self.assertEqual(report.conflicts, ["F910078"])
        # Not inserted.
        self.assertFalse(report.inserted)
        # Registry unchanged.
        self.assertIsNone(system.registry.get("EM90001"))
        # No flight moved.
        self.assertEqual(snapshot(system), before)

    def test_offer_is_earliest_free_5_minute_slot(self):
        # Fresh system.
        system = fresh()
        # Ask.
        report = system.emergency_insert(*self.ARGS)
        # Independent check: R1 intervals as plain tuples.
        r1 = [(r["start"], r["end"]) for r in read_reference_rows() if r["runway"] == "R1"]
        # Walk candidates 09:05, 09:10, ... until the first free one.
        t = datetime(2026, 11, 27, 9, 5)
        # Linear search.
        while any(t < e and t + timedelta(minutes=5) > s for s, e in r1):
            # Next candidate.
            t += timedelta(minutes=5)
        # Same slot as the engine offered.
        self.assertEqual(report.offered_start, t)
        # R1 flights sit on a 7-minute grid, so the first free slot is after the last flight.
        self.assertEqual(t, datetime(2026, 11, 27, 23, 20))

    def test_accept_inserts_without_moving_others(self):
        # Fresh system.
        system = fresh()
        # State before.
        before = snapshot(system)
        # Accept the offer.
        report = system.emergency_insert(*self.ARGS, accept=True)
        # Inserted.
        self.assertTrue(report.inserted)
        # At the offered slot.
        self.assertEqual(system.find("EM90001").start, report.offered_start)
        # Everything else exactly as before.
        self.assertEqual([s for s in snapshot(system) if s[0] != "EM90001"], before)
        # Consistent.
        self.assertEqual(system.consistency_check(), [])

    def test_free_request_is_inserted_directly_and_duplicate_refused(self):
        # Fresh system.
        system = fresh()
        # 23:20-23:25 on R1 is free.
        report = system.emergency_insert("EM90002", "EM", "JFK", "BOS", "R1",
                                         "2026-11-27 23:20", "2026-11-27 23:25", "1")
        # Inserted straight away, no conflicts.
        self.assertTrue(report.inserted and not report.conflicts)
        # Same id again is refused.
        with self.assertRaises(OperationError):
            # Duplicate.
            system.emergency_insert("EM90002", "EM", "JFK", "BOS", "R2",
                                    "2026-11-27 23:20", "2026-11-27 23:25", "1")


class TestScenarioC(unittest.TestCase):
    """MASS_CANCEL 2026-11-27 14:00 - 15:00 on all runways."""

    def test_matches_reference_and_keeps_records(self):
        # Fresh system.
        system = fresh()
        # Run.
        report = system.mass_cancel("2026-11-27 14:00", "2026-11-27 15:00")
        # Reference: START in [14:00, 15:00).
        s, e = datetime(2026, 11, 27, 14), datetime(2026, 11, 27, 15)
        # Expected ids.
        expected = {r["flight_id"] for r in read_reference_rows() if s <= r["start"] < e}
        # Same set.
        self.assertEqual({r.flight_id for r in report.records}, expected)
        # Recorded totals.
        self.assertEqual((report.affected, report.cancelled), (45, 45))
        # Every one is CANCELLED, still in the registry, and absent from its BST.
        for fid in expected:
            # Registry lookup.
            f = system.find(fid)
            # Status and BST absence.
            self.assertTrue(f.status == "CANCELLED" and system.runways[f.runway].search(f.key) is None)
        # 1000 records kept; 955 active.
        self.assertEqual((len(system.registry), sum(len(t) for t in system.runways.values())), (1000, 955))
        # Flights that START before 14:00 or at/after 15:00 are untouched, even if they
        # overlap the window (e.g. 14:56-15:01 starts inside and IS cancelled; 13:58-14:03 would not be).
        for r in read_reference_rows():
            # Outside the START window.
            if not s <= r["start"] < e:
                # Still scheduled.
                self.assertEqual(system.find(r["flight_id"]).status, "SCHEDULED")
        # Consistent.
        self.assertEqual(system.consistency_check(), [])

    def test_scenarios_are_independent(self):
        # C alone.
        alone = fresh().mass_cancel("2026-11-27 14:00", "2026-11-27 15:00").records
        # A first, then LOAD again, then C.
        system = fresh()
        # Scenario A.
        system.runway_closure("R1", "2026-11-27 09:00", "2026-11-27 11:00")
        # LOAD resets all state.
        system.load(OFFICIAL_CSV)
        # Scenario C again.
        after_reload = system.mass_cancel("2026-11-27 14:00", "2026-11-27 15:00").records
        # Identical: no state leaked from A.
        self.assertEqual(alone, after_reload)


class TestConsistencyAfterUpdates(unittest.TestCase):
    """Random sequences of every mutation keep registry and BSTs synchronised."""

    def test_random_operations(self):
        # Fresh system.
        system = fresh()
        # Fixed seed -> reproducible.
        rng = random.Random(42)
        # 400 random operations.
        for step in range(400):
            # Pick an operation.
            op = rng.choice(["add", "cancel", "reschedule", "remove", "closure", "mass"])
            # Random existing flight.
            victim = rng.choice(system.all_flights())
            # Random time of day.
            t = datetime(2026, 11, 27) + timedelta(minutes=rng.randrange(0, 24 * 60 - 10))
            # Text form.
            text = t.strftime("%Y-%m-%d %H:%M")
            # Errors (conflicts, cancelled flights...) are expected and fine.
            try:
                # Dispatch.
                if op == "add":
                    # New flight at a random time.
                    system.add(f"RN{step:04d}", "RN", "AAA", "BBB", rng.choice(["R1", "R2", "R3"]), text,
                               (t + timedelta(minutes=rng.choice([3, 5, 9]))).strftime("%Y-%m-%d %H:%M"), "2")
                # Cancel.
                elif op == "cancel":
                    # Random flight.
                    system.cancel(victim.flight_id)
                # Reschedule.
                elif op == "reschedule":
                    # Random time, maybe another runway.
                    system.reschedule(victim.flight_id, text, rng.choice([None, "R4"]))
                # Remove (tombstones).
                elif op == "remove":
                    # Random flight.
                    system.remove(victim.flight_id)
                # Short closure.
                elif op == "closure" and step % 50 == 0:
                    # 20-minute closure.
                    system.runway_closure(rng.choice(["R1", "R5"]), text,
                                          (t + timedelta(minutes=20)).strftime("%Y-%m-%d %H:%M"))
                # Short mass cancel.
                elif op == "mass" and step % 50 == 0:
                    # 10-minute window.
                    system.mass_cancel(text, (t + timedelta(minutes=10)).strftime("%Y-%m-%d %H:%M"))
            # Expected failures.
            except (OperationError, ConflictError):
                # Ignore; the state must still be consistent.
                pass
            # Check after every step.
            self.assertEqual(system.consistency_check(), [], f"after step {step} ({op})")


# Allow running this file directly.
if __name__ == "__main__":
    # Run.
    unittest.main()
