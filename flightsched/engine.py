"""AirportSystem: the single owner of the registry and the five runway BSTs.

Synchronisation rule: a Flight object is stored ONCE and referenced from both the
registry (by flight_id) and, while active, from exactly one runway BST (by
(start, flight_id)). Every mutation follows the same pattern:
    1. check every precondition (duplicate id, conflicts) before changing anything;
    2. if the BST key will change, delete the node FIRST (old key), then change the
       flight's fields, then insert again (new key);
    3. cancelled flights leave the BST but stay in the registry.
consistency_check() verifies this after any sequence of operations.
"""

# dataclass builds simple record classes with __init__ and __repr__.
from dataclasses import dataclass, field
# datetime is used as the type of the time fields in ChangeRecord.
from datetime import datetime

# Local modules.
# Disruption buckets and both maximum-subarray algorithms.
from .analysis import bucket_loads, max_subarray_brute, max_subarray_dc
# RunwayBST: the per-runway binary search tree.
from .bst import RunwayBST
# UniversalHashTable: the flight registry (open addressing).
from .hashing import UniversalHashTable
# Builds the origin-destination flight-count matrix.
from .matrix import route_matrix
# Constants, validation, CSV loading and time helpers.
from .models import (MAX_DELAY, SLOT, VALID_RUNWAYS, build_flight,
                     load_csv, minutes, parse_ts)
# Stable merge sort orders affected flights during recovery.
from .sorting import merge_sort


class OperationError(Exception):
    """A command could not be carried out (missing id, duplicate, conflict...)."""


class ConflictError(OperationError):
    """A requested interval overlaps flights already on the runway."""

    def __init__(self, message, conflicts):
        # Normal exception message.
        super().__init__(message)
        # Ids of the conflicting flights, so the CLI can list them.
        self.conflicts = conflicts


@dataclass
class ChangeRecord:
    """One line of a crisis or update report."""

    # Flight identifier.
    flight_id: str
    # Runway of the flight.
    runway: str
    # Priority 1..3.
    priority: int
    # Start before the operation.
    old_start: datetime
    # End before the operation.
    old_end: datetime
    # Start after the operation (None if cancelled / not inserted).
    new_start: object
    # End after the operation (None if cancelled / not inserted).
    new_end: object
    # Status after the operation.
    status: str
    # Delay in minutes caused by this operation (0 if none).
    delay: int = 0


@dataclass
class CrisisReport:
    """Report printed after RUNWAY_CLOSURE, EMERGENCY_INSERT and MASS_CANCEL."""

    # Heading such as 'RUNWAY_CLOSURE R1 [09:00, 11:00)'.
    title: str
    # One ChangeRecord per affected flight, in processing order.
    records: list = field(default_factory=list)
    # Ids of flights that conflicted with a requested interval.
    conflicts: list = field(default_factory=list)
    # Extra explanatory lines.
    notes: list = field(default_factory=list)
    # EMERGENCY_INSERT only: earliest feasible later start offered.
    offered_start: object = None
    # EMERGENCY_INSERT only: whether the new flight was inserted.
    inserted: bool = False

    @property
    def affected(self):
        """Number of affected flights."""
        # One record per affected flight.
        return len(self.records)

    @property
    def delayed(self):
        """Number of records whose final status is DELAYED."""
        # Count matching records.
        return sum(1 for r in self.records if r.status == "DELAYED")

    @property
    def cancelled(self):
        """Number of records whose final status is CANCELLED."""
        # Count matching records.
        return sum(1 for r in self.records if r.status == "CANCELLED")

    @property
    def total_delay(self):
        """Sum of delay minutes over delayed flights."""
        # Cancelled flights contribute 0.
        return sum(r.delay for r in self.records if r.status == "DELAYED")


def _record(flight, old_start, old_end, delay=0, status=None):
    """Build a ChangeRecord from a flight's current state."""
    # A cancelled flight has no new interval.
    gone = flight.status == "CANCELLED"
    # Fill every field.
    return ChangeRecord(flight.flight_id, flight.runway, flight.priority, old_start, old_end,
                        None if gone else flight.start, None if gone else flight.end,
                        status or flight.status, delay)


class AirportSystem:
    """Registry (hash table) + one BST per runway, always kept in sync."""

    def __init__(self, seed=2026):
        # Seed for the universal hash parameters (deterministic runs).
        self.seed = seed
        # TRACE callback (None = tracing off).
        self.tracer = None
        # Build empty structures.
        self.reset()

    # --------------------------------------------------------------- set-up
    def reset(self):
        """Forget everything (LOAD calls this first, so scenarios start fresh)."""
        # Primary registry: flight_id -> Flight.
        self.registry = UniversalHashTable(seed=self.seed)
        # One empty BST per runway (a 5-entry dict only names the trees;
        # it is not the flight registry).
        self.runways = {name: RunwayBST(name) for name in VALID_RUNWAYS}
        # Flights in load/insertion order, for deterministic listings and sort input.
        self.flights_in_order = []
        # Path of the loaded CSV.
        self.source = None
        # Errors from the last LOAD.
        self.load_errors = []
        # Re-attach the tracer to the new structures.
        self._apply_tracer()

    def set_tracer(self, tracer):
        """Turn TRACE on (callable) or off (None)."""
        # Remember the callback.
        self.tracer = tracer
        # Hand it to the structures.
        self._apply_tracer()

    def _apply_tracer(self):
        """Give the current tracer to the registry and every BST."""
        # Registry tracing.
        self.registry.tracer = self.tracer
        # BST tracing.
        for tree in self.runways.values():
            # Same callback for every runway.
            tree.tracer = self.tracer

    def _quiet(self):
        """Temporarily silence TRACE (bulk work like LOAD would print thousands of lines)."""
        # Remember the current tracer.
        saved = self.tracer
        # Switch tracing off.
        self.set_tracer(None)
        # Caller restores it later.
        return saved

    def load(self, path):
        """Reset, then load and validate a CSV. Returns (flights_loaded, errors)."""
        # Keep the tracer to restore it after loading.
        saved = self.tracer
        # Fresh state: scenarios are never chained.
        self.reset()
        # Silence tracing during the bulk load.
        self.set_tracer(None)
        # Parse and validate fields row by row.
        rows, errors = load_csv(path)
        # Register each valid row.
        for line_no, flight in rows:
            # Duplicates and overlaps are detected here.
            try:
                # Insert into registry and BST.
                self._register(flight)
            # Rejected rows are reported with their line number.
            except OperationError as exc:
                # Keep the message.
                errors.append(f"line {line_no}: {exc}")
        # Remember the file.
        self.source = path
        # Remember the errors.
        self.load_errors = errors
        # Restore tracing.
        self.set_tracer(saved)
        # Summary for the caller.
        return len(self.flights_in_order), errors

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _runway(text):
        """Normalise and validate a runway name."""
        # Accept lower case input.
        name = text.strip().upper()
        # Only R1..R5.
        if name not in VALID_RUNWAYS:
            # Explain.
            raise OperationError(f"unknown runway {text!r}; use one of {', '.join(VALID_RUNWAYS)}")
        # Valid name.
        return name

    @staticmethod
    def _interval(start_text, end_text):
        """Parse two timestamps and require start < end."""
        # Parse start (raises FlightError on bad text).
        start = parse_ts(start_text)
        # Parse end.
        end = parse_ts(end_text)
        # Empty or reversed intervals are invalid.
        if not start < end:
            # Explain.
            raise OperationError("start must be before end")
        # Both datetimes.
        return start, end

    def _register(self, flight):
        """Insert a NEW flight into registry and (if active) its runway BST."""
        # Precondition 1: id not yet used (hash lookup with full-string compare).
        if self.registry.get(flight.flight_id) is not None:
            # Duplicate id.
            raise OperationError(f"duplicate flight_id {flight.flight_id}")
        # Precondition 2: an active flight must not overlap its runway.
        if flight.active:
            # The flight's tree.
            tree = self.runways[flight.runway]
            # O(h) neighbour check (+ listing if conflicting).
            conflicts, _, _ = tree.find_conflicts(flight.start, flight.end)
            # Any overlap blocks the insertion.
            if conflicts:
                # Name the conflicting flights.
                ids = [n.key[1] for n in conflicts]
                # Abort before changing anything.
                raise ConflictError(f"{flight.flight_id} overlaps {', '.join(ids)} on {flight.runway}", ids)
            # Both checks passed: insert into the BST.
            tree.insert(flight)
        # Insert into the registry (cannot fail: duplicate was ruled out).
        self.registry.insert(flight.flight_id, flight)
        # Remember insertion order.
        self.flights_in_order.append(flight)

    def find(self, flight_id):
        """Registry lookup; raises OperationError if missing."""
        # O(1) expected lookup.
        flight = self.registry.get(flight_id)
        # Missing id.
        if flight is None:
            # Meaningful error.
            raise OperationError(f"flight {flight_id!r} not found")
        # Found.
        return flight

    def _active(self, flight_id):
        """Find a flight that must still be active."""
        # Look it up.
        flight = self.find(flight_id)
        # Cancelled flights are not on any runway.
        if not flight.active:
            # Explain.
            raise OperationError(f"flight {flight_id} is already CANCELLED")
        # Active flight.
        return flight

    # ---------------------------------------------------------- basic updates
    def add(self, flight_id, airline, origin, destination, runway, start_text, end_text, priority_text):
        """ADD a new SCHEDULED flight if its interval is free."""
        # Validate fields (FlightError on bad input).
        flight = build_flight(flight_id, airline, origin, destination, runway,
                              start_text, end_text, priority_text, "SCHEDULED")
        # Check and insert in both structures.
        self._register(flight)
        # Return the new flight.
        return flight

    def cancel(self, flight_id):
        """CANCEL: remove from the runway BST, keep the record (status CANCELLED)."""
        # Must be active.
        flight = self._active(flight_id)
        # Interval before cancelling (for the report).
        old_start, old_end = flight.start, flight.end
        # Delete by the CURRENT key.
        self.runways[flight.runway].delete(flight.key)
        # Status change only; the registry entry stays.
        flight.status = "CANCELLED"
        # Report line.
        return _record(flight, old_start, old_end)

    def remove(self, flight_id):
        """REMOVE: delete a flight completely (registry tombstone + BST delete)."""
        # Must exist.
        flight = self.find(flight_id)
        # Active flights are also in a BST.
        if flight.active:
            # Delete the node.
            self.runways[flight.runway].delete(flight.key)
        # Leaves a tombstone in the hash table.
        self.registry.delete(flight_id)
        # Drop from the order list (O(n), only used for listings).
        self.flights_in_order.remove(flight)
        # Return the removed flight.
        return flight

    def reschedule(self, flight_id, new_start_text, runway=None):
        """RESCHEDULE an active flight to a new start (duration kept), optionally on another runway."""
        # Must be active.
        flight = self._active(flight_id)
        # New start.
        new_start = parse_ts(new_start_text)
        # Target runway (same one if not given).
        new_runway = self._runway(runway) if runway else flight.runway
        # Preserve the duration computed from the row.
        new_end = new_start + flight.duration
        # Current tree.
        old_tree = self.runways[flight.runway]
        # Take the flight out first so it cannot conflict with itself.
        old_tree.delete(flight.key)
        # Target tree.
        new_tree = self.runways[new_runway]
        # Check the new interval.
        conflicts, _, _ = new_tree.find_conflicts(new_start, new_end)
        # Conflict -> undo and report.
        if conflicts:
            # Put the unchanged flight back.
            old_tree.insert(flight)
            # Ids of conflicting flights.
            ids = [n.key[1] for n in conflicts]
            # Abort.
            raise ConflictError(f"new slot conflicts with {', '.join(ids)} on {new_runway}", ids)
        # Interval before the change.
        old_start, old_end = flight.start, flight.end
        # Update the shared Flight object (the registry sees it immediately).
        flight.start, flight.end, flight.runway = new_start, new_end, new_runway
        # Later than originally planned = DELAYED, otherwise SCHEDULED.
        flight.status = "DELAYED" if new_start > flight.original_start else "SCHEDULED"
        # Insert under the NEW key.
        new_tree.insert(flight)
        # Report line.
        return _record(flight, old_start, old_end, max(0, flight.delay_minutes()))

    def check_conflict(self, runway, start_text, end_text):
        """CHECK_CONFLICT: (conflicting nodes, predecessor, successor) for an interval."""
        # Validate runway.
        name = self._runway(runway)
        # Validate interval.
        start, end = self._interval(start_text, end_text)
        # Ask the BST.
        return self.runways[name].find_conflicts(start, end)

    def earliest_free_slot(self, runway, earliest, duration, latest_start=None):
        """First start t = earliest + 5k (k >= 0) such that [t, t+duration) is free.

        Returns None if no such t <= latest_start exists. Without latest_start the
        search always succeeds once t passes the last flight's end.
        """
        # The runway's tree.
        tree = self.runways[runway]
        # First candidate.
        t = earliest
        # Stop after the latest allowed start (if any).
        while latest_start is None or t <= latest_start:
            # O(h) neighbour check.
            if tree.is_free(t, t + duration):
                # Found the earliest free slot.
                return t
            # Next 5-minute candidate.
            t += SLOT
        # No slot within the limit.
        return None

    # ------------------------------------------------------- crisis scenarios
    def runway_closure(self, runway, start_text, end_text):
        """Scenario A: close one runway for [start, end) and recover affected flights."""
        # Validate input.
        name = self._runway(runway)
        # Closure window.
        start, end = self._interval(start_text, end_text)
        # The closed runway's tree.
        tree = self.runways[name]
        # Report object.
        report = CrisisReport(f"RUNWAY_CLOSURE {name} [{start:%Y-%m-%d %H:%M}, {end:%Y-%m-%d %H:%M})")
        # Affected = active flights on this runway whose occupancy intersects the window.
        nodes, _, _ = tree.find_conflicts(start, end)
        # Copy out the Flight objects BEFORE deleting. A two-child delete copies the
        # successor's payload into the deleted node, so after several deletions a
        # node object may hold ANOTHER flight; reading n.flight afterwards would give
        # duplicates and lose flights (a test catches exactly this mistake).
        affected = [n.flight for n in nodes]
        # Remove every affected flight so they do not block each other.
        for flight in affected:
            # Delete by current key.
            tree.delete(flight.key)
        # Deterministic order: priority, then original start, then flight_id.
        order = merge_sort(affected, key=lambda f: (f.priority, f.original_start, f.flight_id))
        # Process flights one at a time; earlier ones claim slots first.
        for flight in order:
            # Interval before recovery.
            old_start, old_end = flight.start, flight.end
            # Keep the row's own duration.
            duration = flight.duration
            # Latest legal start: original start + 120 minutes.
            latest = flight.original_start + MAX_DELAY
            # Earliest free start >= closure end, in 5-minute steps, same runway.
            slot = self.earliest_free_slot(name, end, duration, latest)
            # No slot within 120 minutes.
            if slot is None:
                # Cancel (it is already out of the BST; the registry keeps it).
                flight.status = "CANCELLED"
                # Report line.
                report.records.append(_record(flight, old_start, old_end))
            # A slot was found.
            else:
                # New interval with the same duration.
                flight.start, flight.end = slot, slot + duration
                # Mark as delayed.
                flight.status = "DELAYED"
                # Insert under the new key.
                tree.insert(flight)
                # Report line with delay from the ORIGINAL start.
                report.records.append(_record(flight, old_start, old_end, flight.delay_minutes()))
        # Nothing affected.
        if not affected:
            # Say so explicitly.
            report.notes.append("no active flight on this runway intersects the closure window")
        # Document the rule used.
        report.notes.append("order: priority, original start, flight_id; candidate starts from closure end "
                            "in 5-minute steps on the same runway; max delay 120 min else CANCELLED; "
                            "unaffected flights never move")
        # Done.
        return report

    def emergency_insert(self, flight_id, airline, origin, destination, runway,
                         start_text, end_text, priority_text, accept=False):
        """Scenario B: insert a new flight; on conflict offer the earliest later slot."""
        # Validate fields.
        flight = build_flight(flight_id, airline, origin, destination, runway,
                              start_text, end_text, priority_text, "SCHEDULED")
        # Duplicate ids are refused before anything else.
        if self.registry.get(flight.flight_id) is not None:
            # Explain.
            raise OperationError(f"duplicate flight_id {flight.flight_id}")
        # Requested interval.
        req_start, req_end = flight.start, flight.end
        # Report object.
        report = CrisisReport(f"EMERGENCY_INSERT {flight.flight_id} {flight.runway} "
                              f"[{req_start:%Y-%m-%d %H:%M}, {req_end:%Y-%m-%d %H:%M})")
        # Step 1: does the requested interval conflict?
        nodes, _, _ = self.runways[flight.runway].find_conflicts(req_start, req_end)
        # Ids of conflicting flights.
        report.conflicts = [n.key[1] for n in nodes]
        # Free -> insert as requested.
        if not nodes:
            # Insert in both structures.
            self._register(flight)
            # Mark success.
            report.inserted = True
            # Report line.
            report.records.append(_record(flight, req_start, req_end))
            # Done.
            return report
        # Step 2: earliest feasible LATER slot (requested start + 5, +10, ...).
        offer = self.earliest_free_slot(flight.runway, req_start + SLOT, flight.duration)
        # Save the offer.
        report.offered_start = offer
        # Only insert when the user explicitly accepts the conflict-free slot.
        if accept:
            # Move the new flight to the offered slot (its first real schedule).
            flight.start, flight.end = offer, offer + flight.duration
            # Its original time is the accepted slot.
            flight.original_start, flight.original_end = flight.start, flight.end
            # Insert (the slot was just checked to be free).
            self._register(flight)
            # Mark success.
            report.inserted = True
            # Report line with the shift relative to the request.
            report.records.append(_record(flight, req_start, req_end, minutes(offer - req_start)))
            # Explain.
            report.notes.append("inserted at the offered slot; no existing flight was moved")
        # Not accepted: nothing changes.
        else:
            # Report line with no new interval.
            report.records.append(ChangeRecord(flight.flight_id, flight.runway, flight.priority,
                                               req_start, req_end, None, None, "NOT_INSERTED", 0))
            # Tell the user how to accept.
            report.notes.append("not inserted; repeat the command with ACCEPT to take the offered slot")
        # Done.
        return report

    def mass_cancel(self, start_text, end_text):
        """Scenario C: cancel every active flight whose START lies in [start, end), all runways."""
        # Window.
        start, end = self._interval(start_text, end_text)
        # Report object.
        report = CrisisReport(f"MASS_CANCEL [{start:%Y-%m-%d %H:%M}, {end:%Y-%m-%d %H:%M}) all runways")
        # Runways in fixed order R1..R5 for deterministic output.
        for name in VALID_RUNWAYS:
            # This runway's tree.
            tree = self.runways[name]
            # Copy the flights out before deleting (same rule as runway_closure: never
            # read a node object after the tree has been changed).
            victims = [n.flight for n in tree.range_search(start, end)]
            # Cancel each.
            for flight in victims:
                # Interval before cancelling.
                old_start, old_end = flight.start, flight.end
                # Remove from the active BST.
                tree.delete(flight.key)
                # Keep the record in the registry with status CANCELLED.
                flight.status = "CANCELLED"
                # Report line.
                report.records.append(_record(flight, old_start, old_end))
        # Nothing matched.
        if not report.records:
            # Say so.
            report.notes.append("no active flight starts inside the window")
        # Done.
        return report

    # --------------------------------------------------------------- queries
    def list_runway(self, runway, start_text=None, end_text=None):
        """In-order listing of a runway, optionally only starts in [start, end)."""
        # Validate runway.
        name = self._runway(runway)
        # Whole runway.
        if start_text is None:
            # In-order traversal = sorted by (start, id).
            return [n.flight for n in self.runways[name].inorder()]
        # Range listing.
        start, end = self._interval(start_text, end_text)
        # Pruned traversal.
        return [n.flight for n in self.runways[name].range_search(start, end)]

    def neighbours(self, flight_id):
        """Predecessor and successor of an active flight in its runway BST."""
        # Must be active.
        flight = self._active(flight_id)
        # Its tree.
        tree = self.runways[flight.runway]
        # Previous and next flights by key.
        return tree.predecessor(flight.key), tree.successor(flight.key)

    def all_flights(self):
        """Every flight in insertion order (cancelled included)."""
        # Copy so callers can sort without touching the internal list.
        return list(self.flights_in_order)

    def stats(self):
        """Numbers for the STATS command."""
        # Status counters.
        by_status = {"SCHEDULED": 0, "DELAYED": 0, "CANCELLED": 0}
        # Count over the registry.
        for flight in self.registry.values():
            # Increment the matching counter.
            by_status[flight.status] += 1
        # Per-runway data.
        runways = {}
        # Fixed order.
        for name in VALID_RUNWAYS:
            # The tree.
            tree = self.runways[name]
            # Size and height (height shows how far from log2 n the tree is).
            runways[name] = {"active": len(tree), "height": tree.height()}
        # Everything together.
        return {"source": self.source, "total": len(self.registry), "by_status": by_status,
                "runways": runways, "hash": self.registry.stats(),
                "problems": self.consistency_check()}

    def consistency_check(self):
        """List of synchronisation problems between registry and BSTs (empty = OK)."""
        # Silence TRACE (this does many lookups).
        saved = self._quiet()
        # Problems found.
        problems = []
        # Active flights according to the registry.
        active = 0
        # Check every registry entry.
        for fid, flight in self.registry.items():
            # Key must equal the flight's own id.
            if fid != flight.flight_id:
                # Corrupted entry.
                problems.append(f"registry key {fid} holds flight {flight.flight_id}")
            # Look for the flight in its runway tree.
            node = self.runways[flight.runway].search(flight.key)
            # Active flights must be in the tree as the SAME object.
            if flight.active:
                # Count.
                active += 1
                # Missing or different object.
                if node is None or node.flight is not flight:
                    # Report.
                    problems.append(f"active flight {fid} missing from BST {flight.runway}")
            # Cancelled flights must not be in a tree.
            elif node is not None and node.flight is flight:
                # Report.
                problems.append(f"cancelled flight {fid} still in BST {flight.runway}")
        # Nodes over all trees.
        in_trees = 0
        # Check every tree.
        for name, tree in self.runways.items():
            # Order, overlap and size invariants.
            problems.extend(tree.check_invariant())
            # Every node must point to a registered, active flight of this runway.
            for node in tree.inorder():
                # Count nodes.
                in_trees += 1
                # The registry must return the same object.
                if self.registry.get(node.key[1]) is not node.flight:
                    # Report.
                    problems.append(f"BST {name} node {node.key[1]} not in registry")
                # Must be active and on this runway.
                if not node.flight.active or node.flight.runway != name:
                    # Report.
                    problems.append(f"BST {name} node {node.key[1]} has wrong status/runway")
        # Totals must agree.
        if in_trees != active:
            # Report.
            problems.append(f"{in_trees} BST nodes but {active} active flights")
        # Order list must match the registry size.
        if len(self.flights_in_order) != len(self.registry):
            # Report.
            problems.append("insertion-order list and registry sizes differ")
        # Restore TRACE.
        self.set_tracer(saved)
        # Empty list = consistent.
        return problems

    # ------------------------------------------------------------- analysis
    def simulation_day(self):
        """Midnight of the earliest ORIGINAL start in the data (2026-11-27 for the official file)."""
        # Need data.
        if not len(self.registry):
            # Explain.
            raise OperationError("no flights loaded")
        # Earliest original start over all flights.
        first = min(f.original_start for f in self.flights_in_order)
        # Truncate to midnight.
        return first.replace(hour=0, minute=0)

    def disruption_analysis(self):
        """Bucket loads plus both maximum-subarray results."""
        # Simulation date.
        day = self.simulation_day()
        # 288 bucket counts.
        loads = bucket_loads(self.flights_in_order, day)
        # Divide and conquer answer.
        dc = max_subarray_dc(loads)
        # O(n^2) reference answer.
        brute = max_subarray_brute(loads)
        # Everything for the report.
        return {"day": day, "loads": loads, "dc": dc, "brute": brute}

    def route_matrix(self):
        """Origin-destination counts of ACTIVE flights over every airport in the data."""
        # Airports come from ALL flights (a cancelled route keeps its row/column);
        # counts come from active flights only. On a fresh load both are the full file.
        return route_matrix(self.flights_in_order,
                            counted=[f for f in self.flights_in_order if f.active])
