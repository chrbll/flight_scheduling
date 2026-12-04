"""Command language, batch runner and interactive numbered menu.

Every way of using the program ends in CommandProcessor.execute(line), so the
interactive menu, batch files and the automated tests run exactly the same code.
"""

# re: recognise date and time tokens typed without quotes.
import re
# shlex: split a command line like a shell does (respects "quoted strings").
import shlex
# timedelta: converts bucket indices to clock times in ANALYZE output.
from datetime import timedelta

# Graded algorithm modules used directly by some commands.
# sorting: counting sort, radix sorts and merge sort.
from . import sorting
# The simulator and its error types.
from .engine import AirportSystem, ConflictError, OperationError
# Raised by the hash table on a duplicate id.
from .hashing import DuplicateKeyError
# The two multiplication algorithms compared by MATRIX.
from .matrix import classical_multiply, strassen_multiply
# Validation error type and timestamp formatter.
from .models import FlightError, fmt_ts
# The 20 rule ids and the FKS perfect-hash table.
from .perfect_hash import RULE_IDS, FKSPerfectHash

# A bare date token, e.g. 2026-11-27.
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# A bare time token, e.g. 09:00.
_TIME_RE = re.compile(r"^\d{1,2}:\d{2}$")

# Text shown by HELP (also copied into README).
HELP_TEXT = """\
Commands (case-insensitive; timestamps "YYYY-MM-DD HH:MM", quotes recommended):
  LOAD <csv>                                   reset everything and load a CSV
  STATS                                        counts, BST heights, hash stats, consistency
  LIST_RUNWAY <R#> ["<from>" "<to>"]           in-order listing (optionally starts in [from,to))
  FIND <flight_id>                             registry lookup (+ probes, BST neighbours)
  ADD <id> <airline> <orig> <dest> <R#> "<start>" "<end>" <priority>
  CANCEL <flight_id>                           cancel: leave BST, keep CANCELLED record
  REMOVE <flight_id>                           delete completely (hash tombstone)
  RESCHEDULE <flight_id> "<new_start>" [R#]    move, keeping duration
  CHECK_CONFLICT <R#> "<start>" "<end>"        predecessor/successor conflict test
  RUNWAY_CLOSURE <R#> "<start>" "<end>"        scenario A
  EMERGENCY_INSERT <id> <airline> <orig> <dest> <R#> "<start>" "<end>" <priority> [ACCEPT]
                                               scenario B (ACCEPT takes the offered slot)
  MASS_CANCEL "<start>" "<end>"                scenario C
  SORT_PRIORITY [limit]                        stable counting sort on priority
  SORT_ID [limit] [NUMERIC|CHAR|BOTH]          LSD radix sorts on flight_id
  ANALYZE                                      divide-and-conquer max disruption window
  MATRIX [cutoff]                              route matrix A, A x A classical vs Strassen
  PERFECT_HASH [rule_id ...]                   FKS perfect hashing of the 20 rule ids
  BENCHMARK [QUICK|FULL]                       run the experiment suite
  TRACE ON|OFF                                 show BST paths, hash probes, sort passes
  HELP                                         this text
  EXIT | QUIT                                  leave
Lines starting with # are comments in batch files."""


def tokenize(line):
    """Split a command line; also join an unquoted 'YYYY-MM-DD HH:MM' pair into one token."""
    # shlex keeps "2026-11-27 09:00" together and treats # as a comment start.
    raw = shlex.split(line, comments=True)
    # Output tokens.
    tokens = []
    # Index into raw.
    i = 0
    # Walk every token.
    while i < len(raw):
        # A date followed by a time was typed without quotes.
        if i + 1 < len(raw) and _DATE_RE.match(raw[i]) and _TIME_RE.match(raw[i + 1]):
            # Merge them into one timestamp token.
            tokens.append(raw[i] + " " + raw[i + 1])
            # Skip both.
            i += 2
        # Any other token.
        else:
            # Keep as is.
            tokens.append(raw[i])
            # Next.
            i += 1
    # Final token list.
    return tokens


def _interval_text(start, end):
    """'2026-11-27 09:06-09:11' style text (full end timestamp if the date differs)."""
    # Cancelled / not inserted.
    if start is None:
        # Dash placeholder, padded to the column width.
        return "-"
    # Same calendar day -> print only the end's clock time.
    if start.date() == end.date():
        # Compact form.
        return f"{fmt_ts(start)}-{end:%H:%M}"
    # Different days -> full end timestamp.
    return f"{fmt_ts(start)} - {fmt_ts(end)}"


class CommandProcessor:
    """Parses and runs commands against one AirportSystem."""

    def __init__(self, system=None, out=print):
        # The simulator (a fresh one if none is given).
        self.system = system or AirportSystem()
        # Output function (tests pass a collector instead of print).
        self.out = out
        # Number of commands that failed (batch mode exit status).
        self.errors = 0
        # Last crisis report (the menu uses it to offer ACCEPT).
        self.last_report = None
        # Command name -> handler method (a dispatch table, not the registry).
        self.commands = {
            "LOAD": self.cmd_load, "STATS": self.cmd_stats, "LIST_RUNWAY": self.cmd_list_runway,
            "FIND": self.cmd_find, "ADD": self.cmd_add, "CANCEL": self.cmd_cancel,
            "REMOVE": self.cmd_remove, "RESCHEDULE": self.cmd_reschedule,
            "CHECK_CONFLICT": self.cmd_check_conflict, "RUNWAY_CLOSURE": self.cmd_runway_closure,
            "EMERGENCY_INSERT": self.cmd_emergency_insert, "MASS_CANCEL": self.cmd_mass_cancel,
            "SORT_PRIORITY": self.cmd_sort_priority, "SORT_ID": self.cmd_sort_id,
            "ANALYZE": self.cmd_analyze, "MATRIX": self.cmd_matrix,
            "PERFECT_HASH": self.cmd_perfect_hash, "BENCHMARK": self.cmd_benchmark,
            "TRACE": self.cmd_trace, "HELP": self.cmd_help,
        }

    # ------------------------------------------------------------ framework
    def execute(self, line):
        """Run one command line. Returns False only for EXIT/QUIT."""
        # Tokenise; unbalanced quotes raise ValueError.
        try:
            # Split the line.
            tokens = tokenize(line)
        # Bad quoting.
        except ValueError as exc:
            # Report and continue.
            self._error(f"cannot parse command: {exc}")
            # Keep running.
            return True
        # Blank line or comment only.
        if not tokens:
            # Nothing to do.
            return True
        # Command names are case-insensitive.
        name, args = tokens[0].upper(), tokens[1:]
        # Leaving the program.
        if name in ("EXIT", "QUIT"):
            # Signal the caller to stop.
            return False
        # Find the handler.
        handler = self.commands.get(name)
        # Unknown command.
        if handler is None:
            # Helpful message.
            self._error(f"unknown command {name!r}; type HELP for the list")
            # Keep running.
            return True
        # Run the handler, turning every expected failure into a readable message.
        try:
            # Execute.
            handler(args)
        # Conflicts: message already lists the conflicting ids.
        except ConflictError as exc:
            # Report.
            self._error(f"CONFLICT: {exc}")
        # Validation, lookup, duplicate and file errors.
        except (OperationError, FlightError, DuplicateKeyError, ValueError, OSError) as exc:
            # Report.
            self._error(str(exc).strip("'\""))
        # Keep running.
        return True

    def _error(self, message):
        """Print an error and count it."""
        # Count for batch exit status.
        self.errors += 1
        # Visible prefix.
        self.out(f"ERROR: {message}")

    @staticmethod
    def _need(args, low, high, usage):
        """Check the argument count; raise a usage message if wrong."""
        # Too few or too many arguments.
        if not low <= len(args) <= high:
            # Tell the user the exact syntax.
            raise OperationError(f"usage: {usage}")

    def run_file(self, path):
        """Batch mode: run every line of a command file, echoing each command."""
        # Read the whole file.
        with open(path, encoding="utf-8") as handle:
            # Process line by line.
            for raw in handle:
                # Remove the newline and surrounding spaces.
                line = raw.strip()
                # Skip blank lines and comment lines.
                if not line or line.startswith("#"):
                    # Next line.
                    continue
                # Echo the command so the output is self-explanatory.
                self.out(f"\n> {line}")
                # Stop early on EXIT.
                if not self.execute(line):
                    # Leave the loop.
                    break

    def _print_report(self, report):
        """Uniform crisis report: affected ids, old/new times, statuses, totals, conflicts."""
        # Remember it (the menu offers ACCEPT based on it).
        self.last_report = report
        # Top rule.
        self.out("=" * 86)
        # Heading.
        self.out(report.title)
        # Separator.
        self.out("-" * 86)
        # Table only if there is something to show.
        if report.records:
            # Column headings.
            self.out(f"{'flight':<9}{'pri':<4}{'old interval':<24}{'new interval':<24}{'status':<14}{'delay':>5}")
            # One row per affected flight.
            for r in report.records:
                # Fixed-width columns.
                self.out(f"{r.flight_id:<9}{r.priority:<4}{_interval_text(r.old_start, r.old_end):<24}"
                         f"{_interval_text(r.new_start, r.new_end):<24}{r.status:<14}{r.delay:>5}")
        # Affected ids in processing order.
        self.out(f"Affected IDs ({report.affected}): {', '.join(r.flight_id for r in report.records) or 'none'}")
        # Totals required by the handout.
        self.out(f"Totals: affected={report.affected} delayed={report.delayed} "
                 f"cancelled={report.cancelled} total_delay_minutes={report.total_delay}")
        # Conflicts (EMERGENCY_INSERT) - always printed.
        self.out(f"Conflicts: {', '.join(report.conflicts) if report.conflicts else 'none'}")
        # Offered slot (EMERGENCY_INSERT with conflict).
        if report.offered_start is not None:
            # Show the offer.
            self.out(f"Earliest feasible later slot: {fmt_ts(report.offered_start)}")
        # Extra notes.
        for note in report.notes:
            # One line each.
            self.out(f"Note: {note}")
        # Bottom rule.
        self.out("=" * 86)

    # ------------------------------------------------------------- commands
    def cmd_load(self, args):
        """LOAD <csv>"""
        # Exactly one argument.
        self._need(args, 1, 1, "LOAD <csv_path>")
        # Reset and load.
        count, errors = self.system.load(args[0])
        # Summary line.
        self.out(f"Loaded {count} flights from {args[0]} ({len(errors)} row(s) rejected)")
        # Show up to 20 errors.
        for message in errors[:20]:
            # One per line.
            self.out(f"  rejected {message}")
        # Mention any errors not shown.
        if len(errors) > 20:
            # Count of hidden errors.
            self.out(f"  ... {len(errors) - 20} more")

    def cmd_stats(self, args):
        """STATS"""
        # No arguments.
        self._need(args, 0, 0, "STATS")
        # Collect numbers.
        s = self.system.stats()
        # Source and totals.
        self.out(f"Source: {s['source']}   flights in registry: {s['total']}")
        # Status counts.
        self.out("Status: " + "  ".join(f"{k}={v}" for k, v in s["by_status"].items()))
        # Per-runway sizes and heights.
        for name, r in s["runways"].items():
            # log2(200) ~ 7.6, so heights around 13-15 are typical for random order.
            self.out(f"  {name}: active={r['active']:<4} BST height={r['height']}")
        # Hash numbers.
        h = s["hash"]
        # Parameters of h(k) = ((a k + b) mod p) mod m.
        self.out(f"Hash: p={h['p']} a={h['a']} b={h['b']} m={h['m']}")
        # Encoding.
        self.out(f"      encoding: Horner base {h['encode_base']} mod {h['encode_mod']}")
        # Occupancy and probe statistics.
        self.out(f"      size={h['size']} tombstones={h['tombstones']} load_factor={h['load_factor']} "
                 f"collisions={h['collisions']} resizes={h['resizes']} avg_probes={h['avg_probes']}")
        # Consistency verdict.
        self.out("Consistency: OK" if not s["problems"] else "Consistency PROBLEMS:\n  " + "\n  ".join(s["problems"]))

    def cmd_list_runway(self, args):
        """LIST_RUNWAY <R#> ["<from>" "<to>"]"""
        # One or three arguments.
        if len(args) not in (1, 3):
            # Usage.
            raise OperationError('usage: LIST_RUNWAY <R#> ["<from>" "<to>"]')
        # Whole runway or a range.
        flights = self.system.list_runway(*args)
        # Each flight on one line.
        for f in flights:
            # Formatted description.
            self.out("  " + f.describe())
        # Count.
        self.out(f"{len(flights)} flight(s) on {args[0].upper()}")

    def cmd_find(self, args):
        """FIND <flight_id>"""
        # One argument.
        self._need(args, 1, 1, "FIND <flight_id>")
        # Registry lookup.
        f = self.system.find(args[0])
        # Probes used by that lookup.
        probes = self.system.registry.last_probes
        # Main line.
        self.out(f.describe())
        # Original times and delay.
        self.out(f"  original [{fmt_ts(f.original_start)}, {fmt_ts(f.original_end)})  "
                 f"duration={int(f.duration.total_seconds() // 60)} min  delay={f.delay_minutes()} min  "
                 f"hash probes={probes}")
        # Neighbours only make sense for active flights.
        if f.active:
            # BST predecessor and successor.
            pred, succ = self.system.neighbours(f.flight_id)
            # Print them.
            self.out(f"  BST neighbours on {f.runway}: previous="
                     f"{pred.flight.flight_id + ' ' + _interval_text(pred.start, pred.end) if pred else 'none'}; "
                     f"next={succ.flight.flight_id + ' ' + _interval_text(succ.start, succ.end) if succ else 'none'}")

    def cmd_add(self, args):
        """ADD <id> <airline> <orig> <dest> <R#> "<start>" "<end>" <priority>"""
        # Eight arguments.
        self._need(args, 8, 8, 'ADD <id> <airline> <orig> <dest> <R#> "<start>" "<end>" <priority>')
        # Validate, check conflicts, insert.
        f = self.system.add(*args)
        # Confirmation.
        self.out(f"Added {f.describe()}")

    def cmd_cancel(self, args):
        """CANCEL <flight_id>"""
        # One argument.
        self._need(args, 1, 1, "CANCEL <flight_id>")
        # Cancel.
        r = self.system.cancel(args[0])
        # Confirmation.
        self.out(f"Cancelled {r.flight_id} (was {_interval_text(r.old_start, r.old_end)} on {r.runway}); "
                 f"record kept with status CANCELLED")

    def cmd_remove(self, args):
        """REMOVE <flight_id>"""
        # One argument.
        self._need(args, 1, 1, "REMOVE <flight_id>")
        # Delete from both structures.
        f = self.system.remove(args[0])
        # Confirmation.
        self.out(f"Removed {f.flight_id} from registry (tombstone left) and runway BST")

    def cmd_reschedule(self, args):
        """RESCHEDULE <flight_id> "<new_start>" [R#]"""
        # Two or three arguments.
        self._need(args, 2, 3, 'RESCHEDULE <flight_id> "<new_start>" [R#]')
        # Move the flight.
        r = self.system.reschedule(*args)
        # Confirmation.
        self.out(f"Rescheduled {r.flight_id}: {_interval_text(r.old_start, r.old_end)} -> "
                 f"{_interval_text(r.new_start, r.new_end)} on {r.runway}, status {r.status}, "
                 f"delay {r.delay} min")

    def cmd_check_conflict(self, args):
        """CHECK_CONFLICT <R#> "<start>" "<end>\""""
        # Three arguments.
        self._need(args, 3, 3, 'CHECK_CONFLICT <R#> "<start>" "<end>"')
        # Ask the BST.
        conflicts, pred, succ = self.system.check_conflict(*args)
        # Neighbours used by the O(h) test.
        self.out(f"predecessor: {pred.flight.flight_id + ' ' + _interval_text(pred.start, pred.end) if pred else 'none'}")
        # Successor line.
        self.out(f"successor:   {succ.flight.flight_id + ' ' + _interval_text(succ.start, succ.end) if succ else 'none'}")
        # Verdict.
        if conflicts:
            # List each conflict.
            self.out("CONFLICT with: " + ", ".join(f"{n.flight.flight_id} {_interval_text(n.start, n.end)}"
                                                   for n in conflicts))
        # No overlap.
        else:
            # Free.
            self.out("NO CONFLICT: interval is free")

    def cmd_runway_closure(self, args):
        """RUNWAY_CLOSURE <R#> "<start>" "<end>\""""
        # Three arguments.
        self._need(args, 3, 3, 'RUNWAY_CLOSURE <R#> "<start>" "<end>"')
        # Run scenario A and print its report.
        self._print_report(self.system.runway_closure(*args))

    def cmd_emergency_insert(self, args):
        """EMERGENCY_INSERT ... [ACCEPT]"""
        # Eight or nine arguments.
        self._need(args, 8, 9, 'EMERGENCY_INSERT <id> <airline> <orig> <dest> <R#> "<start>" "<end>" <priority> [ACCEPT]')
        # Ninth argument must be the word ACCEPT.
        accept = len(args) == 9
        # Validate it.
        if accept and args[8].upper() != "ACCEPT":
            # Only ACCEPT is allowed there.
            raise OperationError("the optional 9th argument must be ACCEPT")
        # Run scenario B and print its report.
        self._print_report(self.system.emergency_insert(*args[:8], accept=accept))

    def cmd_mass_cancel(self, args):
        """MASS_CANCEL "<start>" "<end>\""""
        # Two arguments.
        self._need(args, 2, 2, 'MASS_CANCEL "<start>" "<end>"')
        # Run scenario C and print its report.
        self._print_report(self.system.mass_cancel(*args))

    def _limit(self, args, default=10):
        """Optional numeric 'limit' argument (first argument if it is a number)."""
        # Number given.
        if args and args[0].isdigit():
            # Use it.
            return int(args[0]), args[1:]
        # Use the default.
        return default, args

    def cmd_sort_priority(self, args):
        """SORT_PRIORITY [limit]"""
        # Optional limit.
        limit, rest = self._limit(args)
        # Nothing else allowed.
        self._need(rest, 0, 0, "SORT_PRIORITY [limit]")
        # Input in load order.
        flights = self.system.all_flights()
        # Stable counting sort (TRACE shows counts and starts).
        out = sorting.counting_sort_by_priority(flights, tracer=self.system.tracer)
        # Position of each flight in the input (to verify stability).
        position = {id(f): i for i, f in enumerate(flights)}
        # Stable = within each priority, input positions still increase.
        stable = all(out[i].priority < out[i + 1].priority or
                     position[id(out[i])] < position[id(out[i + 1])] for i in range(len(out) - 1))
        # Count per priority.
        counts = [sum(1 for f in out if f.priority == p) for p in (1, 2, 3)]
        # Header.
        self.out(f"Counting sort on priority (k=3): {len(out)} flights, counts p1={counts[0]} "
                 f"p2={counts[1]} p3={counts[2]}")
        # First 'limit' results.
        for f in out[:limit]:
            # Show input position to make stability visible.
            self.out(f"  pri={f.priority}  {f.flight_id:<8} (input position {position[id(f)]})")
        # Stability example: first three priority-1 flights keep their input order.
        example = [f for f in out if f.priority == 1][:3]
        # Print it.
        self.out("Stability example (priority 1, input positions in order): " +
                 ", ".join(f"{f.flight_id}@{position[id(f)]}" for f in example))
        # Verdict.
        self.out(f"Stable: {stable}")

    def cmd_sort_id(self, args):
        """SORT_ID [limit] [NUMERIC|CHAR|BOTH]"""
        # Optional limit.
        limit, rest = self._limit(args)
        # Optional mode.
        self._need(rest, 0, 1, "SORT_ID [limit] [NUMERIC|CHAR|BOTH]")
        # Default BOTH.
        mode = rest[0].upper() if rest else "BOTH"
        # Validate.
        if mode not in ("NUMERIC", "CHAR", "BOTH"):
            # Explain.
            raise OperationError("mode must be NUMERIC, CHAR or BOTH")
        # Input in load order.
        flights = self.system.all_flights()
        # Results per variant.
        results = {}
        # Integer-key LSD radix sort.
        if mode in ("NUMERIC", "BOTH"):
            # Base-256 passes over the order-preserving base-63 key.
            results["NUMERIC"] = sorting.radix_sort_ids(flights, tracer=self.system.tracer)
        # Character LSD radix sort.
        if mode in ("CHAR", "BOTH"):
            # One pass per character position.
            results["CHAR"] = sorting.radix_sort_strings(flights, tracer=self.system.tracer)
        # Print each variant.
        for name, out in results.items():
            # Verify against plain string order (verification only, not the sort itself).
            ok = sorting.is_sorted(out, key=lambda f: f.flight_id)
            # Header.
            self.out(f"{name} radix sort: {len(out)} flights, lexicographic order verified: {ok}")
            # First 'limit' ids.
            self.out("  " + " ".join(f.flight_id for f in out[:limit]))
        # Both variants must agree exactly.
        if len(results) == 2:
            # Compare id sequences.
            same = [f.flight_id for f in results["NUMERIC"]] == [f.flight_id for f in results["CHAR"]]
            # Verdict.
            self.out(f"NUMERIC and CHAR results identical: {same}")

    def cmd_analyze(self, args):
        """ANALYZE"""
        # No arguments.
        self._need(args, 0, 0, "ANALYZE")
        # Run both algorithms.
        r = self.system.disruption_analysis()
        # Unpack.
        loads, (lo, hi, total) = r["loads"], r["dc"]
        # Day start.
        day = r["day"]
        # Header.
        self.out(f"Disruption load per 5-minute bucket on {day:%Y-%m-%d} (288 buckets; "
                 f"DELAYED/CANCELLED flights by ORIGINAL start)")
        # Non-zero buckets only (288 lines would be too many).
        nonzero = [(i, v) for i, v in enumerate(loads) if v]
        # Print them compactly.
        self.out("  non-zero buckets: " + (", ".join(f"#{i}@{(day + _five(i)):%H:%M}={v}"
                                                      for i, v in nonzero) or "none"))
        # All-zero convention.
        if total == 0:
            # Consistent message for an all-zero array.
            self.out("Result: no disruption (all-zero load array). Both algorithms return the "
                     "convention range [0, 0] with total 0.")
        # Normal case.
        else:
            # Start time of bucket lo and end time of bucket hi.
            start, end = day + _five(lo), day + _five(hi + 1)
            # Report the window.
            self.out(f"Max disruption window (divide & conquer): buckets {lo}..{hi} = "
                     f"[{fmt_ts(start)}, {fmt_ts(end)}), total load {total}")
        # Reference comparison.
        self.out(f"O(n^2) reference: {r['brute']}  D&C: {r['dc']}  match: {r['brute'] == r['dc']}")
        # Complexity reminder.
        self.out("Recurrence T(n) = 2T(n/2) + O(n) -> Theta(n log n); reference is Theta(n^2).")

    def cmd_matrix(self, args):
        """MATRIX [cutoff]"""
        # Optional cutoff.
        self._need(args, 0, 1, "MATRIX [cutoff]")
        # Small default cutoff so the recursion really runs on the 14x14 (padded 16x16) matrix.
        cutoff = int(args[0]) if args else 2
        # Route matrix.
        airports, A = self.system.route_matrix()
        # Classical product.
        C1 = classical_multiply(A, A)
        # Strassen product.
        C2 = strassen_multiply(A, A, cutoff)
        # Header.
        self.out(f"Airports (N={len(airports)}, lexicographic): {' '.join(airports)}")
        # Print A.
        self._print_matrix("A = origin->destination flight counts", airports, A)
        # Print A^2.
        self._print_matrix("A x A = two-leg route-count proxy (not passengers, not timed connections)",
                           airports, C1)
        # Agreement check.
        self.out(f"Strassen (cutoff={cutoff}, padded to next power of two) equals classical: {C1 == C2}")

    def _print_matrix(self, title, labels, M):
        """Print a labelled square matrix."""
        # Column width from the largest number.
        width = max(4, max((len(str(x)) for row in M for x in row), default=1) + 1)
        # Title.
        self.out(title)
        # Column labels.
        self.out("     " + "".join(f"{lab:>{width}}" for lab in labels))
        # Rows.
        for lab, row in zip(labels, M):
            # Row label then values.
            self.out(f"{lab:<5}" + "".join(f"{x:>{width}}" for x in row))

    def cmd_perfect_hash(self, args):
        """PERFECT_HASH [rule_id ...]"""
        # Build the static table for the 20 fixed ids.
        fks = FKSPerfectHash(RULE_IDS)
        # Storage report.
        st = fks.storage()
        # Parameters.
        self.out(f"FKS perfect hash of {st['n']} rule ids, p={fks.p}, level-1 a={fks.a} b={fks.b} m={fks.m} "
                 f"(found after {fks.level1_attempts} draw(s))")
        # Bucket sizes and squared sizes.
        self.out(f"  bucket sizes s_j: {fks.bucket_sizes}")
        # Storage numbers.
        self.out(f"  storage: level-1 {st['level1_slots']} + level-2 sum(s_j^2)={st['level2_slots']} "
                 f"= {st['total_slots']} slots (bound 4n={st['bound_4n']}), {st['parameter_ints']} parameter ints")
        # Level-2 attempts.
        self.out(f"  level-2 draws per bucket: {fks.level2_attempts}")
        # Ids to look up: user's or a default demo with present and absent ids.
        queries = [int(a) for a in args] if args else [101, 157, 283, 100, 150, 284]
        # Each lookup.
        for k in queries:
            # O(1) lookup.
            found, bucket, slot = fks.lookup(k)
            # Print result.
            self.out(f"  lookup {k}: {'PRESENT' if found else 'absent'} (bucket {bucket}, slot {slot})")

    def cmd_benchmark(self, args):
        """BENCHMARK [QUICK|FULL]"""
        # Optional mode.
        self._need(args, 0, 1, "BENCHMARK [QUICK|FULL]")
        # Default quick.
        full = bool(args) and args[0].upper() == "FULL"
        # Imported here so normal start-up stays fast.
        from .benchmark import run_benchmarks
        # Run and print.
        run_benchmarks(full=full, out=self.out)

    def cmd_trace(self, args):
        """TRACE ON|OFF"""
        # One argument.
        self._need(args, 1, 1, "TRACE ON|OFF")
        # Normalise.
        flag = args[0].upper()
        # Only ON/OFF.
        if flag not in ("ON", "OFF"):
            # Explain.
            raise OperationError("usage: TRACE ON|OFF")
        # Install or remove the tracer.
        self.system.set_tracer(self.out if flag == "ON" else None)
        # Confirm.
        self.out(f"TRACE {flag}")

    def cmd_help(self, args):
        """HELP"""
        # Print the command summary.
        self.out(HELP_TEXT)


def _five(i):
    """timedelta of i buckets (i * 5 minutes)."""
    # Five minutes per bucket.
    return timedelta(minutes=5 * i)


# Interactive menu: (command, description, [(prompt, default), ...]).
# Defaults reproduce the official scenarios, so pressing Enter runs them.
MENU = [
    ("LOAD", "Load CSV (resets state)", [("csv path", "data/airport_flights.csv")]),
    ("STATS", "Statistics and consistency check", []),
    ("LIST_RUNWAY", "List a runway (in-order)", [("runway", "R1"), ("from (blank = all)", ""), ("to", "")]),
    ("FIND", "Find a flight", [("flight_id", "BA10079")]),
    ("ADD", "Add a flight", [("flight_id", ""), ("airline", ""), ("origin", ""), ("destination", ""),
                             ("runway", "R1"), ("start", ""), ("end", ""), ("priority", "2")]),
    ("CANCEL", "Cancel a flight", [("flight_id", "")]),
    ("RESCHEDULE", "Reschedule a flight", [("flight_id", ""), ("new start", ""), ("runway (blank = same)", "")]),
    ("CHECK_CONFLICT", "Check an interval for conflicts",
     [("runway", "R1"), ("start", "2026-11-27 09:20"), ("end", "2026-11-27 09:25")]),
    ("RUNWAY_CLOSURE", "Scenario A - runway closure",
     [("runway", "R1"), ("start", "2026-11-27 09:00"), ("end", "2026-11-27 11:00")]),
    ("EMERGENCY_INSERT", "Scenario B - emergency insert",
     [("flight_id", "EM90001"), ("airline", "EM"), ("origin", "JFK"), ("destination", "BOS"), ("runway", "R1"),
      ("start", "2026-11-27 09:00"), ("end", "2026-11-27 09:05"), ("priority", "1")]),
    ("MASS_CANCEL", "Scenario C - mass cancel", [("start", "2026-11-27 14:00"), ("end", "2026-11-27 15:00")]),
    ("SORT_PRIORITY", "Counting sort by priority", [("limit", "10")]),
    ("SORT_ID", "Radix sort by flight_id", [("limit", "10"), ("mode NUMERIC/CHAR/BOTH", "BOTH")]),
    ("ANALYZE", "Max disruption window (D&C)", []),
    ("MATRIX", "Route matrix, classical vs Strassen", [("cutoff", "2")]),
    ("PERFECT_HASH", "FKS perfect hashing demo", []),
    ("BENCHMARK", "Run benchmarks", [("QUICK/FULL", "QUICK")]),
    ("TRACE", "Toggle TRACE", [("ON/OFF", "ON")]),
    ("REMOVE", "Remove a flight completely", [("flight_id", "")]),
]


def run_interactive(processor, read=input):
    """Numbered menu loop. 'read' is input() normally; tests can pass a fake."""
    # Banner.
    processor.out("Flight Scheduling & Crisis Recovery Engine - interactive mode")
    # Loop until the user exits.
    while True:
        # Show the menu.
        processor.out("")
        # One numbered line per entry.
        for number, (_, description, _) in enumerate(MENU, start=1):
            # Two columns would be nicer but one per line is easier to read on any terminal.
            processor.out(f"  {number:>2}. {description}")
        # Extra options.
        processor.out("   C. Type a raw command     H. Help     0. Exit")
        # Read the choice; Ctrl-D / end of input leaves.
        try:
            # Prompt.
            choice = read("Choice: ").strip().upper()
        # End of input.
        except EOFError:
            # Leave the loop.
            break
        # Exit.
        if choice in ("0", "Q", "EXIT", "QUIT"):
            # Leave the loop.
            break
        # Help.
        if choice == "H":
            # Print command help.
            processor.execute("HELP")
            # Show the menu again.
            continue
        # Raw command.
        if choice == "C":
            # Read and run one command line.
            processor.execute(read("Command: "))
            # Show the menu again.
            continue
        # Must be a valid menu number.
        if not choice.isdigit() or not 1 <= int(choice) <= len(MENU):
            # Explain.
            processor.out("Please enter a number from the menu.")
            # Ask again.
            continue
        # Selected entry.
        name, _, prompts = MENU[int(choice) - 1]
        # Collected argument values.
        values = []
        # Ask for each argument.
        for prompt, default in prompts:
            # Show the default in brackets.
            answer = read(f"  {prompt}{' [' + default + ']' if default else ''}: ").strip()
            # Empty answer = default.
            values.append(answer or default)
        # Drop trailing empty optional values (e.g. LIST_RUNWAY without a range).
        while values and values[-1] == "":
            # Remove the empty value.
            values.pop()
        # Build a properly quoted command line.
        line = shlex.join([name] + values)
        # Show what is executed (helps learning the batch syntax).
        processor.out(f"> {line}")
        # Execute.
        processor.execute(line)
        # Scenario B with a conflict: ask whether to take the offered slot.
        report = processor.last_report
        # Only right after an EMERGENCY_INSERT that offered a slot and did not insert.
        if name == "EMERGENCY_INSERT" and report is not None and report.offered_start and not report.inserted:
            # Ask.
            if read(f"  Accept offered slot {fmt_ts(report.offered_start)}? [y/N]: ").strip().lower() == "y":
                # Insert at the offered slot (same request + ACCEPT).
                processor.execute(line + " ACCEPT")
        # Forget the report so it is not reused by the next menu choice.
        processor.last_report = None
