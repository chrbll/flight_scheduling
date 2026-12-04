"""Reproducible experiment suite.

Experiments (all on SYNTHETIC data; the official CSV stays the correctness baseline):
  1. hash lookups at load factors 0.25 / 0.50 / 0.75 / 0.90 (resizing disabled)
  2. BST insert + search, keys inserted in sorted vs shuffled order
  3. counting / radix sorts vs merge sort and Python's built-in sorted()
  4. classical vs Strassen multiplication at several N and cutoffs
Every run records the environment, sizes, repeats, and the min/median time.
Run:  python -m flightsched.benchmark [--full] [--out benchmarks/results.md]
"""

# argparse for the command-line options of this module.
import argparse
# platform: OS / CPU / Python details for the environment record.
import platform
# random: seeded synthetic data.
import random
# statistics.median of repeated timings.
import statistics
# sys.version for the environment record.
import sys
# perf_counter: high-resolution wall-clock timer.
import time
# datetime/timedelta for synthetic flight times.
from datetime import datetime, timedelta

# Structures and algorithms under test.
# sorting: counting sort, radix sorts and merge sort.
from . import sorting
# RunwayBST: the per-runway binary search tree.
from .bst import RunwayBST
# UniversalHashTable: the flight registry (open addressing).
from .hashing import UniversalHashTable
# Matrix multiplication algorithms and a reproducible random-matrix maker.
from .matrix import classical_multiply, random_matrix, strassen_multiply
# Flight: the record type used for synthetic data.
from .models import Flight

# Synthetic flights start at midnight of the simulation date.
BASE_TIME = datetime(2026, 11, 27)
# Airline codes for synthetic ids.
AIRLINES = ("AA", "DL", "UA", "WN", "B6", "AS", "NK", "F9")
# Airports for synthetic flights.
AIRPORTS = ("ATL", "BOS", "CLT", "DEN", "DFW", "JFK", "LAX", "ORD")


def synthetic_flights(n, seed=7, spacing_minutes=10):
    """n non-overlapping 5-minute flights on one runway, start times increasing,
    with random unique alphanumeric ids and random priorities."""
    # Seeded generator -> same data every run.
    rng = random.Random(seed)
    # Result list.
    flights = []
    # Ids already used (a set is fine for generating test data).
    used = set()
    # Build n flights.
    for i in range(n):
        # Draw ids until an unused one appears.
        while True:
            # Airline prefix plus 6 random digits, like the official ids.
            fid = rng.choice(AIRLINES) + f"{rng.randrange(10 ** 6):06d}"
            # Unique?
            if fid not in used:
                # Remember it.
                used.add(fid)
                # Done.
                break
        # Start time i * spacing minutes after midnight (may run past one day).
        start = BASE_TIME + timedelta(minutes=spacing_minutes * i)
        # Build the flight.
        flights.append(Flight(fid, fid[:2], rng.choice(AIRPORTS), rng.choice(AIRPORTS), "R1",
                              start, start + timedelta(minutes=5), rng.randint(1, 3)))
    # Synthetic data.
    return flights


def timed(fn, repeats):
    """Run fn() 'repeats' times; return (min seconds, median seconds, last result)."""
    # Collected durations.
    times = []
    # Last return value.
    result = None
    # Repeat the measurement.
    for _ in range(repeats):
        # Start the clock.
        t0 = time.perf_counter()
        # Run the code under test.
        result = fn()
        # Stop the clock.
        times.append(time.perf_counter() - t0)
    # Minimum is the least noisy estimate; median shows spread.
    return min(times), statistics.median(times), result


def environment():
    """Lines describing the machine and interpreter."""
    # Markdown list.
    return [f"- date: {datetime.now():%Y-%m-%d %H:%M}",
            f"- python: {sys.version.split()[0]} ({platform.python_implementation()})",
            f"- platform: {platform.platform()}",
            f"- processor: {platform.processor() or platform.machine()}"]


def bench_hash(capacity, repeats):
    """Average probes and time per lookup at fixed load factors."""
    # Markdown table header.
    rows = ["| load factor | n | avg probes (hit) | theory hit | avg probes (miss) | theory miss | us/lookup (hit) |",
            "|---|---|---|---|---|---|---|"]
    # Each target alpha.
    for alpha in (0.25, 0.50, 0.75, 0.90):
        # Number of keys for this alpha.
        n = int(alpha * capacity)
        # Fixed-size table (no resizing, so alpha stays put).
        table = UniversalHashTable(capacity=capacity, auto_resize=False)
        # Keys to store.
        keys = [f.flight_id for f in synthetic_flights(n, seed=11)]
        # Fill the table.
        for k in keys:
            # Value = key (any non-None object).
            table.insert(k, k)
        # Keys that are certainly absent ('Z' prefix never generated).
        missing = [f"ZZ{i:06d}" for i in range(n)]
        # Successful lookups: measure probes.
        before = table.total_probes
        # Look every key up once.
        for k in keys:
            # Lookup.
            table.get(k)
        # Average probes per successful lookup.
        hit = (table.total_probes - before) / n
        # Unsuccessful lookups.
        before = table.total_probes
        # Look every missing key up once.
        for k in missing:
            # Lookup.
            table.get(k)
        # Average probes per unsuccessful lookup.
        miss = (table.total_probes - before) / n
        # Time successful lookups.
        t, _, _ = timed(lambda: [table.get(k) for k in keys], repeats)
        # Knuth's linear-probing estimates: hit ~ (1 + 1/(1-a))/2, miss ~ (1 + 1/(1-a)^2)/2.
        th_hit, th_miss = (1 + 1 / (1 - alpha)) / 2, (1 + 1 / (1 - alpha) ** 2) / 2
        # Table row.
        rows.append(f"| {alpha:.2f} | {n} | {hit:.2f} | {th_hit:.2f} | {miss:.2f} | {th_miss:.2f} | "
                    f"{t / n * 1e6:.2f} |")
    # Finished table.
    return rows


def bench_bst(sizes, repeats):
    """Build time, search time and height for sorted vs shuffled insertion order."""
    # Table header.
    rows = ["| n | insertion order | height | build ms | us/search |", "|---|---|---|---|---|"]
    # Each size.
    for n in sizes:
        # Flights in increasing start order = sorted keys.
        flights = synthetic_flights(n)
        # Same flights in a random order.
        shuffled = flights[:]
        # Fixed shuffle seed.
        random.Random(3).shuffle(shuffled)
        # 500 random keys to search for.
        probes = [f.key for f in random.Random(5).sample(flights, min(500, n))]
        # Both orders.
        for label, order in (("sorted", flights), ("shuffled", shuffled)):
            # Function that builds a fresh tree.
            def build(order=order):
                # New tree.
                tree = RunwayBST("bench")
                # Insert in the given order.
                for f in order:
                    # O(depth) insertion.
                    tree.insert(f)
                # Return it for the search test.
                return tree
            # Time the build.
            t_build, _, tree = timed(build, repeats)
            # Time the searches.
            t_search, _, _ = timed(lambda: [tree.search(k) for k in probes], repeats)
            # Table row.
            rows.append(f"| {n} | {label} | {tree.height()} | {t_build * 1e3:.1f} | "
                        f"{t_search / len(probes) * 1e6:.2f} |")
    # Finished table.
    return rows


def bench_sort(sizes, repeats):
    """Counting/radix sorts against comparison baselines."""
    # Table header.
    rows = ["| n | counting(priority) | merge(priority) | radix int(id) | radix char(id) | merge(id) | "
            "builtin sorted(id) |", "|---|---|---|---|---|---|---|"]
    # Each size.
    for n in sizes:
        # Synthetic flights with random ids.
        flights = synthetic_flights(n, seed=13)
        # Random input order.
        random.Random(1).shuffle(flights)
        # The algorithms to time, in table order.
        jobs = [
            lambda: sorting.counting_sort_by_priority(flights),
            lambda: sorting.merge_sort(flights, key=lambda f: f.priority),
            lambda: sorting.radix_sort_ids(flights),
            lambda: sorting.radix_sort_strings(flights),
            lambda: sorting.merge_sort(flights, key=lambda f: f.flight_id),
            lambda: sorted(flights, key=lambda f: f.flight_id),
        ]
        # Times in milliseconds.
        cells = []
        # Results, to check every id sort agrees.
        outputs = []
        # Time each job.
        for job in jobs:
            # Measure.
            t, _, res = timed(job, repeats)
            # Store ms.
            cells.append(f"{t * 1e3:.1f}")
            # Keep the output.
            outputs.append([f.flight_id for f in res])
        # Both priority sorts are stable, so they must give the same sequence.
        assert outputs[0] == outputs[1], "priority sorts disagree"
        # All four id sorts must agree.
        assert outputs[2] == outputs[3] == outputs[4] == outputs[5], "id sorts disagree"
        # Table row (ms).
        rows.append(f"| {n} | " + " | ".join(cells) + " |")
    # Finished table.
    return rows


def bench_matrix(sizes, cutoffs, repeats):
    """Classical vs Strassen at several sizes and recursion cutoffs."""
    # Table header.
    rows = ["| N | classical ms | " + " | ".join(f"Strassen cutoff={c} ms" for c in cutoffs) + " | equal |",
            "|---|---|" + "---|" * len(cutoffs) + "---|"]
    # Each size.
    for n in sizes:
        # Two reproducible random matrices.
        A, B = random_matrix(n, seed=n), random_matrix(n, seed=n + 1)
        # Classical timing.
        t_c, _, C = timed(lambda: classical_multiply(A, B), repeats)
        # Row cells.
        cells = [f"{t_c * 1e3:.1f}"]
        # Agreement flag.
        equal = True
        # Each cutoff.
        for c in cutoffs:
            # Strassen timing.
            t_s, _, S = timed(lambda c=c: strassen_multiply(A, B, c), repeats)
            # Record.
            cells.append(f"{t_s * 1e3:.1f}")
            # Compare with the classical result.
            equal = equal and S == C
        # Table row.
        rows.append(f"| {n} | " + " | ".join(cells) + f" | {equal} |")
    # Finished table.
    return rows


def run_benchmarks(full=False, out=print):
    """Run every experiment and print Markdown. Returns the list of lines."""
    # QUICK keeps the CLI command short; FULL is used for the README numbers.
    if full:
        # Larger sizes.
        cfg = dict(capacity=16384, bst=[500, 1000, 2000, 4000], sort=[1000, 10000, 50000],
                   matrix=[16, 32, 64, 100, 128], cutoffs=[8, 32], repeats=3)
    # Quick configuration.
    else:
        # Smaller sizes.
        cfg = dict(capacity=2048, bst=[250, 500, 1000], sort=[1000, 5000],
                   matrix=[16, 32, 64], cutoffs=[8, 32], repeats=3)
    # Output lines.
    lines = [f"# Benchmark results ({'FULL' if full else 'QUICK'})", "", "## Environment"]
    # Machine details.
    lines += environment()
    # Repeats and timing method.
    lines += [f"- repeats: {cfg['repeats']} (table shows the minimum; time.perf_counter)", ""]
    # Experiment 1.
    lines += [f"## 1. Hash lookups (capacity m={cfg['capacity']}, resizing off)"] + bench_hash(cfg["capacity"], cfg["repeats"]) + [""]
    # Experiment 2.
    lines += ["## 2. BST: sorted vs shuffled insertion"] + bench_bst(cfg["bst"], cfg["repeats"]) + [""]
    # Experiment 3.
    lines += ["## 3. Sorting (ms)"] + bench_sort(cfg["sort"], cfg["repeats"]) + [""]
    # Experiment 4.
    lines += ["## 4. Matrix multiplication (ms)"] + bench_matrix(cfg["matrix"], cfg["cutoffs"], cfg["repeats"]) + [""]
    # Print every line.
    for line in lines:
        # Send to the output function.
        out(line)
    # Return for writing to a file.
    return lines


def main(argv=None):
    """Command-line entry: python -m flightsched.benchmark [--full] [--out FILE]."""
    # Option parser.
    parser = argparse.ArgumentParser(description="Run the benchmark suite")
    # Larger sizes.
    parser.add_argument("--full", action="store_true", help="larger sizes (slower)")
    # Markdown output file.
    parser.add_argument("--out", help="write the Markdown results to this file")
    # Parse.
    args = parser.parse_args(argv)
    # Run.
    lines = run_benchmarks(full=args.full)
    # Optionally save.
    if args.out:
        # Write UTF-8 text.
        with open(args.out, "w", encoding="utf-8") as handle:
            # One line per row.
            handle.write("\n".join(lines) + "\n")


# Allow 'python -m flightsched.benchmark'.
if __name__ == "__main__":
    # Run with the real command-line arguments.
    main()
