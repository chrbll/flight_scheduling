# Flight Scheduling & Crisis Recovery Engine — CP3 Algorithms final project

A console airport-operations simulator in **pure Python 3 (standard library only)**. It loads the
official `airport_flights.csv`, keeps runway occupancy in custom BSTs and a custom hash-table
registry, detects conflicts, runs the three crisis scenarios, and compares algorithms.
Educational simulation only — not real dispatch or safety software.

Every line of code carries a comment explaining what it does and why. This README explains the
design, the algorithms, their complexity and the results.

---

## 1. Quick start

```bash
cd flight_scheduling
python3 main.py                                  # interactive numbered menu
python3 main.py scenarios/scenario_a.txt         # batch mode: Scenario A
python3 main.py scenarios/scenario_b.txt         # batch mode: Scenario B
python3 main.py scenarios/scenario_c.txt         # batch mode: Scenario C
python3 main.py scenarios/demo_all.txt           # tour of every command (incl. TRACE)
python3 -m unittest discover -s tests -t . -v    # 56 automated tests
python3 -m flightsched.benchmark --full --out benchmarks/results.md   # experiments (~1 min)
```

No packages need installing. Tested with CPython 3.13 (any 3.8+ should work).
Batch mode exits with status 1 if any command failed, 0 otherwise.

## 2. Project layout

```
main.py                    entry point (menu or batch mode)
flightsched/
  models.py                Flight record, strict timestamp parsing, validating CSV loader
  hashing.py               A. universal hash table, linear probing, tombstones, rehash
  bst.py                   B. unbalanced BST per runway, pred/succ conflict check
  engine.py                C. AirportSystem: keeps registry + BSTs in sync, 3 scenarios
  sorting.py               D. counting sort, LSD radix sorts, merge-sort baseline
  analysis.py              E. divide-and-conquer max subarray + O(n^2) reference
  matrix.py                F. classical and Strassen multiplication, route matrix
  perfect_hash.py          G. two-level FKS perfect hashing
  cli.py                   command parser, batch runner, interactive menu, TRACE
  benchmark.py             experiment suite
tests/                     56 unittest tests (see §7)
scenarios/                 command files for the official scenarios + a full demo
outputs/                   saved output of every scenario, the demo and the test run
benchmarks/results.md      saved benchmark run (environment, sizes, timings)
data/airport_flights.csv   official file, byte-identical copy (never written)
```

## 3. Command reference

Commands are case-insensitive. Timestamps are `YYYY-MM-DD HH:MM`; put them in quotes
(`"2026-11-27 09:00"`). Unquoted `2026-11-27 09:00` also works: the tokenizer joins a date
token and the time token after it. In batch files, `#` starts a comment.

| Command | Syntax | What it does |
|---|---|---|
| LOAD | `LOAD <csv>` | **Resets all state**, then loads and validates a CSV |
| STATS | `STATS` | status counts, BST sizes/heights, hash parameters, load factor, collisions, probes, consistency check |
| LIST_RUNWAY | `LIST_RUNWAY R1 ["<from>" "<to>"]` | in-order listing; with a range, flights whose start is in `[from, to)` |
| FIND | `FIND <id>` | registry lookup with probe count, original vs. current times, BST neighbours |
| ADD | `ADD <id> <airline> <orig> <dest> <R#> "<start>" "<end>" <priority>` | inserts only if the interval is free |
| CANCEL | `CANCEL <id>` | removes from the BST, keeps a CANCELLED record in the registry |
| REMOVE | `REMOVE <id>` | deletes completely (leaves a hash tombstone) |
| RESCHEDULE | `RESCHEDULE <id> "<new_start>" [R#]` | moves a flight, keeps its duration, can change runway |
| CHECK_CONFLICT | `CHECK_CONFLICT <R#> "<start>" "<end>"` | shows predecessor, successor and every conflicting flight |
| RUNWAY_CLOSURE | `RUNWAY_CLOSURE <R#> "<start>" "<end>"` | Scenario A |
| EMERGENCY_INSERT | `EMERGENCY_INSERT <id> <airline> <orig> <dest> <R#> "<start>" "<end>" <priority> [ACCEPT]` | Scenario B; with `ACCEPT` the flight goes into the offered slot |
| MASS_CANCEL | `MASS_CANCEL "<start>" "<end>"` | Scenario C |
| SORT_PRIORITY | `SORT_PRIORITY [limit]` | stable counting sort, stability example |
| SORT_ID | `SORT_ID [limit] [NUMERIC\|CHAR\|BOTH]` | integer-key and character LSD radix sorts |
| ANALYZE | `ANALYZE` | max disruption window (divide & conquer vs. O(n²) check) |
| MATRIX | `MATRIX [cutoff]` | route matrix A, A×A classical vs. Strassen (default cutoff 2) |
| PERFECT_HASH | `PERFECT_HASH [id ...]` | builds FKS table, storage report, present/absent lookups |
| BENCHMARK | `BENCHMARK [QUICK\|FULL]` | runs the experiment suite |
| TRACE | `TRACE ON\|OFF` | prints BST paths/neighbours, hash probes, sorting passes |
| HELP / EXIT | `HELP`, `EXIT`, `QUIT` | |

**Interactive menu**: `python3 main.py` shows a numbered menu. Every argument has a prompt with a
default in brackets, and the defaults are the official scenarios, so pressing Enter runs them. The
menu prints the equivalent batch command (`> RUNWAY_CLOSURE R1 ...`) before running it. After an
EMERGENCY_INSERT conflict it asks whether to accept the offered slot. `C` lets you type a raw
command.

**Errors** are printed as `ERROR: <reason>`, for example `malformed timestamp '2026-11-27 9:00';
expected YYYY-MM-DD HH:MM`, `unknown runway 'R9'`, `flight 'X' not found`,
`CONFLICT: TS2 overlaps TS1 on R1`, `usage: FIND <flight_id>`. Nothing changes when a command fails.

**Example sequence from the handout** (another scenario requires a fresh LOAD):
```
LOAD data/airport_flights.csv
STATS
RUNWAY_CLOSURE R1 "2026-11-27 09:00" "2026-11-27 11:00"
STATS
```

## 4. Design and algorithms

### Data model and synchronisation (engine.py)
Each flight is **one `Flight` object**. The registry stores it under `flight_id`. While the flight
is active, exactly one runway BST also stores it, under `(start, flight_id)`. Every mutation
follows the same three steps:
1. check every precondition (duplicate id, overlap) **before** changing anything;
2. if the BST key changes, delete the node using the old key, update the flight, then re-insert it
   under the new key;
3. a cancelled flight leaves its BST but stays in the registry.

`consistency_check()` (printed by STATS) verifies the following:
- every active registry entry is the same object as a node in its runway's BST;
- no cancelled flight is still in a BST;
- each BST is sorted and its intervals don't overlap;
- the node totals match the registry.

A test runs 400 random operations and calls this check after each one.

Timestamps are validated strictly with a regex plus `strptime`. Intervals are half-open
`[start, end)`, so a flight ending at 09:20 does not conflict with one starting at 09:20. Durations
always come from the row (`end − start`) and are never hard-coded.

### A. Registry: universal hashing + open addressing (hashing.py)
- **String → integer:** Horner polynomial `code = (code·131 + ord(c)) mod (2⁶¹−1)`. Base 131 is a
  prime larger than any ASCII code, and the modulus 2⁶¹−1 is a Mersenne prime. Different ids can
  share a code, so every entry stores the **full original string**, and lookups compare the
  string after the code matches. A test forces every id onto code 0 and still gets the right
  answers.
- **Hash:** `h(k) = ((a·k + b) mod p) mod m` with
  - `p = 2⁶¹−1`, prime, and every code is smaller than p;
  - `a ∈ [1, p−1]` and `b ∈ [0, p−1]`, drawn once from `random.Random(2026)`. That makes the
    choice reproducible: `a = 736681097588286490`, `b = 2193646641555496794`;
  - `m` = capacity, starting at 16.
- **Linear probing:** `idx → (idx+1) mod m`.
- **Deletion** writes a **tombstone**, not an empty slot. An empty slot would cut the probe chain
  for keys stored further along. Searches walk past tombstones, and insertions reuse the first
  tombstone they pass.
- **Rehash** happens when `(live + tombstones)/m > 0.7`. If live entries fill more than half that
  threshold, capacity doubles. Otherwise the table is rebuilt at the same size, which clears the
  tombstones.
- **Stats:** probes per operation, average probes, collisions (insertions that could not use their
  home slot), load factor, tombstones and resizes. Official load: 1000 ids, m = 2048,
  α = 0.488, 7 resizes, 470 collisions.
- Duplicate ids raise `DuplicateKeyError`. The CSV loader reports them with their line number and
  keeps the first row. Missing ids return `None`, which the CLI shows as `not found`.

### B. Runway scheduler: unbalanced BSTs (bst.py)
Each runway has one BST keyed by `(start_time, flight_id)`. Each node stores `end_time` and the
Flight reference. The tree supports insert, search, delete (all three cases), in-order listing,
height, predecessor/successor and range search. All of them are **iterative**, so a degenerate
tree of 4000 nodes cannot hit Python's recursion limit.

- **Two-child delete:** copy the in-order successor (the leftmost node of the right subtree) into
  the node, then splice the successor out. The successor has no left child, so splicing it is a
  0- or 1-child case.
- **Invariant (I):** the intervals stored in one tree never overlap. They are sorted by start, so
  they are also sorted by end (`eᵢ ≤ sᵢ₊₁`). For a proposed `[s, e)`:
  - among flights that start before s, only the **predecessor** (the latest of them) can reach
    past s, so there is a conflict iff `pred.end > s`;
  - among flights that start at or after s, only the **successor** (the earliest of them) can
    start before e, so there is a conflict iff `succ.start < e`.

  The probe key `(s, "")` sorts before every real key with start s, because `""` is smaller than
  any id. Each lookup is one root-to-leaf walk: **O(h)**. Here h ≈ 13–15 for the official data
  (≈ 2·log₂200, typical for random order), but h = n−1 for sorted insertion, so the worst case is
  **O(n)**. When there is a conflict, `range_search(s, e)` lists every overlapping flight in
  O(h + k).
- **Range search** is a pruned in-order traversal. It never goes left of a node that starts before
  `lo`, and it stops completely at the first start ≥ `hi`.

### C. Crisis recovery (engine.py)
Recovery rule:
1. Collect the affected flights, then remove all of them from the BST so they don't block each
   other.
2. Sort them with a stable merge sort by **(priority, original start, flight_id)**.
3. For each flight in that order, try starts at `closure_end, +5, +10, …` on the **same** runway,
   keeping its duration. Each candidate is an O(h) `is_free` check. The first free start is taken
   only if it is **≤ original start + 120 min**; otherwise the flight is CANCELLED.
4. Unaffected flights are never touched.

The flight objects are copied out **before** any deletion. A two-child delete moves another
flight's data into the deleted node object, so reading the nodes afterwards would give wrong
flights. A test catches exactly this bug.

| Scenario | Official result (fresh load each time) |
|---|---|
| **A** `RUNWAY_CLOSURE R1 09:00–11:00` | 18 affected (including F910078 08:59–09:04, whose occupancy reaches into 09:00), **1 delayed** (BA10079 → 11:00, +114 min), **17 cancelled**, total delay 114 min. R2–R5 unchanged. |
| **B** `EMERGENCY_INSERT EM90001 R1 09:00–09:05` | Conflicts with **F910078**. Earliest feasible later slot is **23:20**. Nothing is inserted until `ACCEPT`; with ACCEPT it goes into 23:20–23:25 and no existing flight moves. |
| **C** `MASS_CANCEL 14:00–15:00` | **45** flights (9 per runway) cancelled. All 1000 records stay in the registry; 955 remain active. |

**Why so few recoveries in A, and why 23:20 in B?** Every runway in the official file is an exact
**7-minute grid**: flights start at 00:00 + 7k, last 5 minutes, and leave 2-minute gaps. A
5-minute flight never fits in a 2-minute gap, so:
- in A, the only usable slot after the closure is the one freed by the affected B610095
  (10:58–11:03). BA10079, the first in priority order, takes 11:00. Everyone else would need a
  start more than 120 minutes after their original one, so they are cancelled.
- in B, the first free 5-minute-aligned slot after 09:00 on R1 is after the last flight
  (23:13–23:18), which gives 23:20.

Independent brute-force checks in the tests (plain lists read straight from the CSV) confirm both
results. This is a consequence of the stated greedy rule, which is a teaching heuristic, not an
optimal airport policy.

Each scenario starts from a fresh `LOAD`, which resets every structure. A test checks that running
A, then LOAD, then C gives exactly the same result as running C alone.

In EMERGENCY_INSERT, an accepted flight becomes SCHEDULED at the slot it was given, because that
is its first real schedule. Its `delay` column shows the shift from the requested time
(860 minutes).

### D. Non-comparison sorting and the lower bound (sorting.py)
- **Counting sort on priority (k = 3):**
  1. count how many flights have each priority;
  2. compute exclusive prefix sums, which give each priority's first output index;
  3. place items scanning the input left to right.

  Equal keys land in increasing positions in the order they are met, which makes the sort
  **stable**. The cost is O(n + k). `SORT_PRIORITY` prints a stability example (input positions
  of the first priority-1 flights stay increasing) and verifies `Stable: True`.
- **LSD radix sort on an integer key from flight_id:** the id is read as a **base-63 number**.
  - Digits `0-9` map to 1–10, `A-Z` to 11–36 and `a-z` to 37–62, which is ASCII order. Shorter
    ids are padded on the right with 0.
  - The key is order-preserving, so numeric order equals lexicographic order, and injective, so
    different ids never share a key. No tie strategy is needed.
  - The sort runs stable base-256 counting-sort passes from the least significant digit up:
    O(d·(n + 256)).
- **Character LSD radix sort:** one stable pass per character position, rightmost first,
  63 buckets. It gives exact lexicographic order. Both variants are checked to agree with each
  other and with Python's string order.
- **Lower bound:** a comparison sort is a binary decision tree. It needs one leaf per permutation
  (n! leaves), so its height is at least log₂(n!) = Θ(n log n), which means Ω(n log n)
  comparisons in the worst case. Counting and radix sort **never compare two keys**: they use a
  key's value as an array index, which the decision-tree model cannot express. That is why they
  can run in linear time when k, d and the radix are small.

No library sort is used inside these algorithms. `sorted()` appears only as a test oracle and as a
benchmark baseline.

### E. Divide-and-conquer disruption analysis (analysis.py)
- **Load array:** 288 five-minute buckets on the simulation date (midnight of the earliest
  original start, 2026-11-27). `load[i]` = number of flights whose **original** start falls in
  bucket i and whose status is DELAYED or CANCELLED.
- **Max subarray (CLRS):** the best range lies entirely in the left half, entirely in the right
  half, or crosses the middle. The crossing case is the best suffix ending at mid plus the best
  prefix starting at mid+1, found with two linear scans.
  **T(n) = 2T(n/2) + O(n) = Θ(n log n)** (Master theorem, case 2). An O(n²) running-sum reference
  checks the answer.
- **Tie-break shared by both algorithms:** maximum total, then **shortest** range, then earliest
  start. Loads are never negative, so without this rule empty buckets could be glued on for free
  (for example 00:00–11:00 instead of 08:55–11:00). With it the answer is the tightest window, and
  both algorithms return identical `(lo, hi, total)`; 400 random arrays with negative values
  confirm this.
- **All-zero array** (for example right after LOAD): both algorithms return the convention
  `[0, 0]`, total 0, and the report prints "no disruption".
- **Results:** after A, buckets 107..131 = [08:55, 11:00) with total 18. After C,
  [14:00, 15:00) with total 45.

### F. Classical vs. Strassen (matrix.py)
- **Route matrix:** `A[i][j]` = number of active flights from airport i to airport j, with the 14
  airports in lexicographic order. `A×A` counts two-leg paths i→k→j. It is a **route-count proxy**
  only: it ignores timing and passengers.
- **Classical:** i-k-j triple loop, Θ(N³).
- **Strassen:**
  1. zero-pad to the next power of two;
  2. split into 2×2 blocks and compute **7 products M1–M7** instead of 8, recursively;
  3. reassemble the blocks and crop back to N×N.

  **T(n) = 7T(n/2) + O(n²) = Θ(n^log₂7) ≈ Θ(n^2.81).** Recursion stops at a documented
  **cutoff**: blocks of size ≤ cutoff are multiplied classically. The default is 32; MATRIX uses
  2 so the recursion really runs on the 16×16 padded matrix.
- **Correctness:** tested for N = 1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17 (odd, even, and just above a
  power of two) with cutoffs 1, 2, 4 and 32.
- **Why Strassen loses here:** each level does 18 block additions and subtractions and allocates
  many temporary lists. In pure Python that overhead dominates until N is in the thousands.
  Padding also hurts: N = 100 becomes 128, nearly doubling the work. A larger cutoff helps, since
  32 beats 8 at every size.

### G. FKS static perfect hashing (perfect_hash.py)
The fixed set is 20 rule ids, with p = 10007 (a prime larger than every id).
- **Level 1:** m = 20 buckets, using `((a·k+b) mod p) mod m`. Parameters are redrawn until
  Σsⱼ² ≤ 4n.
- **Level 2:** each bucket of size s gets its own table of **s²** slots and its own (aⱼ, bⱼ),
  redrawn until there are no collisions. A lookup is two hash evaluations and one comparison:
  O(1) worst case.
- **Official build:** level 1 succeeded on the 1st draw, with bucket sizes
  `[1,2,1,2,2,1,2,0,0,0,1,1,1,2,0,0,1,0,1,2]`.
- **Storage:** 20 level-1 slots + Σsⱼ² = 32 level-2 slots = **52 slots** (bound 4n = 80), plus 43
  parameter integers.
- **Demo lookups:** 101, 157 and 283 are present; 100, 150 and 284 are absent. A test checks all
  integers 0–1000.

## 5. TRACE (for the interview)
`TRACE ON` prints:
- the BST path for insert, search, predecessor and successor, with depth, plus the neighbours and
  verdict of every conflict check;
- hash code, home slot, probe count and final slot for get, insert and delete, plus rehash events;
- counting-sort `counts`/`starts` arrays and the first ids after each radix pass.

Example:
```
[bst R1] predecessor of 09:20/ path=22:03/AC10190 > 09:41/WN10084 > 06:04/UA10053 > ... -> 09:13/AC10080
[bst R1] check [09:20, 09:25): pred=09:13/AC10080..09:18 succ=09:20/AA10081 -> CONFLICT AA10081
[hash] get 'AA10081': code=331026560441190 home=61 probes=1 found at 61
[sort] counting sort on priority: counts=[349, 314, 337] starts=[0, 349, 663]
```
Bulk work (LOAD, the consistency check) is silenced so TRACE output stays readable.

## 6. Benchmarks (benchmarks/results.md)
Synthetic datasets (`benchmark.synthetic_flights`, seeded) are used for scale. The official CSV
stays the correctness baseline. Each measurement is repeated 3 times and the minimum of
`time.perf_counter()` is reported; the environment is recorded in the file.

| Experiment | Observation | Interpretation |
|---|---|---|
| Hash at α = .25/.50/.75/.90 | avg probes (hit) 1.18 / 1.51 / 2.49 / 4.95; (miss) 1.38 / 2.46 / 8.24 / 41.1 | matches Knuth's linear-probing estimates ½(1+1/(1−α)) and ½(1+1/(1−α)²); clustering explodes misses above 0.75, which is why we rehash at 0.7 |
| BST sorted vs. shuffled, n = 500…4000 | height n−1 vs. 19–28; build 10.6 s vs. 84 ms at n = 4000 | sorted insertion builds a linked list: O(n) per operation, O(n²) to build; random order gives O(log n) |
| Sorting n = 1k…50k | counting 12 ms vs. merge 115 ms at 50k; radix (int / char) 229 / 270 ms vs. merge 120 ms | counting sort wins (k = 3). Radix is linear but makes d = 6–7 passes with per-item Python function calls, so its constant factor exceeds merge sort's n log n at these n; C-implemented `sorted()` beats everything written in Python |
| Classical vs. Strassen, N = 16…128 | Strassen is always slower; cutoff 32 is closer than cutoff 8; N = 100 is the worst | see §4F: addition and allocation overhead, plus padding to 128 |

## 7. Tests (tests/, 56 tests)
Run with `python3 -m unittest discover -s tests -t . -v`. The saved output is in
`outputs/test_output.txt`.

| Required coverage | Test(s) |
|---|---|
| CSV parsing, duplicate IDs | `test_official_file_loads_completely`, `test_duplicate_ids_rejected_first_kept`, `test_ids_are_case_sensitive`, `test_bad_header_raises` |
| malformed timestamps | `test_parse_ts_strict`, `test_malformed_rows_reported_with_line_numbers` |
| hash collisions / tombstones / resize | `test_encoding_collisions_never_cause_false_matches`, `test_linear_probing_tombstones`, `test_resize_keeps_every_key`, `test_rehash_purges_tombstones`, `test_duplicate_and_missing` |
| BST root deletion | `test_delete_root_with_two_children`, `test_delete_leaf_one_child_and_missing`, `test_delete_only_node` |
| predecessor / successor | `test_predecessor_successor`, `test_range_search` |
| exact-boundary non-overlap | `test_exact_boundary_is_not_a_conflict`, `test_overlap_by_one_minute_conflicts_and_lists_all` |
| cross-runway independence | `test_cross_runway_independence` |
| conflict insertion | `test_conflicting_insert_is_rejected_without_side_effects` |
| all three scenarios + fresh-load regression | `TestScenarioA` (independent reference, totals regression, rules, repeatability), `TestScenarioB` (4 tests), `TestScenarioC` (2 tests incl. independence) |
| sorting stability | `test_counting_sort_is_stable`, `test_radix_sort_int_and_stability`, `test_merge_sort_baseline` |
| max-subarray reference match | `test_random_arrays_match_reference`, `test_textbook_example`, `test_all_zero_and_edge_cases` |
| Strassen odd dimension | `test_strassen_matches_classical` |
| registry/BST consistency after updates | `test_random_operations` (400 random mutations, check after each) |
| CLI / batch / menu | `tests/test_cli.py` (6 tests) |

The tests were also **mutation-checked**: a deliberate bug was injected into a scratch copy of the
code and the suite was rerun. Each of these bugs makes it fail:
- `>` changed to `>=` in the conflict check;
- tombstones treated as empty slots;
- no full-string comparison on lookup;
- recovery ordering that ignores priority;
- an unstable merge;
- a changed max-subarray tie-break;
- a wrong Strassen formula;
- reading stale BST nodes after deletion.

## 8. Assumptions and design choices
- **Status semantics:**
  - RESCHEDULE gives DELAYED if the new start is later than the original, otherwise SCHEDULED.
  - Recovered flights are DELAYED.
  - CANCEL and MASS_CANCEL keep the record as CANCELLED.
  - REMOVE is the only true deletion. It is what exercises tombstones.
- A row whose status is CANCELLED in a CSV goes into the registry only, not into a BST.
- In a CSV, the first row with a given id wins; later duplicates and rows that overlap an earlier
  row on the same runway are rejected with their line number.
- The route matrix uses every airport in the data and counts **active** flights. On a fresh load
  that is all 1000 flights.
- `AirportSystem.flights_in_order` is a plain list used only to iterate in load order. All lookups
  by id go through the hash table, and no built-in dict is the registry. Small dicts appear only
  for things that are not the graded structure: the command dispatch table, the names of the five
  runway trees, and report dictionaries.
