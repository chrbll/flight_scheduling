# Benchmark results (FULL)

## Environment
- date: 2026-11-28 12:42
- python: 3.13.18 (CPython)
- platform: Linux-6.18.44-fc-v880-x86_64-with-glibc2.39
- processor: x86_64
- repeats: 3 (table shows the minimum; time.perf_counter)

## 1. Hash lookups (capacity m=16384, resizing off)
| load factor | n | avg probes (hit) | theory hit | avg probes (miss) | theory miss | us/lookup (hit) |
|---|---|---|---|---|---|---|
| 0.25 | 4096 | 1.18 | 1.17 | 1.38 | 1.39 | 1.54 |
| 0.50 | 8192 | 1.51 | 1.50 | 2.46 | 2.50 | 1.65 |
| 0.75 | 12288 | 2.49 | 2.50 | 8.24 | 8.50 | 1.71 |
| 0.90 | 14745 | 4.95 | 5.50 | 41.08 | 50.50 | 1.94 |

## 2. BST: sorted vs shuffled insertion
| n | insertion order | height | build ms | us/search |
|---|---|---|---|---|
| 500 | sorted | 499 | 163.8 | 326.44 |
| 500 | shuffled | 19 | 7.1 | 15.57 |
| 1000 | sorted | 999 | 676.5 | 668.48 |
| 1000 | shuffled | 23 | 27.2 | 18.58 |
| 2000 | sorted | 1999 | 2427.0 | 1356.79 |
| 2000 | shuffled | 21 | 35.5 | 18.65 |
| 4000 | sorted | 3999 | 10635.8 | 2187.13 |
| 4000 | shuffled | 28 | 84.0 | 22.04 |

## 3. Sorting (ms)
| n | counting(priority) | merge(priority) | radix int(id) | radix char(id) | merge(id) | builtin sorted(id) |
|---|---|---|---|---|---|---|
| 1000 | 0.1 | 1.2 | 2.8 | 3.4 | 1.5 | 0.2 |
| 10000 | 1.6 | 16.7 | 30.9 | 41.9 | 20.7 | 2.6 |
| 50000 | 12.4 | 114.6 | 228.8 | 269.7 | 119.8 | 15.6 |

## 4. Matrix multiplication (ms)
| N | classical ms | Strassen cutoff=8 ms | Strassen cutoff=32 ms | equal |
|---|---|---|---|---|
| 16 | 0.1 | 0.3 | 0.1 | True |
| 32 | 1.1 | 2.4 | 1.1 | True |
| 64 | 9.1 | 19.1 | 11.0 | True |
| 100 | 34.9 | 129.8 | 73.0 | True |
| 128 | 73.4 | 147.1 | 89.7 | True |

