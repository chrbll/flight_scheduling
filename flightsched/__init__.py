"""Flight Scheduling & Crisis Recovery Engine (CP3 Algorithms final project).

This package groups every module of the project:
    models        - Flight record, timestamp parsing, validating CSV loader
    hashing       - universal hash table with linear probing (the flight registry)
    bst           - unbalanced binary search tree, one per runway
    engine        - AirportSystem: keeps registry and BSTs in sync, runs crisis scenarios
    sorting       - counting sort, LSD radix sorts, merge-sort baseline
    analysis      - divide-and-conquer maximum subarray + O(n^2) reference
    matrix        - classical and Strassen matrix multiplication
    perfect_hash  - two-level FKS static perfect hashing
    cli           - command parser, batch runner, interactive menu
    benchmark     - reproducible experiment suite
"""

# The package version string, printed by the CLI banner.
__version__ = "1.0.0"
