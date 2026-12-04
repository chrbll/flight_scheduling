"""Two-level FKS static perfect hashing for the fixed set of 20 crisis rule ids.

Level 1: m = n buckets, h(k) = ((a*k + b) mod p) mod m. Parameters are re-drawn
         until sum(s_j^2) <= 4n, which keeps total space O(n) (FKS: holds with
         probability >= 1/2 per draw).
Level 2: bucket j with s_j keys gets its own table of size s_j^2 and its own
         (a_j, b_j); re-drawn until no two keys collide (probability >= 1/2 per draw).
Lookup: two hash evaluations and one comparison -> O(1) worst case.
p = 10007 is a prime larger than every rule id, as universal hashing requires.
"""

# Seeded RNG makes the chosen parameters reproducible.
import random

# The fixed rule-id set from the handout.
RULE_IDS = (101, 107, 113, 127, 131, 149, 157, 163, 173, 181,
            193, 211, 223, 227, 239, 251, 263, 269, 277, 283)
# Prime larger than the largest key (283).
DEFAULT_PRIME = 10007


def _h(k, a, b, p, m):
    """Universal hash ((a*k + b) mod p) mod m."""
    # Same family as the flight registry.
    return ((a * k + b) % p) % m


class FKSPerfectHash:
    """Static (build once, query only) perfect hash table of integers."""

    def __init__(self, keys=RULE_IDS, p=DEFAULT_PRIME, seed=2026, max_attempts=10000):
        # Copy into a list we own.
        keys = list(keys)
        # Distinctness check by sorting and comparing neighbours (no built-in set).
        ordered = sorted(keys)
        # Any equal neighbours mean a duplicate.
        for x, y in zip(ordered, ordered[1:]):
            # Duplicate found.
            if x == y:
                # Perfect hashing needs a set of distinct keys.
                raise ValueError(f"duplicate key {x}")
        # Universal hashing needs 0 <= k < p for every key.
        if ordered and (ordered[0] < 0 or ordered[-1] >= p):
            # Key out of range for this prime.
            raise ValueError("every key must satisfy 0 <= k < p")
        # Store parameters.
        self.p = p
        # The keys.
        self.keys = keys
        # n = number of keys.
        self.n = len(keys)
        # Level-1 table size m = n (at least 1).
        self.m = max(1, self.n)
        # Seeded generator.
        rng = random.Random(seed)
        # Level-1 attempts counter.
        self.level1_attempts = 0
        # Re-draw level-1 parameters until the space condition holds.
        while True:
            # One more attempt.
            self.level1_attempts += 1
            # Safety stop (never reached in practice).
            if self.level1_attempts > max_attempts:
                # Give up loudly.
                raise RuntimeError("level-1 parameters not found")
            # a in [1, p-1].
            self.a = rng.randrange(1, p)
            # b in [0, p-1].
            self.b = rng.randrange(0, p)
            # Distribute keys into m buckets.
            buckets = [[] for _ in range(self.m)]
            # Hash each key.
            for k in keys:
                # Append to its bucket.
                buckets[_h(k, self.a, self.b, p, self.m)].append(k)
            # FKS space condition: sum of squared bucket sizes <= 4n.
            if sum(len(bk) ** 2 for bk in buckets) <= 4 * self.n:
                # Accept these parameters.
                break
        # Bucket sizes s_j (kept for the report).
        self.bucket_sizes = [len(bk) for bk in buckets]
        # Second-level parameters (a_j, b_j) per bucket.
        self.params = []
        # Second-level tables.
        self.tables = []
        # Attempts needed per bucket.
        self.level2_attempts = []
        # Build each bucket's table.
        for bk in buckets:
            # Bucket size s.
            s = len(bk)
            # Table size s^2 (0 for an empty bucket).
            size = s * s
            # Empty bucket: no table and dummy parameters.
            if s == 0:
                # Record dummy parameters.
                self.params.append((0, 0))
                # Empty table.
                self.tables.append([])
                # Zero attempts needed.
                self.level2_attempts.append(0)
                # Next bucket.
                continue
            # Attempts for this bucket.
            tries = 0
            # Re-draw until collision-free.
            while True:
                # One more attempt.
                tries += 1
                # Safety stop.
                if tries > max_attempts:
                    # Give up loudly.
                    raise RuntimeError("level-2 parameters not found")
                # a_j.
                a2 = rng.randrange(1, p)
                # b_j.
                b2 = rng.randrange(0, p)
                # Fresh table of s^2 empty slots.
                table = [None] * size
                # Assume success until a collision appears.
                ok = True
                # Place every key of the bucket.
                for k in bk:
                    # Slot in the second-level table.
                    slot = _h(k, a2, b2, p, size)
                    # Occupied slot = collision.
                    if table[slot] is not None:
                        # Reject these parameters.
                        ok = False
                        # Stop placing.
                        break
                    # Store the key.
                    table[slot] = k
                # No collision -> keep this table.
                if ok:
                    # Done with this bucket.
                    break
            # Save parameters.
            self.params.append((a2, b2))
            # Save table.
            self.tables.append(table)
            # Save attempt count.
            self.level2_attempts.append(tries)

    def lookup(self, k):
        """Return (found, bucket, slot). O(1): two hashes and one comparison."""
        # Keys outside [0, p) cannot be in the set.
        if not 0 <= k < self.p:
            # Not present; no bucket.
            return False, None, None
        # Level-1 bucket.
        j = _h(k, self.a, self.b, self.p, self.m)
        # That bucket's table.
        table = self.tables[j]
        # Empty bucket -> absent.
        if not table:
            # Not present.
            return False, j, None
        # Level-2 parameters.
        a2, b2 = self.params[j]
        # Level-2 slot.
        slot = _h(k, a2, b2, self.p, len(table))
        # Present only if that slot holds exactly k.
        return table[slot] == k, j, slot

    def __contains__(self, k):
        # 'k in table' uses lookup.
        return self.lookup(k)[0]

    def storage(self):
        """Report storage: level-1 slots, level-2 slots and the bound 4n."""
        # Sum of s_j^2.
        level2 = sum(len(t) for t in self.tables)
        # Summary dictionary.
        return {
            # Keys stored.
            "n": self.n,
            # Level-1 slots.
            "level1_slots": self.m,
            # Level-2 slots.
            "level2_slots": level2,
            # Total slots.
            "total_slots": self.m + level2,
            # FKS bound on level-2 slots.
            "bound_4n": 4 * self.n,
            # Integers for (a, b) per bucket plus the global (a, b, p).
            "parameter_ints": 2 * self.m + 3,
        }
