"""Flight registry: a resizable hash table with universal hashing and linear probing.

String -> integer encoding (deterministic, collision-aware)
    code(s) = (s[0]*B^(L-1) + s[1]*B^(L-2) + ... + s[L-1]) mod P_ENC
    with B = 131 (a prime larger than every ASCII code) and P_ENC = 2^61 - 1
    (a Mersenne prime), computed with Horner's rule. Different ids CAN share
    a code, so every lookup also compares the full original string.

Universal hash
    h(k) = ((a*k + b) mod p) mod m
    p = 2^61 - 1 (prime, and every code k lies in [0, p-1])
    a in [1, p-1], b in [0, p-1], drawn once from random.Random(seed) -> deterministic
    m = current table capacity (starts at 16, doubles on growth)

Collision resolution: linear probing  idx -> (idx + 1) mod m
Deletion: tombstones (a deleted slot must not stop later searches)
Rehash: when (live + tombstones) / m would exceed max_load (0.7)
"""

# random.Random(seed) gives reproducible a and b values.
import random

# Horner base for the string encoding; prime and > 127 (largest ASCII code).
ENCODE_BASE = 131
# 2^61 - 1 = 2305843009213693951, a Mersenne prime.
MERSENNE_61 = (1 << 61) - 1


def encode_id(text, base=ENCODE_BASE, mod=MERSENNE_61):
    """Polynomial encoding of a string into an integer in [0, mod-1]."""
    # Start the Horner accumulation at 0.
    code = 0
    # Process characters left to right.
    for ch in text:
        # Shift previous value one 'digit' left and add this character's code.
        code = (code * base + ord(ch)) % mod
    # The result is a non-negative integer smaller than mod.
    return code


class DuplicateKeyError(KeyError):
    """Raised when inserting a flight_id that is already in the table."""


class _Tombstone:
    """Marker type for a deleted slot."""

    def __repr__(self):
        # Printed form used in TRACE output.
        return "<TOMBSTONE>"


# The single shared tombstone object; compared with 'is'.
TOMBSTONE = _Tombstone()


class _Entry:
    """A live slot: original key string, its integer code, and the stored value."""

    # Three fixed attributes per entry.
    __slots__ = ("key", "code", "value")

    def __init__(self, key, code, value):
        # Full original flight_id (needed to reject encoding collisions).
        self.key = key
        # Cached integer code so rehashing need not re-encode.
        self.code = code
        # The stored object (a Flight in the registry).
        self.value = value


class UniversalHashTable:
    """Open-addressing hash table keyed by strings."""

    def __init__(self, capacity=16, max_load=0.7, seed=2026, p=MERSENNE_61,
                 encode_mod=MERSENNE_61, auto_resize=True):
        # A table needs at least one slot.
        if capacity < 1:
            # Reject nonsense capacities early.
            raise ValueError("capacity must be >= 1")
        # Universal hashing needs every key k to satisfy 0 <= k < p.
        if encode_mod > p:
            # A larger encoding modulus could produce keys outside [0, p-1].
            raise ValueError("encode_mod must be <= p so that every code is < p")
        # The prime of the hash family.
        self.p = p
        # Modulus of the string encoding (tests shrink it to force collisions).
        self.encode_mod = encode_mod
        # Private RNG seeded for reproducibility (same a, b on every run).
        rng = random.Random(seed)
        # Multiplier a: any value in [1, p-1] (a = 0 would map all keys to b).
        self.a = rng.randrange(1, p)
        # Offset b: any value in [0, p-1].
        self.b = rng.randrange(0, p)
        # m: number of slots.
        self.m = capacity
        # Each slot holds None (never used), TOMBSTONE, or an _Entry.
        self.slots = [None] * capacity
        # Number of live entries.
        self.size = 0
        # Number of tombstone slots.
        self.tombstones = 0
        # Rehash threshold for (size + tombstones) / m.
        self.max_load = max_load
        # Benchmarks switch resizing off to hold a fixed load factor.
        self.auto_resize = auto_resize
        # Insertions whose entry could not go into its home slot.
        self.collisions = 0
        # Number of rehash operations performed.
        self.resizes = 0
        # Sum of probes over all operations (for the average).
        self.total_probes = 0
        # Number of insert/get/delete operations counted.
        self.operations = 0
        # Probes used by the most recent operation (shown by FIND).
        self.last_probes = 0
        # Optional callable(str) that receives TRACE messages.
        self.tracer = None

    # ------------------------------------------------------------------ helpers
    def _hash(self, code):
        """h(k) = ((a*k + b) mod p) mod m."""
        # Python ints are unbounded, so a*k never overflows.
        return ((self.a * code + self.b) % self.p) % self.m

    def _trace(self, message):
        """Send a message to the tracer if TRACE is on."""
        # Do nothing when tracing is off.
        if self.tracer is not None:
            # Prefix tells the reader which structure produced the line.
            self.tracer("[hash] " + message)

    def _probe(self, key):
        """Linear-probe for key.

        Returns (found_index, insert_index, probes, code, home):
          found_index  - slot holding key, or -1 if absent
          insert_index - where a new key would go (first tombstone seen, else the
                         empty slot that ended the search), or None if no room
        """
        # Encode the string key into an integer.
        code = encode_id(key, mod=self.encode_mod)
        # Home slot given by the universal hash.
        home = self._hash(code)
        # Current probe position.
        idx = home
        # Remember the first tombstone so insertions can reuse it.
        first_tomb = None
        # Probe counter for this operation.
        probes = 0
        # At most m slots exist, so at most m probes are needed.
        for _ in range(self.m):
            # Each slot inspection is one probe.
            probes += 1
            # Look at the slot.
            slot = self.slots[idx]
            # An empty slot means the key was never placed beyond this point.
            if slot is None:
                # Absent; insert at the first tombstone if we passed one, else here.
                return -1, (first_tomb if first_tomb is not None else idx), probes, code, home
            # A tombstone does NOT end the search: the key may lie further on.
            if slot is TOMBSTONE:
                # Remember only the first tombstone.
                if first_tomb is None:
                    # This slot is reusable for an insertion.
                    first_tomb = idx
            # A live entry: compare the cheap integer code first, then the full string.
            elif slot.code == code and slot.key == key:
                # Found; insert_index is irrelevant here.
                return idx, None, probes, code, home
            # Move to the next slot, wrapping around at the end.
            idx = (idx + 1) % self.m
        # Every slot was inspected: absent. Only a tombstone (if any) is usable.
        return -1, first_tomb, probes, code, home

    def _count(self, probes):
        """Update probe statistics after an operation."""
        # Remember for FIND / TRACE.
        self.last_probes = probes
        # Accumulate for the average.
        self.total_probes += probes
        # One more operation measured.
        self.operations += 1

    def _maybe_resize(self):
        """Rehash before an insertion if occupancy would exceed max_load."""
        # Fixed-size mode (benchmarks): never rehash.
        if not self.auto_resize:
            # Leave the table as it is.
            return
        # Occupied slots after this insertion, live and tombstones both count
        # because both lengthen probe sequences.
        if (self.size + self.tombstones + 1) / self.m > self.max_load:
            # Mostly live entries -> double the capacity; mostly tombstones -> same
            # size, the rebuild alone frees the tombstone slots.
            new_m = self.m * 2 if (self.size + 1) / self.m > self.max_load / 2 else self.m
            # Rebuild the table.
            self._rehash(new_m)

    def _rehash(self, new_m):
        """Re-insert every live entry into a fresh table of new_m slots."""
        # Keep the old slots to read from.
        old = self.slots
        # Report the resize in TRACE mode.
        self._trace(f"rehash m={self.m} -> {new_m} (live={self.size}, tombstones={self.tombstones})")
        # New capacity (a and b stay the same; m changes so slots change).
        self.m = new_m
        # Fresh empty slots.
        self.slots = [None] * new_m
        # Tombstones are not copied, so their count resets.
        self.tombstones = 0
        # Walk over the old array.
        for slot in old:
            # Copy only live entries (skip None and TOMBSTONE).
            if isinstance(slot, _Entry):
                # Home slot in the new table, using the cached code.
                idx = self._hash(slot.code)
                # Keys are unique, so just find the first empty slot.
                while self.slots[idx] is not None:
                    # Linear probing step with wrap-around.
                    idx = (idx + 1) % new_m
                # Place the same entry object in its new slot.
                self.slots[idx] = slot
        # Count the rehash for STATS.
        self.resizes += 1

    # --------------------------------------------------------------- public API
    def insert(self, key, value):
        """Insert a new key. Raises DuplicateKeyError if the key already exists."""
        # Grow or clean the table first so there is room.
        self._maybe_resize()
        # Search for the key and for a free slot.
        found, ins, probes, code, home = self._probe(key)
        # Record probe statistics.
        self._count(probes)
        # The key must not exist yet.
        if found >= 0:
            # Report the duplicate in TRACE mode.
            self._trace(f"insert {key!r}: code={code} home={home} probes={probes} DUPLICATE")
            # Duplicate ids are an error for the registry.
            raise DuplicateKeyError(key)
        # No free slot is only possible in fixed-size mode with a full table.
        if ins is None:
            # Tell the caller the table is full.
            raise OverflowError("hash table is full")
        # The entry could not use its home slot -> that is a collision.
        if ins != home:
            # Count it for STATS.
            self.collisions += 1
        # Reusing a tombstone removes that tombstone.
        if self.slots[ins] is TOMBSTONE:
            # One fewer tombstone.
            self.tombstones -= 1
        # Store the entry.
        self.slots[ins] = _Entry(key, code, value)
        # One more live entry.
        self.size += 1
        # Explain where the key went in TRACE mode.
        self._trace(f"insert {key!r}: code={code} home={home} -> slot {ins}, probes={probes}")

    def get(self, key):
        """Return the value stored for key, or None if the key is absent."""
        # Probe for the key.
        found, _, probes, code, home = self._probe(key)
        # Record probe statistics.
        self._count(probes)
        # Show the probe path in TRACE mode.
        self._trace(f"get {key!r}: code={code} home={home} probes={probes} "
                    f"{'found at ' + str(found) if found >= 0 else 'MISSING'}")
        # Return the value or None.
        return self.slots[found].value if found >= 0 else None

    def contains(self, key):
        """True if key is present."""
        # A stored value is never None (we always store Flight objects).
        return self.get(key) is not None

    def delete(self, key):
        """Remove key by leaving a tombstone. Returns True if something was removed."""
        # Probe for the key.
        found, _, probes, code, home = self._probe(key)
        # Record probe statistics.
        self._count(probes)
        # Absent keys cannot be deleted.
        if found < 0:
            # Report in TRACE mode.
            self._trace(f"delete {key!r}: MISSING after {probes} probes")
            # Tell the caller nothing happened.
            return False
        # Replace the entry with a tombstone (setting None would break searches
        # for keys that probed past this slot).
        self.slots[found] = TOMBSTONE
        # One fewer live entry.
        self.size -= 1
        # One more tombstone.
        self.tombstones += 1
        # Report in TRACE mode.
        self._trace(f"delete {key!r}: slot {found} -> TOMBSTONE, probes={probes}")
        # Success.
        return True

    def items(self):
        """Yield (key, value) for every live entry, in slot order."""
        # Walk all slots.
        for slot in self.slots:
            # Skip empty slots and tombstones.
            if isinstance(slot, _Entry):
                # Produce the pair.
                yield slot.key, slot.value

    def values(self):
        """Yield every stored value."""
        # Reuse items() and drop the key.
        for _, value in self.items():
            # Produce the value.
            yield value

    def __len__(self):
        # len(table) is the number of live entries.
        return self.size

    def load_factor(self):
        """alpha = live entries / slots."""
        # Float division gives a value between 0 and 1.
        return self.size / self.m

    def stats(self):
        """Dictionary of numbers shown by STATS."""
        # Built-in dict here is only a report, not the registry itself.
        return {
            # Hash-family parameters.
            "p": self.p, "a": self.a, "b": self.b, "m": self.m,
            # Encoding parameters.
            "encode_base": ENCODE_BASE, "encode_mod": self.encode_mod,
            # Occupancy.
            "size": self.size, "tombstones": self.tombstones,
            # Rounded load factor.
            "load_factor": round(self.load_factor(), 4),
            # Collision and resize counters.
            "collisions": self.collisions, "resizes": self.resizes,
            # Average probes per operation (0 when no operation happened yet).
            "avg_probes": round(self.total_probes / self.operations, 4) if self.operations else 0.0,
            # Probes of the latest operation.
            "last_probes": self.last_probes,
        }
