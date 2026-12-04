"""Non-comparison sorting (counting sort, LSD radix sort) and a merge-sort baseline.

Lower bound for comparison sorting
    Any algorithm that learns about the order only by comparing pairs of keys can
    be drawn as a binary decision tree: each internal node is one comparison, each
    leaf one output permutation. All n! permutations must be reachable leaves, and a
    binary tree of height h has at most 2^h leaves, so 2^h >= n! and
    h >= log2(n!) = Theta(n log n)  (Stirling: log2 n! ~ n log2 n - 1.44 n).
    So the worst case needs Omega(n log n) comparisons.

Why counting / radix sort escape the bound
    They never compare two keys. They use a key's VALUE as an array index
    (counts[key] += 1), which a decision tree cannot model. Their cost is
    O(n + k) for counting sort over k possible values and O(d (n + r)) for
    LSD radix sort with d digits in base r - linear when k, d and r are small.

Integer key for flight ids (order-preserving, collision-free)
    Alphabet in ASCII order: '0'-'9' -> 1..10, 'A'-'Z' -> 11..36, 'a'-'z' -> 37..62,
    0 = padding after the end of a shorter id. For a fixed width W (the longest id)
        key(id) = sum_{i<W} code(id[i]) * 63^(W-1-i)
    This is the id read as a base-63 number, so key order == lexicographic order
    and two different ids can never share a key.
"""

# Size of the id alphabet (62 characters) plus the padding digit 0.
ID_BASE = 63


def char_code(ch):
    """Map an alphanumeric character to 1..62 in ASCII order (0 is reserved for padding)."""
    # Digits come first in ASCII.
    if "0" <= ch <= "9":
        # '0' -> 1 ... '9' -> 10.
        return ord(ch) - ord("0") + 1
    # Then upper-case letters.
    if "A" <= ch <= "Z":
        # 'A' -> 11 ... 'Z' -> 36.
        return ord(ch) - ord("A") + 11
    # Then lower-case letters.
    if "a" <= ch <= "z":
        # 'a' -> 37 ... 'z' -> 62.
        return ord(ch) - ord("a") + 37
    # Anything else cannot appear in a validated flight_id.
    raise ValueError(f"character {ch!r} is not alphanumeric")


def id_to_int_key(flight_id, width):
    """Order-preserving integer key of an id, padded on the right to 'width' digits."""
    # An id longer than the width would not fit.
    if len(flight_id) > width:
        # Caller must pass the maximum id length.
        raise ValueError(f"id {flight_id!r} longer than width {width}")
    # Horner accumulation of base-63 digits.
    key = 0
    # One digit per character position.
    for i in range(width):
        # Real character, or padding 0 after the end of the id.
        digit = char_code(flight_id[i]) if i < len(flight_id) else 0
        # Shift left one base-63 digit and add the new one.
        key = key * ID_BASE + digit
    # Non-negative integer key.
    return key


def _trace(tracer, message):
    """Send a TRACE line if a tracer is given."""
    # Only when tracing.
    if tracer is not None:
        # Prefix identifies the module.
        tracer("[sort] " + message)


def counting_sort(items, key, k_min, k_max, tracer=None, label="key"):
    """Stable counting sort of items whose integer key(item) lies in [k_min, k_max]."""
    # Number of distinct possible key values.
    k = k_max - k_min + 1
    # counts[v] = how many items have key k_min + v.
    counts = [0] * k
    # Pass 1: count.
    for item in items:
        # Key of this item.
        v = key(item)
        # Out-of-range keys would index outside the array.
        if not k_min <= v <= k_max:
            # Refuse instead of silently misplacing.
            raise ValueError(f"{label} {v} outside [{k_min}, {k_max}]")
        # Count it.
        counts[v - k_min] += 1
    # starts[v] = first output index for key value v (exclusive prefix sums).
    starts = [0] * k
    # Running total of counts.
    total = 0
    # Pass 2: prefix sums.
    for v in range(k):
        # Items with smaller keys fill positions 0..total-1.
        starts[v] = total
        # Add this value's count.
        total += counts[v]
    # TRACE the counts and start positions (small k only, e.g. priorities).
    if k <= 16:
        # Show both arrays.
        _trace(tracer, f"counting sort on {label}: counts={counts} starts={starts}")
    # Output array.
    out = [None] * len(items)
    # Pass 3: place items scanning the INPUT LEFT TO RIGHT. Equal keys are placed
    # in increasing positions in the order met, so the sort is stable.
    for item in items:
        # Bucket index.
        v = key(item) - k_min
        # Put the item at the next free position for its key.
        out[starts[v]] = item
        # Advance that bucket's next free position.
        starts[v] += 1
    # Sorted list.
    return out


def counting_sort_by_priority(flights, tracer=None):
    """Stable counting sort of flights by priority 1..3."""
    # k = 3 possible values.
    return counting_sort(flights, lambda f: f.priority, 1, 3, tracer, label="priority")


def radix_sort_int(items, key, base=256, tracer=None):
    """Stable LSD radix sort on a non-negative integer key(item).

    Each pass is a stable counting sort on one base-'base' digit, starting from
    the least significant digit. Stability of every pass keeps the order produced
    by lower digits among items whose higher digits are equal.
    """
    # Nothing to sort.
    if not items:
        # Return an empty list.
        return []
    # Compute every key once (key() may be expensive).
    pairs = [(key(item), item) for item in items]
    # Radix sort works only for non-negative keys.
    for k, _ in pairs:
        # Negative keys have no base-r digits.
        if k < 0:
            # Refuse.
            raise ValueError("radix_sort_int needs non-negative keys")
    # Largest key decides the number of passes.
    max_key = max(k for k, _ in pairs)
    # Weight of the current digit: base^pass.
    exp = 1
    # Pass counter.
    passes = 0
    # At least one pass; continue while the max key still has digits left.
    while passes == 0 or max_key // exp > 0:
        # Stable counting sort on digit (k // exp) mod base.
        pairs = counting_sort(pairs, lambda kv: (kv[0] // exp) % base, 0, base - 1, None, "digit")
        # One more pass done.
        passes += 1
        # TRACE the first few keys after this pass.
        _trace(tracer, f"radix pass {passes} (digit weight {base}^{passes - 1}): "
                       f"first ids {[getattr(it, 'flight_id', it) for _, it in pairs[:5]]}")
        # Move to the next more significant digit.
        exp *= base
    # Drop the keys and return the items.
    return [item for _, item in pairs]


def radix_sort_ids(flights, tracer=None):
    """Sort flights by flight_id with the order-preserving base-63 integer key."""
    # Nothing to sort.
    if not flights:
        # Empty result.
        return []
    # Width W = longest id; shorter ids are padded with digit 0.
    width = max(len(f.flight_id) for f in flights)
    # Integer radix sort on key(id); base 256 needs about ceil(W*log2(63)/8) passes.
    return radix_sort_int(flights, lambda f: id_to_int_key(f.flight_id, width), 256, tracer)


def radix_sort_strings(items, key=lambda f: f.flight_id, tracer=None):
    """Character-based LSD radix sort: exact lexicographic order of alphanumeric strings.

    Pass i sorts (stably) on the character at position W-1-i, padding shorter
    strings with code 0 so 'AB' < 'AB0' < 'ABA' exactly as Python's string order.
    """
    # Nothing to sort.
    if not items:
        # Empty result.
        return []
    # Longest string length = number of passes.
    width = max(len(key(it)) for it in items)
    # Start from the input order.
    out = list(items)
    # Rightmost position first (least significant), leftmost last.
    for pos in range(width - 1, -1, -1):
        # Digit function: character code at pos, or 0 past the end of the string.
        digit = (lambda it, p=pos: char_code(key(it)[p]) if p < len(key(it)) else 0)
        # Stable counting sort on that character (63 possible values).
        out = counting_sort(out, digit, 0, ID_BASE - 1, None, "char")
        # TRACE after each pass.
        _trace(tracer, f"char pass on position {pos}: first {[key(it) for it in out[:5]]}")
    # Lexicographically sorted list.
    return out


def merge_sort(items, key=lambda x: x):
    """Stable top-down merge sort (comparison baseline, O(n log n))."""
    # Lists of length 0 or 1 are already sorted.
    if len(items) <= 1:
        # Return a copy so the caller's list is never aliased.
        return list(items)
    # Split point.
    mid = len(items) // 2
    # Sort the left half recursively (depth is only log2 n).
    left = merge_sort(items[:mid], key)
    # Sort the right half recursively.
    right = merge_sort(items[mid:], key)
    # Merge result.
    out = []
    # Read positions in the two halves.
    i = j = 0
    # Take the smaller head each time.
    while i < len(left) and j < len(right):
        # '<=' takes from the LEFT on ties -> stable.
        if key(left[i]) <= key(right[j]):
            # Left head is smaller or equal.
            out.append(left[i])
            # Advance left.
            i += 1
        # Right head strictly smaller.
        else:
            # Take it.
            out.append(right[j])
            # Advance right.
            j += 1
    # Copy whatever is left in the left half.
    out.extend(left[i:])
    # Copy whatever is left in the right half.
    out.extend(right[j:])
    # Merged, sorted list.
    return out


def is_sorted(items, key=lambda x: x):
    """True if key(items[i]) <= key(items[i+1]) for every i."""
    # Check each adjacent pair.
    return all(key(items[i]) <= key(items[i + 1]) for i in range(len(items) - 1))
