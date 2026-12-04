"""Divide-and-conquer disruption analysis (maximum subarray).

Disruption load of a 5-minute bucket i on the simulation date:
    load[i] = number of flights whose ORIGINAL start lies in
              [day_start + 5i, day_start + 5(i+1)) and whose current status
              is DELAYED or CANCELLED.
There are 24*60/5 = 288 buckets.

Maximum subarray, divide and conquer (CLRS 4.1):
    split at mid; the best range is entirely in the left half, entirely in the
    right half, or crosses mid. Crossing = best suffix ending at mid + best prefix
    starting at mid+1, found by two linear scans.
    T(n) = 2 T(n/2) + O(n)  ->  Theta(n log n)  (Master theorem case 2: a=2, b=2, f(n)=n).

Deterministic tie-breaking (shared by both algorithms, so they return identical ranges):
    maximise total; on equal totals prefer the SHORTEST range, then the smaller start index.
    (Loads are never negative, so without this rule leading/trailing zero buckets could be
    glued on for free; the shortest range is the tightest disruption window.)
    All-zero array -> total 0 and range [0, 0]; the report prints "no disruption".
"""

# timedelta to turn bucket indices into clock times.
from datetime import timedelta

# Width of a bucket in minutes.
BUCKET_MINUTES = 5
# Buckets per day: 288.
BUCKETS_PER_DAY = 24 * 60 // BUCKET_MINUTES
# A flight counts towards disruption load only in these statuses.
DISRUPTED = ("DELAYED", "CANCELLED")


def _rank(candidate):
    """Order used to compare (lo, hi, total) results: bigger is better."""
    # Unpack the triple.
    lo, hi, total = candidate
    # Larger total first, then shorter length (-(hi-lo) larger), then smaller lo.
    return (total, -(hi - lo), -lo)


def max_crossing_subarray(arr, lo, mid, hi):
    """Best range that contains both arr[mid] and arr[mid+1]. Returns (i, j, total)."""
    # Best suffix sum of arr[i..mid] found so far.
    left_sum = float("-inf")
    # Running sum while extending leftwards.
    running = 0
    # Index where the best suffix starts.
    best_i = mid
    # Extend from mid down to lo.
    for i in range(mid, lo - 1, -1):
        # Add the next element on the left.
        running += arr[i]
        # '>' keeps the FIRST i reached (the one closest to mid) on ties -> shortest suffix.
        if running > left_sum:
            # New best suffix.
            left_sum = running
            # Remember where it starts.
            best_i = i
    # Best prefix sum of arr[mid+1..j] found so far.
    right_sum = float("-inf")
    # Running sum while extending rightwards.
    running = 0
    # Index where the best prefix ends.
    best_j = mid + 1
    # Extend from mid+1 up to hi.
    for j in range(mid + 1, hi + 1):
        # Add the next element on the right.
        running += arr[j]
        # '>' keeps the earliest j on ties -> shortest prefix.
        if running > right_sum:
            # New best prefix.
            right_sum = running
            # Remember where it ends.
            best_j = j
    # The crossing range and its total.
    return best_i, best_j, left_sum + right_sum


def max_subarray_dc(arr, lo=0, hi=None):
    """Divide-and-conquer maximum subarray. Returns (lo_index, hi_index, total)."""
    # An empty array has no subarray.
    if not arr:
        # Refuse instead of inventing an answer.
        raise ValueError("array must not be empty")
    # First call: cover the whole array.
    if hi is None:
        # Last valid index.
        hi = len(arr) - 1
    # Base case: one element is its own best range.
    if lo == hi:
        # Range [lo, lo] with total arr[lo].
        return lo, hi, arr[lo]
    # Divide.
    mid = (lo + hi) // 2
    # Conquer the left half: T(n/2).
    left = max_subarray_dc(arr, lo, mid)
    # Conquer the right half: T(n/2).
    right = max_subarray_dc(arr, mid + 1, hi)
    # Combine: crossing range in O(n).
    cross = max_crossing_subarray(arr, lo, mid, hi)
    # Start with the left answer.
    best = left
    # Compare with the other two candidates using the shared tie-break order.
    for candidate in (right, cross):
        # Strictly better rank replaces the current best.
        if _rank(candidate) > _rank(best):
            # New best.
            best = candidate
    # Best of the three.
    return best


def max_subarray_brute(arr):
    """O(n^2) reference: try every (i, j) with a running sum. Same tie-breaking."""
    # An empty array has no subarray.
    if not arr:
        # Same behaviour as the D&C version.
        raise ValueError("array must not be empty")
    # Start with the single first element.
    best = (0, 0, arr[0])
    # Every start index.
    for i in range(len(arr)):
        # Sum of arr[i..j], built incrementally.
        running = 0
        # Every end index >= i.
        for j in range(i, len(arr)):
            # Extend the range by one element.
            running += arr[j]
            # Keep the better range by the shared order.
            if _rank((i, j, running)) > _rank(best):
                # New best.
                best = (i, j, running)
    # Best range.
    return best


def bucket_loads(flights, day_start):
    """Disruption load per 5-minute bucket of the day starting at day_start."""
    # 288 zero counters.
    loads = [0] * BUCKETS_PER_DAY
    # Examine every flight (cancelled ones included - they stay in the registry).
    for f in flights:
        # Only delayed or cancelled flights are disruptions.
        if f.status not in DISRUPTED:
            # Skip normal flights.
            continue
        # Minutes from midnight of the simulation date to the ORIGINAL start.
        offset = int((f.original_start - day_start).total_seconds() // 60)
        # Flights on other dates are outside the 288 buckets.
        if 0 <= offset < 24 * 60:
            # Bucket index = offset // 5.
            loads[offset // BUCKET_MINUTES] += 1
    # The array analysed by the max-subarray algorithms.
    return loads


def bucket_time(day_start, index):
    """Start time of bucket 'index'."""
    # Each bucket is 5 minutes long.
    return day_start + timedelta(minutes=BUCKET_MINUTES * index)
